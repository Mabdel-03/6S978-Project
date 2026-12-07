"""Adapted-C2S trainer (env pe-train: torch 2.11, transformers 5.23; DR-024). Resume-safe.

    python -m perturb_eval.training.trainer --system c2s_410m_adapted_g02 [--root R] [--deadline-s N]
                                           [--max-steps N --smoke-dir D]

Recipe (configs/training/c2s_adapted.yaml ``recipe``; upstream tutorial 10 except the deviations in DR-024):
causal-LM loss on the perturbed sentence + EOS only (prompt labels masked), AdamW (0.9, 0.999, 1e-8, wd 0), lr 1e-5,
cosine schedule without warmup over one epoch, effective batch 8 (micro-batch 1 x 8 accumulation, token-weighted
mean over the effective batch), grad-norm clip 1.0, fp32 master weights with bf16 autocast. The data order is a
fixed permutation (``shuffle_seed``), so a resumed run continues the same sequence of optimizer steps.

Early stopping: dev loss (token-weighted mean CE on the dev subset: never test) at step 0 (= the frozen parent),
every ``max(min_eval_every, total // evals_per_epoch)`` steps and at the end; the best-dev-loss weights are exported
(``export``) and training stops after ``patience`` evaluations without a new best.

Preemption: SIGTERM (Slurm ``--signal=B:TERM@180`` / preemption) or the ``--deadline-s`` budget -> finish the
current optimizer step, write the full checkpoint (fp32 weights, AdamW, scheduler, step, curve) atomically, exit 75.
A periodic checkpoint is written every ``checkpoint.every_minutes``.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import os
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

from ..paths import PKG_ROOT, resolve_root
from .config import config_sha256, data_dir, load_config, system_cfg, work_dir, write_json_atomic

EXIT_REQUEUE = 75
TRAINER_VERSION = "pe-c2s-adapt-trainer-1"


class _Stop:
    requested = False
    why = ""


def _on_term(signum, _frame):  # noqa: ANN001
    _Stop.requested = True
    _Stop.why = f"signal {signum}"


def _read_jsonl_gz(p: Path) -> list[dict[str, Any]]:
    with gzip.open(p, "rb") as f:
        return [json.loads(x) for x in f.read().splitlines() if x]


def load_data(root: Path, profile: str, cfg: dict[str, Any], ddir: Path | None = None
              ) -> tuple[dict[str, Any], list, list]:
    """Example files of the profile, verified against their manifest and the leakage check (refuses otherwise)."""
    from . import examples as ex

    d = Path(ddir) if ddir else data_dir(root, profile, cfg)
    man = json.loads((d / "manifest.json").read_text())
    chk = json.loads((d / "leakage_check.json").read_text())
    if not chk.get("passed") or hashlib.sha256((d / "leakage_check.json").read_bytes()).hexdigest() != \
            man["leakage_check_sha256"]:
        raise SystemExit("leakage check missing, failed or not the one the manifest pins (hard stop)")
    if man["config_sha256"] != config_sha256():
        raise SystemExit("training config changed since the data were built: rebuild the data (new version)")
    out = []
    for part in ("train", "dev"):
        recs = _read_jsonl_gz(d / man["files"][part]["path"])
        if ex.examples_sha256(recs) != man["examples_sha256"][part]:
            raise SystemExit(f"{part} examples differ from the manifest hash (hard stop)")
        if any(r["partition"] != part or r["profile"] != profile for r in recs):
            raise SystemExit(f"{part} file holds rows of another partition/profile (hard stop)")
        out.append(recs)
    return man, out[0], out[1]


def git_state() -> dict[str, Any]:
    def run(*a: str) -> str:
        try:
            return subprocess.run(["git", "-C", str(PKG_ROOT), *a], capture_output=True, text=True,
                                  timeout=30).stdout.strip()
        except Exception as e:  # noqa: BLE001
            return f"unavailable: {type(e).__name__}"

    src = sorted((PKG_ROOT / "src" / "perturb_eval" / "training").glob("*.py")) + [PKG_ROOT / "src" / "perturb_eval" /
                                                                                     "models" / "c2s.py"]
    return {"head": run("rev-parse", "HEAD"), "branch": run("rev-parse", "--abbrev-ref", "HEAD"),
            "dirty_paths_under_training": run("status", "--porcelain", "--", "src/perturb_eval/training",
                                              "configs/training").splitlines(),
            "source_sha256": {str(p.relative_to(PKG_ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in src}}


class Trainer:
    def __init__(self, system: str, root: Path, deadline: float | None, max_steps: int | None = None,
                 smoke_dir: Path | None = None, smoke_data: Path | None = None, dev_limit: int | None = None,
                 device: str = "cuda"):
        import torch

        from ..models.manifest import load_lock, verify_snapshot

        self.torch = torch
        if device != "cuda" and not smoke_dir:
            raise SystemExit("--device other than cuda is for smoke runs only")
        self.device = device
        self.system, self.root, self.deadline = system, root, deadline
        self.cfg = load_config()
        self.sc = system_cfg(self.cfg, system)
        self.rc = self.cfg["recipe"]
        self.parent_lock = load_lock(self.sc["parent"])
        probs = verify_snapshot(self.parent_lock)
        if probs:
            raise SystemExit("HARD STOP parent snapshot differs from its lock: " + "; ".join(probs[:5]))
        self.snapshot = self.parent_lock["snapshot"]
        if smoke_data and not smoke_dir:
            raise SystemExit("--data-dir is for smoke runs only (with --smoke-dir)")
        self.man, self.train_recs, self.dev_recs = load_data(root, self.sc["profile"], self.cfg, smoke_data)
        if dev_limit:
            self.dev_recs = sorted(self.dev_recs, key=lambda r: r["example_id"])[:dev_limit]
        self.work = Path(smoke_dir) if smoke_dir else work_dir(root, system)
        self.work.mkdir(parents=True, exist_ok=True)
        self.max_steps_override = max_steps
        self.dev_loader_cache: list[tuple[list[int], list[int]]] | None = None

    # ---------------------------------------------------------------------------------------------------- setup
    def setup(self) -> None:
        torch = self.torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup

        self.tok = AutoTokenizer.from_pretrained(self.snapshot, local_files_only=True)
        if self.tok.eos_token_id is None:
            raise SystemExit("tokenizer has no EOS")
        self.model = AutoModelForCausalLM.from_pretrained(
            self.snapshot, local_files_only=True, dtype=torch.float32,
            attn_implementation=self.sc["attn_implementation"]).to(self.device)
        self.model.config.use_cache = False
        if self.sc.get("gradient_checkpointing"):
            self.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        self.model.train()
        opt = self.rc["optimizer"]
        self.opt = torch.optim.AdamW(self.model.parameters(), lr=float(self.rc["learning_rate"]),
                                     betas=tuple(opt["betas"]), eps=float(opt["eps"]),
                                     weight_decay=float(opt["weight_decay"]), fused=self.device == "cuda")
        self.E = int(self.rc["micro_batch"]) * int(self.rc["grad_accum"])
        if int(self.rc["micro_batch"]) != 1:
            raise SystemExit("this trainer implements micro_batch 1 (no padding)")
        self.total = math.ceil(len(self.train_recs) / self.E) * int(self.rc["epochs"])
        if self.max_steps_override:
            self.total = min(self.total, self.max_steps_override)
        self.sched = get_cosine_schedule_with_warmup(self.opt, num_warmup_steps=int(self.rc["warmup_steps"]),
                                                     num_training_steps=self.total)
        es = self.cfg["early_stopping"]
        self.eval_every = max(int(es["min_eval_every"]), self.total // int(es["evals_per_epoch"]))
        rng = np.random.Generator(np.random.Philox(key=int(self.rc["shuffle_seed"])))
        n = len(self.train_recs)
        self.order = np.concatenate([rng.permutation(n) for _ in range(int(self.rc["epochs"]))])
        self.state: dict[str, Any] = {"step": 0, "curve": [], "best": None, "evals_since_best": 0,
                                      "segments": [], "tokens_seen": 0, "examples_seen": 0, "skipped": 0,
                                      "genes_dropped": 0, "stopped_early": False, "done": False}
        self.max_len = int(self.rc["max_model_len"])

    # ---------------------------------------------------------------------------------------------------- data
    def tokenized(self, rec: dict[str, Any]) -> dict[str, Any]:
        from .examples import tokenize_example

        return tokenize_example(self.tok, rec, self.max_len, bool(self.rc["response_special_tokens"]))

    def _forward_loss_sum(self, p_ids: list[int], r_ids: list[int]):
        torch = self.torch
        ids = p_ids + r_ids[:-1]  # the last response token (EOS) is a label only
        x = torch.tensor([ids], device=self.device)
        keep = torch.arange(len(p_ids) - 1, len(ids), device=self.device)
        y = torch.tensor(r_ids, device=self.device)
        with torch.autocast(self.device, dtype=torch.bfloat16):
            out = self.model(input_ids=x, logits_to_keep=keep, use_cache=False)
        logits = out.logits[0].float()
        assert logits.shape[0] == y.shape[0], (logits.shape, y.shape)
        return torch.nn.functional.cross_entropy(logits, y, reduction="sum")

    def dev_loss(self) -> dict[str, Any]:
        torch = self.torch
        if self.dev_loader_cache is None:
            self.dev_loader_cache = []
            for r in self.dev_recs:
                t = self.tokenized(r)
                if not t["skipped"]:
                    self.dev_loader_cache.append((t["prompt_ids"], t["response_ids"]))
        self.model.eval()
        tot, n = 0.0, 0
        with torch.no_grad():
            for p, r in self.dev_loader_cache:
                tot += float(self._forward_loss_sum(p, r))
                n += len(r)
        self.model.train()
        return {"dev_loss": tot / max(n, 1), "dev_tokens": n, "dev_examples": len(self.dev_loader_cache)}

    # ---------------------------------------------------------------------------------------------------- state
    def ckpt_path(self) -> Path:
        return self.work / "ckpt.pt"

    def save_ckpt(self) -> None:
        torch = self.torch
        t0 = time.time()
        tmp = self.work / f".ckpt.{os.getpid()}.tmp"
        torch.save({"model": self.model.state_dict(), "opt": self.opt.state_dict(), "sched": self.sched.state_dict(),
                    "state": self.state, "total": self.total, "data_sha256": self.man["data_sha256"],
                    "config_sha256": config_sha256(), "system": self.system, "trainer": TRAINER_VERSION}, tmp)
        os.replace(tmp, self.ckpt_path())
        print(f"[train] checkpoint step {self.state['step']} ({time.time() - t0:.0f}s)", flush=True)

    def load_ckpt(self) -> bool:
        torch = self.torch
        p = self.ckpt_path()
        if not p.exists():
            return False
        ck = torch.load(p, map_location="cpu", weights_only=False)
        if ck["data_sha256"] != self.man["data_sha256"] or ck["config_sha256"] != config_sha256() \
                or ck["system"] != self.system or ck["total"] != self.total:
            raise SystemExit(f"checkpoint {p} belongs to another data/config/system/schedule: refusing to resume")
        self.model.load_state_dict(ck["model"])
        self.opt.load_state_dict(ck["opt"])
        self.sched.load_state_dict(ck["sched"])
        self.state = ck["state"]
        del ck
        if self.device == "cuda":
            torch.cuda.empty_cache()
        print(f"[train] resumed at step {self.state['step']}/{self.total}", flush=True)
        return True

    # ---------------------------------------------------------------------------------------------------- loop
    def maybe_eval(self, step: int, force: bool = False) -> None:
        from .export import export_weights

        if not force and step % self.eval_every:
            return
        if any(c["step"] == step for c in self.state["curve"]):
            return
        t0 = time.time()
        ev = self.dev_loss()
        ev.update(step=step, lr=float(self.sched.get_last_lr()[0]), wall_s=round(time.time() - t0, 1),
                  utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
        self.state["curve"].append(ev)
        best = self.state["best"]
        if best is None or ev["dev_loss"] < best["dev_loss"]:
            self.state["best"] = {"step": step, "dev_loss": ev["dev_loss"]}
            self.state["evals_since_best"] = 0
            export_weights(self.model, self.work / "best", self.sc["save_dtype"], self.snapshot)
            write_json_atomic(self.work / "best" / "_best.json", self.state["best"])
            if step == 0:  # the untrained export must equal the parent bit for bit (names, shapes, dtype round trip)
                from .export import compare_to_parent

                cmp = compare_to_parent(self.work / "best", self.snapshot)
                self.state["step0_export_identical_to_parent"] = cmp
                if not cmp["identical"]:
                    raise SystemExit(f"HARD STOP step-0 export differs from the parent: {cmp}")
        elif step > 0:
            self.state["evals_since_best"] += 1
        print(f"[train] eval step {step}: dev_loss {ev['dev_loss']:.5f} (best {self.state['best']['dev_loss']:.5f} "
              f"@ {self.state['best']['step']}; {ev['wall_s']}s)", flush=True)

    def run(self) -> int:
        torch = self.torch
        self.setup()
        resumed = self.load_ckpt()
        if self.state["done"]:
            print("[train] already done", flush=True)
            return 0
        seg = {"job": os.environ.get("SLURM_JOB_ID", "local"), "node": socket.gethostname(),
               "gpu": torch.cuda.get_device_name(0) if self.device == "cuda" else "cpu",
               "start_step": self.state["step"], "resumed": resumed,
               "utc_start": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "wall_s": 0.0}
        self.state["segments"].append(seg)
        t_seg = time.time()
        last_ckpt = time.time()
        every = 60.0 * float(self.cfg["checkpoint"]["every_minutes"])
        patience = int(self.cfg["early_stopping"]["patience"])
        if self.state["step"] == 0:
            self.maybe_eval(0, force=True)  # the frozen parent's dev loss
        t_log, tok_log = time.time(), 0
        while self.state["step"] < self.total:
            step = self.state["step"]
            idx = self.order[step * self.E:(step + 1) * self.E]
            batch = []
            for i in idx:
                t = self.tokenized(self.train_recs[int(i)])
                if t["skipped"]:
                    self.state["skipped"] += 1
                    continue
                self.state["genes_dropped"] += int(t.get("genes_dropped", 0))
                batch.append((t["prompt_ids"], t["response_ids"]))
            n_tok = sum(len(r) for _, r in batch)
            loss_tot = 0.0
            for p, r in batch:
                loss = self._forward_loss_sum(p, r)
                (loss / n_tok).backward()
                loss_tot += float(loss.detach())
            gn = torch.nn.utils.clip_grad_norm_(self.model.parameters(), float(self.rc["max_grad_norm"]))
            self.opt.step()
            self.sched.step()
            self.opt.zero_grad(set_to_none=True)
            self.state["step"] = step + 1
            self.state["tokens_seen"] += int(sum(len(p) + len(r) - 1 for p, r in batch))
            self.state["examples_seen"] += len(batch)
            tok_log += sum(len(p) + len(r) - 1 for p, r in batch)
            if self.state["step"] % 10 == 0 or self.state["step"] == 1:
                dt = time.time() - t_log
                print(f"[train] step {self.state['step']}/{self.total} loss {loss_tot / max(n_tok, 1):.5f} "
                      f"gnorm {float(gn):.3f} lr {self.sched.get_last_lr()[0]:.3e} {tok_log / max(dt, 1e-9):.0f} tok/s "
                      f"mem {(torch.cuda.max_memory_allocated() if self.device == 'cuda' else 0) / 2**30:.1f}G",
                      flush=True)
                t_log, tok_log = time.time(), 0
            self.maybe_eval(self.state["step"], force=self.state["step"] == self.total)
            if self.state["evals_since_best"] >= patience:
                self.state["stopped_early"] = True
                print(f"[train] early stop at step {self.state['step']} (patience {patience})", flush=True)
                break
            seg["wall_s"] = round(time.time() - t_seg, 1)
            near = self.deadline is not None and time.time() > self.deadline
            if _Stop.requested or near:
                self.save_ckpt()
                print(f"[train] stopping for requeue ({_Stop.why or 'deadline'})", flush=True)
                return EXIT_REQUEUE
            if time.time() - last_ckpt > every:
                self.save_ckpt()
                last_ckpt = time.time()
        seg["wall_s"] = round(time.time() - t_seg, 1)
        self.state["done"] = True
        self.save_ckpt()
        return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--system", required=True)
    ap.add_argument("--root", default=None)
    ap.add_argument("--deadline-s", type=float, default=None, help="checkpoint and exit 75 after this many seconds")
    ap.add_argument("--max-steps", type=int, default=None, help="smoke only")
    ap.add_argument("--smoke-dir", default=None, help="smoke only: work dir instead of $PE/models/adapted/<sys>/_work")
    ap.add_argument("--data-dir", default=None, help="smoke only: example files instead of the profile's")
    ap.add_argument("--dev-limit", type=int, default=None, help="smoke only: first N dev examples")
    ap.add_argument("--device", default="cuda", help="smoke only: cpu")
    ap.add_argument("--no-export", action="store_true")
    a = ap.parse_args(argv)
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")  # before CUDA initialises
    signal.signal(signal.SIGTERM, _on_term)
    signal.signal(signal.SIGUSR1, _on_term)
    root = resolve_root(a.root)
    dl = time.time() + a.deadline_s if a.deadline_s else None
    if (a.max_steps or a.dev_limit or a.data_dir) and not a.smoke_dir:
        raise SystemExit("--max-steps/--dev-limit/--data-dir need --smoke-dir")
    tr = Trainer(a.system, root, dl, a.max_steps, Path(a.smoke_dir) if a.smoke_dir else None,
                 Path(a.data_dir) if a.data_dir else None, a.dev_limit, a.device)
    rc = tr.run()
    if rc == 0 and not a.no_export and not a.smoke_dir:
        from .export import finalize

        rep = finalize(tr)
        print(json.dumps(rep, indent=1, sort_keys=True), flush=True)
    return rc


if __name__ == "__main__":
    sys.exit(main())
