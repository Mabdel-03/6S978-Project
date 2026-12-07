"""Export of the adapted C2S weights (DR-024): HF-format snapshot + training manifest + model lock.

``export_weights`` writes the current weights as ONE ``model.safetensors`` holding exactly the parent snapshot's tensor
names and shapes (tied ``lm_head`` dropped as in the parent), cast to the system's ``save_dtype`` (the parent's own
stored dtype: Pythia float32, Gemma-2 bfloat16). ``finalize`` assembles ``$PE/models/adapted/<system>/final/``:

* ``model.safetensors``      the best-dev-loss weights (early-stopping selection);
* every non-weight file of the parent snapshot, byte-identical (config, generation config, tokenizer files), except
  the parent's own ``trainer_state.json`` (not this model's training state);
* ``training_manifest.json`` data hash, recipe, steps, compute, early-stopping curve, git head, source hashes;

then makes the files read-only and writes ``locks/models/<system>.json`` with ``models.resolve.lock_snapshot`` (the
existing lock format; ``revision`` = the snapshot's files digest, as a local snapshot has no hub commit).
"""

from __future__ import annotations

import json
import os
import shutil
import struct
import time
from pathlib import Path
from typing import Any

from .config import final_dir, system_dir, write_json_atomic

WEIGHT_SUFFIXES = (".safetensors",)
SKIP_PARENT_FILES = {"model.safetensors.index.json", "trainer_state.json"}
ST_DTYPES = {"float32": "F32", "bfloat16": "BF16", "float16": "F16"}
# checkpoint name -> in-memory name where transformers 5 renames on load (conversion_mapping: GPTNeoXForCausalLM
# ``^embed_out.`` -> ``lm_head.``). The export writes the PARENT's names, so vLLM loads it exactly as the parent.
CHECKPOINT_ALIASES = {"embed_out.weight": "lm_head.weight"}


def compare_to_parent(dest: Path, parent_snapshot: str) -> dict[str, Any]:
    """Tensor-by-tensor equality of an export with the parent (used on the step-0 export: must be bit-identical,
    which proves the name mapping and the dtype round trip)."""
    import torch
    from safetensors import safe_open

    par = {}
    for p in sorted(Path(parent_snapshot).glob("*.safetensors")):
        with safe_open(str(p.resolve()), framework="pt") as f:
            for k in f.keys():
                par[k] = (p.resolve(), k)
    diff, n = [], 0
    with safe_open(str(Path(dest) / "model.safetensors"), framework="pt") as g:
        keys = list(g.keys())
        if set(keys) != set(par):
            return {"identical": False, "problem": "tensor names differ"}
        for k in keys:
            with safe_open(str(par[k][0]), framework="pt") as f:
                a = f.get_tensor(k)
            b = g.get_tensor(k)
            n += 1
            if a.shape != b.shape or not torch.equal(a.to(b.dtype), b):
                diff.append(k)
    return {"identical": not diff, "n_tensors": n, "differing": diff[:10]}


def safetensors_header(p: Path) -> dict[str, Any]:
    with open(p, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        h = json.loads(f.read(n))
    h.pop("__metadata__", None)
    return h


def snapshot_tensors(snap: Path) -> dict[str, dict[str, Any]]:
    """name -> {dtype, shape} over every safetensors file of a snapshot (shards included)."""
    out: dict[str, dict[str, Any]] = {}
    for p in sorted(Path(snap).glob("*.safetensors")):
        for k, v in safetensors_header(p.resolve()).items():
            if k in out:
                raise RuntimeError(f"tensor {k} in two files of {snap}")
            out[k] = {"dtype": v["dtype"], "shape": list(v["shape"])}
    if not out:
        raise RuntimeError(f"no safetensors in {snap}")
    return out


def export_weights(model, dest: Path, save_dtype: str, parent_snapshot: str | None = None) -> dict[str, Any]:
    """Atomic ``dest/model.safetensors`` with the parent's tensor names and shapes in ``save_dtype``."""
    import torch
    from safetensors.torch import save_file

    snap = Path(parent_snapshot or model.config._name_or_path)
    spec = snapshot_tensors(snap)
    sd = model.state_dict()
    src = {k: (k if k in sd else CHECKPOINT_ALIASES.get(k)) for k in spec}
    missing = sorted(k for k, m in src.items() if m not in sd)
    extra = sorted(set(sd) - set(src.values()))
    if missing:
        raise RuntimeError(f"model lacks parent tensors {missing[:5]}")
    for k in extra:
        if k != "lm_head.weight" or not getattr(model.config, "tie_word_embeddings", False):
            raise RuntimeError(f"model has tensors the parent does not store: {extra[:5]}")
    dt = getattr(torch, save_dtype)
    tensors = {}
    for k, s in spec.items():
        t = sd[src[k]].detach()
        if list(t.shape) != s["shape"]:
            raise RuntimeError(f"{k}: shape {list(t.shape)} != parent {s['shape']}")
        tensors[k] = t.to(device="cpu", dtype=dt).contiguous()
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    tmp = dest / f".model.safetensors.{os.getpid()}.tmp"
    save_file(tensors, str(tmp), metadata={"format": "pt"})
    os.replace(tmp, dest / "model.safetensors")
    del tensors
    return {"n_tensors": len(spec), "dtype": save_dtype}


def check_export(final: Path, parent_snapshot: str, save_dtype: str) -> list[str]:
    """Problems with an exported snapshot (empty = tensor names/shapes = parent, dtype = save_dtype, configs equal)."""
    probs = []
    par = snapshot_tensors(Path(parent_snapshot))
    got = snapshot_tensors(final)
    if set(par) != set(got):
        probs.append(f"tensor names differ: -{sorted(set(par) - set(got))[:3]} +{sorted(set(got) - set(par))[:3]}")
    for k in set(par) & set(got):
        if par[k]["shape"] != got[k]["shape"]:
            probs.append(f"{k}: shape {got[k]['shape']} != {par[k]['shape']}")
        if got[k]["dtype"] != ST_DTYPES[save_dtype]:
            probs.append(f"{k}: dtype {got[k]['dtype']} != {ST_DTYPES[save_dtype]}")
    for name in os.listdir(parent_snapshot):
        if name.endswith(WEIGHT_SUFFIXES) or name in SKIP_PARENT_FILES:
            continue
        a, b = Path(parent_snapshot) / name, final / name
        if not b.exists() or a.resolve().read_bytes() != b.read_bytes():
            probs.append(f"{name}: not byte-identical to the parent")
    return probs[:20]


def finalize(tr) -> dict[str, Any]:
    """Assemble ``final/`` from the best checkpoint of a finished Trainer, then write the model lock."""
    from ..models.resolve import LOCK_DIR, lock_snapshot
    from .trainer import TRAINER_VERSION, git_state

    root, system, sc = tr.root, tr.system, tr.sc
    best_dir = tr.work / "best"
    best = json.loads((best_dir / "_best.json").read_text())
    final = final_dir(root, system)
    if final.exists() and (LOCK_DIR / f"{system}.json").exists():
        return {"system": system, "final": str(final), "note": "already finalized"}
    tmp = final.with_name(final.name + ".tmp")
    if tmp.exists():
        for p in tmp.iterdir():
            p.chmod(0o644)
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    snap = Path(tr.snapshot)
    copied = []
    for p in sorted(snap.iterdir()):
        if p.is_dir() or p.name.endswith(WEIGHT_SUFFIXES) or p.name in SKIP_PARENT_FILES:
            continue
        shutil.copyfile(p.resolve(), tmp / p.name)
        copied.append(p.name)
    shutil.copyfile(best_dir / "model.safetensors", tmp / "model.safetensors")
    st = tr.state
    segs = st["segments"]
    gpu_h = sum(s["wall_s"] for s in segs) / 3600.0
    tm = {
        "schema_version": "1.0.0", "decision": "DR-024", "system_id": system, "regime": "adapted",
        "parent_system": sc["parent"], "parent_repo": tr.parent_lock["repo_id"],
        "parent_revision": tr.parent_lock["revision"], "parent_files_digest": tr.parent_lock["files_digest"],
        "split_profile": sc["profile"], "split_version": tr.cfg["split_version"],
        "exposure": "exposure_confirmed for every training arm (data manifest 'arms'); evaluate only on the test "
                    f"split of profile {sc['profile']}",
        "data": {"data_version": tr.man["data_version"], "data_sha256": tr.man["data_sha256"],
                 "examples_sha256": tr.man["examples_sha256"], "leakage_check_sha256": tr.man["leakage_check_sha256"],
                 "n_train_examples": tr.man["files"]["train"]["n_examples"],
                 "n_dev_examples": tr.man["files"]["dev"]["n_examples"],
                 "n_train_arms": tr.man["files"]["train"]["n_arms"], "n_dev_arms": tr.man["files"]["dev"]["n_arms"],
                 "reads_sha256": tr.man["reads_sha256"], "selection_digest": tr.man["selection"]["selection_digest"]},
        "config_sha256": tr.man["config_sha256"], "recipe": tr.rc, "early_stopping_cfg": tr.cfg["early_stopping"],
        "system_cfg": sc, "trainer_version": TRAINER_VERSION,
        "steps": {"planned": tr.total, "completed": st["step"], "eval_every": tr.eval_every,
                  "stopped_early": st["stopped_early"], "best_step": best["step"],
                  "examples_seen": st["examples_seen"], "tokens_seen": st["tokens_seen"],
                  "skipped_examples": st["skipped"], "genes_dropped_for_budget": st["genes_dropped"]},
        "best_dev_loss": best["dev_loss"], "parent_dev_loss": next((c["dev_loss"] for c in st["curve"]
                                                                   if c["step"] == 0), None),
        "early_stopping_curve": st["curve"],
        "compute": {"gpu_hours": round(gpu_h, 3), "n_gpus": 1, "segments": segs,
                    "note": "wall time of recorded segments (a hard kill without checkpoint is not counted)"},
        "export": {"save_dtype": sc["save_dtype"], "weights": "model.safetensors (best dev loss)",
                   "copied_from_parent": copied},
        "git": git_state(), "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    write_json_atomic(tmp / "training_manifest.json", tm)
    probs = check_export(tmp, str(snap), sc["save_dtype"])
    if probs:
        raise SystemExit("export check failed: " + "; ".join(probs))
    if final.exists():
        for p in final.iterdir():
            p.chmod(0o644)
        shutil.rmtree(final)
    os.replace(tmp, final)
    for p in final.iterdir():
        p.chmod(0o444)
    lock = lock_snapshot(system, {"repo": f"perturb-eval-local/{system}"}, final)
    lock["revision"] = lock["files_digest"]
    lock.update({"regime": "adapted", "parent_system": sc["parent"], "split_profile": sc["profile"],
                 "data_sha256": tr.man["data_sha256"], "local_snapshot": True})
    from ..models.manifest import verify_snapshot

    vp = verify_snapshot(lock, full=True)
    if vp:
        raise SystemExit("new lock does not verify: " + "; ".join(vp))
    LOCK_DIR.mkdir(parents=True, exist_ok=True)
    write_json_atomic(LOCK_DIR / f"{system}.json", lock)
    summary = {"system": system, "final": str(final), "lock": str(LOCK_DIR / f"{system}.json"),
               "files_digest": lock["files_digest"], "best": best, "parent_dev_loss": tm["parent_dev_loss"],
               "steps": tm["steps"], "gpu_hours": tm["compute"]["gpu_hours"]}
    write_json_atomic(system_dir(root, system) / "export_summary.json", summary)
    return summary
