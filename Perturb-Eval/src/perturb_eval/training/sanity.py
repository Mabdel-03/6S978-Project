"""Dev-only sanity of an adapted C2S system versus its frozen parent (DR-024; env pe-train, one GPU).

    python -m perturb_eval.training.sanity --system c2s_410m_adapted_g02 [--root R]

Inputs: the profile's 32 sanity dev arms (``sanity_dev.jsonl``: phrase, public control handle, full-arm truth
sentence). The control sentence is the C2S ENGINE's own (``services.c2s_engine.C2SRuntime.control`` on the public
control asset), so the prompt is byte-identical to what the benchmark sends. Greedy HF generation in bf16 (the
served dtype) with left-padded batches of ``sanity.batch``, per-prompt budget ``c2s.max_new_tokens``; this is a
sanity check, not the vLLM parity test.

Metrics per model (adapted, parent), declared before any adapted output:
valid (>= valid_min_genes distinct in-universe genes and <= valid_max_bad_word_frac unknown/repeated words),
exact copy of the control sentence, near copy (>= near_copy_position_match of the first 100 genes at the control's
exact rank), stopped (EOS before the budget), Jaccard of the top-100 genes with the truth (control-vs-truth as the
baseline), and the Pearson correlation of the rank-model readout Δ̂ with the truth's Δ̂. Plus the model card's
cell-type example (greedy, 20 new tokens). Writes ``$PE/models/adapted/<system>/sanity_dev.json``. No test data.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

from ..models import c2s
from ..paths import resolve_root
from .config import data_dir, final_dir, load_config, system_cfg, system_dir, write_json_atomic


def _load(snapshot: str, attn: str, device: str = "cuda"):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(snapshot, local_files_only=True)
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(snapshot, local_files_only=True, dtype=torch.bfloat16,
                                                 attn_implementation=attn).to(device).eval()
    return tok, model


def generate(tok, model, prompts: list[str], budgets: list[int] | int, batch: int, device: str = "cuda"
             ) -> list[dict[str, Any]]:
    import torch

    if isinstance(budgets, int):
        budgets = [budgets] * len(prompts)
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    out: list[dict[str, Any]] = []
    for i in range(0, len(prompts), batch):
        ps, bs = prompts[i:i + batch], budgets[i:i + batch]
        enc = tok(ps, return_tensors="pt", padding=True).to(device)
        with torch.no_grad():
            # use_cache=True: the C2S checkpoints' generation_config sets use_cache false, which re-runs the whole
            # sequence per new token (O(n^2); ~25 min per batch of 8 x 4k tokens on an L40S)
            g = model.generate(**enc, max_new_tokens=max(bs), do_sample=False, pad_token_id=pad, use_cache=True)
        n_in = enc["input_ids"].shape[1]
        for j, b in enumerate(bs):
            new = g[j, n_in:n_in + b].tolist()
            stop = next((k for k, t in enumerate(new) if t == tok.eos_token_id), None)
            gen = new[:stop] if stop is not None else new
            out.append({"text": tok.decode(gen, skip_special_tokens=True), "n_new_tokens": len(gen),
                        "finish": "stop" if stop is not None else "length", "budget": b})
        print(f"[sanity] {min(i + batch, len(prompts))}/{len(prompts)}", flush=True)
    return out


def _jaccard(a: list[str], b: list[str], k: int = 100) -> float:
    x, y = set(a[:k]), set(b[:k])
    return len(x & y) / max(len(x | y), 1)


def _pearson(a: np.ndarray, b: np.ndarray) -> float | None:
    if a.std() == 0 or b.std() == 0:
        return None
    return float(np.corrcoef(a, b)[0, 1])


def arm_metrics(text: str, finish: str, control: list[str], truth: list[str], uni: c2s.Universe, rm: c2s.RankModel,
                sc: dict[str, Any]) -> dict[str, Any]:
    p = c2s.parse_sentence(text, uni)
    bad = (p.n_unknown + p.n_repeats) / max(p.n_tokens, 1)
    valid = len(p.genes) >= int(sc["valid_min_genes"]) and bad <= float(sc["valid_max_bad_word_frac"])
    k = min(100, len(control))
    pos = sum(1 for i in range(k) if i < len(p.genes) and p.genes[i] == control[i]) / max(k, 1)
    d_pred = c2s.readout(p, control, uni, rm)
    t = c2s.parse_sentence(" ".join(truth), uni)
    d_true = c2s.readout(t, control, uni, rm)
    return {"n_genes": len(p.genes), "bad_word_frac": round(bad, 4), "valid": bool(valid),
            "exact_copy": p.genes == list(control), "near_copy": pos >= float(sc["near_copy_position_match"]),
            "top100_position_match": round(pos, 4), "stopped": finish == "stop",
            "jaccard100_truth": round(_jaccard(p.genes, truth), 4),
            "readout_pearson_truth": _pearson(d_pred, d_true)}


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    def mean(k):
        v = [r[k] for r in rows if r[k] is not None]
        return round(float(np.mean(v)), 4) if v else None

    return {"n": len(rows), "valid_frac": mean("valid"), "exact_copy_frac": mean("exact_copy"),
            "near_copy_frac": mean("near_copy"), "stopped_frac": mean("stopped"),
            "mean_n_genes": mean("n_genes"), "mean_jaccard100_truth": mean("jaccard100_truth"),
            "mean_readout_pearson_truth": mean("readout_pearson_truth")}


def run(system: str, root: Path, device: str = "cuda", smoke_limit: int | None = None, smoke_cap: int | None = None,
        smoke_adapted: str | None = None, smoke_out: Path | None = None, smoke_data: Path | None = None
        ) -> dict[str, Any]:
    """Smoke options (CPU code-path checks only) never write into the system directory."""
    import torch

    from ..models.manifest import load_lock
    from ..services.c2s_engine import C2SRuntime

    cfg = load_config()
    sc, scfg = system_cfg(cfg, system), cfg["sanity"]
    ddir = Path(smoke_data) if (smoke_data and smoke_out) else data_dir(root, sc["profile"], cfg)
    arms = [json.loads(x) for x in (ddir / "sanity_dev.jsonl").read_text().splitlines() if x.strip()]
    smoke = bool(smoke_limit or smoke_cap or smoke_adapted or smoke_out)
    if smoke and not smoke_out:
        raise SystemExit("smoke options need --smoke-out")
    arms = arms[:smoke_limit] if smoke_limit else arms
    sdir = Path(smoke_out) if smoke else system_dir(root, system)
    sdir.mkdir(parents=True, exist_ok=True)
    rt = C2SRuntime(system, root / "derived" / "public_assets" / cfg["split_version"], sdir / "_sanity_cache",
                    "sanity", int(cfg["recipe"]["max_model_len"]))
    items = []
    for a in arms:
        ctrl, uni, rm = rt.control(a["control_handle"])
        items.append((a, ctrl, uni, rm, c2s.build_prompt(a["phrase"], ctrl)))
    cells = [json.loads(x) for x in (root / scfg["celltype_inputs"]).read_text().splitlines() if x.strip()]
    from ..engines.c2s_hf import CARD_CELLTYPE

    card_prompts = [CARD_CELLTYPE.format(num_genes=len(c["sentence"].split()), organism=c.get("organism",
                    "Homo sapiens"), cell_sentence=" ".join(c["sentence"].split())) for c in cells]
    res: dict[str, Any] = {"system": system, "profile": sc["profile"], "parent": sc["parent"], "dev_only": True,
                           "n_arms": len(arms), "decoding": "greedy HF bf16, left-padded batches",
                           "criteria": scfg, "models": {}}
    gens_path = sdir / "sanity_dev_generations.jsonl"
    gen_rows = []
    baseline = [{"jaccard100_truth": _jaccard(ctrl, a["truth_genes"].split())} for a, ctrl, *_ in items]
    res["control_vs_truth_mean_jaccard100"] = round(float(np.mean([b["jaccard100_truth"] for b in baseline])), 4)
    adapted = smoke_adapted or str(final_dir(root, system))
    for label, snap in (("adapted", adapted), ("parent", load_lock(sc["parent"])["snapshot"])):
        t0 = time.time()
        tok, model = _load(snap, sc["attn_implementation"], device)
        budgets = [min(c2s.max_new_tokens(len(ctrl), len(tok(p)["input_ids"]), int(cfg["recipe"]["max_model_len"])),
                       smoke_cap or 10**9) for _, ctrl, _, _, p in items]
        outs = generate(tok, model, [it[4] for it in items], budgets, int(scfg["batch"]), device)
        rows = []
        for (a, ctrl, uni, rm, _), o in zip(items, outs):
            m = arm_metrics(o["text"], o["finish"], ctrl, a["truth_genes"].split(), uni, rm, scfg)
            rows.append({"node": a["node"], **m})
            gen_rows.append({"model": label, "node": a["node"], **o})
        card = generate(tok, model, card_prompts, 20, 1, device)
        res["models"][label] = {"snapshot": snap, "summary": summarize(rows), "arms": rows,
                                "celltype_card_example": [{"id": c["id"], "answer": g["text"].strip()}
                                                          for c, g in zip(cells, card)],
                                "wall_s": round(time.time() - t0, 1)}
        del model
        if device == "cuda":
            torch.cuda.empty_cache()
    gens_path.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in gen_rows))
    write_json_atomic(sdir / "sanity_dev.json", res)
    return {k: {"summary": v["summary"], "celltype": [c["answer"] for c in v["celltype_card_example"]]}
            for k, v in res["models"].items()} | {"control_vs_truth_mean_jaccard100":
                                                  res["control_vs_truth_mean_jaccard100"]}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--system", required=True)
    ap.add_argument("--root", default=None)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--smoke-limit", type=int, default=None)
    ap.add_argument("--smoke-cap", type=int, default=None)
    ap.add_argument("--smoke-adapted", default=None)
    ap.add_argument("--smoke-out", default=None)
    ap.add_argument("--smoke-data", default=None)
    a = ap.parse_args(argv)
    if a.device != "cuda" and not a.smoke_out:
        raise SystemExit("--device other than cuda is for smoke runs only (--smoke-out)")
    print(json.dumps(run(a.system, resolve_root(a.root), a.device, a.smoke_limit, a.smoke_cap, a.smoke_adapted,
                         Path(a.smoke_out) if a.smoke_out else None, a.smoke_data), indent=1), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
