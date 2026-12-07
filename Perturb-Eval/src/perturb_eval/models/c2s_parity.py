"""C2S HF-vs-vLLM greedy parity (criteria pre-declared in configs/models/parity.yaml, block ``c2s``)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from ..paths import CONFIG_DIR
from . import c2s


def criteria() -> dict[str, Any]:
    return yaml.safe_load((CONFIG_DIR / "models" / "parity.yaml").read_text())["c2s"]


def _boot(x: np.ndarray, B: int, seed: int, level: float) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    bs = x[rng.integers(0, len(x), (B, len(x)))].mean(1)
    a = (1 - level) / 2
    return float(x.mean()), float(np.quantile(bs, a)), float(np.quantile(bs, 1 - a))


def analyze(sysdir: Path, rt, plan_rows: list[dict[str, Any]], specs: dict[str, Any]) -> dict[str, Any]:
    """``specs``: profile key -> ProfileSpec for the plan rows (same order as the HF prompts)."""
    crit = criteria()
    hf = {j["id"]: j for j in map(json.loads, (sysdir / "hf" / "parity.hf.jsonl").read_text().splitlines()) if j}
    per = []
    for key, sp in specs.items():
        p = sysdir / "profiles" / key[:2] / f"{key}.d0.json"
        if key not in hf or not p.exists():
            continue
        vl = json.loads(p.read_text())
        sent, uni, model = rt.control(sp.handle)
        ph, pv = c2s.parse_sentence(hf[key]["text"], uni), c2s.parse_sentence(vl["text"], uni)
        dh, dv = c2s.readout(ph, sent, uni, model), c2s.readout(pv, sent, uni, model)
        moved = np.flatnonzero((dh != 0) | (dv != 0))
        rp = float(np.corrcoef(dh[moved], dv[moved])[0, 1]) if len(moved) > 2 and dh[moved].std() > 0 \
            and dv[moved].std() > 0 else None
        a100, b100 = set(ph.genes[:100]), set(pv.genes[:100])
        fd = next((i for i, (x, y) in enumerate(zip(ph.genes, pv.genes)) if x != y), min(len(ph.genes), len(pv.genes)))
        per.append({"key": key, "decoder": sp.notes.get("decoder"), "text": sp.text,
                    "exact_text": c2s.clean_completion(hf[key]["text"]) == c2s.clean_completion(vl["text"]),
                    "first_divergent_gene": fd,
                    "jaccard_top100": len(a100 & b100) / len(a100 | b100) if (a100 or b100) else 1.0,
                    "jaccard_all": (len(set(ph.genes) & set(pv.genes)) / len(set(ph.genes) | set(pv.genes))
                                    if (ph.genes or pv.genes) else 1.0),
                    "residual_pearson": rp, "n_genes_hf": len(ph.genes), "n_genes_vllm": len(pv.genes),
                    "finish_hf": hf[key].get("finish"), "finish_vllm": vl.get("finish_reason"),
                    "copy_rate_hf": float(np.mean([g in set(sent) for g in ph.genes])) if ph.genes else None})
    out: dict[str, Any] = {"n_prompts": len(per), "criteria": crit, "metrics": {}}
    fails = []
    bs = crit["bootstrap"]
    for m, c in crit["primary"].items():
        x = np.array([r[m] for r in per if r[m] is not None], float)
        if not len(x):
            out["metrics"][m] = {"n": 0, "passed": False}
            fails.append(m)
            continue
        mean, lo, hi = (float(v) for v in _boot(x, bs["B"], bs["seed"], bs["level"]))
        ok = bool(mean >= c["min_mean"] and lo >= c["min_ci_lower"])
        out["metrics"][m] = {"n": len(x), "mean": mean, "ci": [lo, hi], **c, "passed": ok}
        if not ok:
            fails.append(m)
    out["metrics"]["exact_text_rate"] = float(np.mean([r["exact_text"] for r in per])) if per else None
    out["metrics"]["first_divergent_gene_median"] = float(np.median([r["first_divergent_gene"] for r in per])) \
        if per else None
    if per:
        ratio = np.mean([r["n_genes_vllm"] for r in per]) / max(1e-9, np.mean([r["n_genes_hf"] for r in per]))
        lo, hi = crit["list_length_ratio"]
        out["metrics"]["n_genes_ratio"] = {"value": float(ratio), "bounds": [lo, hi], "passed": bool(lo <= ratio <= hi)}
        if not lo <= ratio <= hi:
            fails.append("list_length_ratio")
    ct_hf = sysdir / "hf" / "celltype.hf.jsonl"
    ct_vl = sorted(sysdir.glob("celltype.vllm.*.jsonl"))
    if ct_hf.exists() and ct_vl:
        a = {j["id"]: j["answer"] for j in map(json.loads, ct_hf.read_text().splitlines()) if j}
        b = {j["id"]: j["answer"] for j in map(json.loads, ct_vl[-1].read_text().splitlines()) if j}
        match = [a[k].strip() == b.get(k, "").strip() for k in a]
        out["celltype"] = {"hf": a, "vllm": b, "exact_match_rate": float(np.mean(match)) if match else None}
        if not match or np.mean(match) < crit["celltype_exact_match"]:
            fails.append("celltype_exact_match")
    else:
        fails.append("celltype outputs missing")
    out["failures"] = fails
    out["passed"] = not fails
    out["per_prompt"] = per
    return out
