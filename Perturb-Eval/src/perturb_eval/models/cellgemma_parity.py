"""HF-vs-vLLM distributional parity for CellGemma (DR-004; criteria pre-declared in configs/models/parity.yaml).

Sampled generation cannot be byte-compared across engines; instead the vLLM engine must be as similar to the HF
reference as the HF reference is to itself. For each parity prompt, similarity metrics are computed on the parsed
output lists and on the decoder reconstruction (models.cellgemma, the card's exact semantics):

* signed_jaccard      |A ∩ B| / |A ∪ B| over {(gene, sign)} of the first-place lists
* up_jaccard / down_jaccard
* signed_top50        signed overlap of the first 50 listed genes / 50
* sign_agreement_shared  fraction of genes listed by both with the same sign
* residual_pearson    Pearson of (Δ̂ - (baseline - control)) over the union of listed genes
* delta_pearson_universe Pearson of Δ̂ over the decoder universe (inflated by the shared baseline; secondary)

D(p) = mean cross-engine similarity - within-HF similarity; pass if the bootstrap CI lower bound of mean D >= -tol.
"""

from __future__ import annotations

import itertools
import json
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from ..paths import CONFIG_DIR
from . import cellgemma as cg


def criteria(system: str = "cellgemma_e4b") -> dict[str, Any]:
    return yaml.safe_load((CONFIG_DIR / "models" / "parity.yaml").read_text())[system]


def _pearson(a: np.ndarray, b: np.ndarray) -> float | None:
    if len(a) < 3 or np.std(a) == 0 or np.std(b) == 0:
        return None
    return float(np.corrcoef(a, b)[0, 1])


def similarity(pa: cg.Parsed, pb: cg.Parsed, da: np.ndarray, db: np.ndarray, base_minus_ctrl: np.ndarray,
               order: dict[str, int]) -> dict[str, float | None]:
    sa, sb = set(pa.ranked), set(pb.ranked)
    ua, ub = set(pa.up), set(pb.up)
    na, nb = set(pa.down), set(pb.down)

    def jac(x, y):
        return len(x & y) / len(x | y) if (x or y) else 1.0

    la, lb = dict(pa.ranked), dict(pb.ranked)
    shared = set(la) & set(lb)
    union = sorted({order[g] for g in set(la) | set(lb)})
    ra, rb = (da - base_minus_ctrl)[union], (db - base_minus_ctrl)[union]
    return {"signed_jaccard": jac(sa, sb), "up_jaccard": jac(ua, ub), "down_jaccard": jac(na, nb),
            "signed_top50": len(set(pa.ranked[:50]) & set(pb.ranked[:50])) / 50.0,
            "sign_agreement_shared": (sum(la[g] == lb[g] for g in shared) / len(shared)) if shared else None,
            "residual_pearson": _pearson(ra, rb), "delta_pearson_universe": _pearson(da, db)}


def _boot_ci(x: np.ndarray, B: int, seed: int, level: float) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    m = rng.integers(0, len(x), (B, len(x)))
    bs = x[m].mean(1)
    a = (1 - level) / 2
    return float(x.mean()), float(np.quantile(bs, a)), float(np.quantile(bs, 1 - a))


def analyze(run_dir: Path, rt, plan_rows: list[dict[str, Any]], hf_path: Path) -> dict[str, Any]:
    """``rt``: CellGemmaRuntime (offline is fine: generations are read from the run's cache)."""
    crit = criteria()
    hf: dict[str, dict[int, dict]] = {}
    for line in hf_path.read_text().splitlines():
        if line.strip():
            j = json.loads(line)
            hf.setdefault(j["id"], {})[int(j["draw"])] = j
    per, eng = [], {"hf": [], "vllm": []}
    for row in plan_rows:
        key, dec_name = row["key"], row["decoder"]
        vl = {}
        for d in (0, 1):
            p = run_dir / "cellgemma" / "profiles" / key[:2] / f"{key}.d{d}.json"
            if p.exists():
                vl[d] = json.loads(p.read_text())
        h = hf.get(key, {})
        if len(vl) < 2 or len(h) < 2:
            continue
        dec = rt.decoder(dec_name)
        ctrl, base, _ = rt.control(row["handle"], dec_name)
        bmc = base - ctrl
        parsed, deltas = {}, {}
        for tag, recs, fin_key in (("hf", h, "finish"), ("vllm", vl, "finish_reason")):
            for d in (0, 1):
                ps = cg.parse_output(recs[d]["text"], dec)
                parsed[(tag, d)], deltas[(tag, d)] = ps, cg.reconstruct(ps, ctrl, base, dec)
                eng[tag].append({"n_listed": len(ps.ranked), "finish_length": recs[d].get(fin_key) == "length",
                                 "unknown_rate": ps.n_unknown / max(1, ps.n_tokens), "n_repeats": ps.n_repeats})
        sim = lambda a, b: similarity(parsed[a], parsed[b], deltas[a], deltas[b], bmc, dec.order)  # noqa: E731
        w_hf, w_vl = sim(("hf", 0), ("hf", 1)), sim(("vllm", 0), ("vllm", 1))
        cross = [sim(("hf", i), ("vllm", j)) for i, j in itertools.product((0, 1), (0, 1))]
        rec = {"key": key, "decoder": dec_name, "source_id": row["source_id"], "modality": row["modality"]}
        for m in w_hf:
            cv = [c[m] for c in cross if c[m] is not None]
            rec[m] = {"within_hf": w_hf[m], "within_vllm": w_vl[m], "cross": float(np.mean(cv)) if cv else None}
        per.append(rec)
    out: dict[str, Any] = {"n_profiles": len(per), "criteria": crit, "metrics": {}, "rates": {}, "by_decoder": {}}
    bs = crit["bootstrap"]
    fails = []
    for m in list(crit["primary"]) + list(crit["secondary"]):
        rows = [(r[m]["cross"], r[m]["within_hf"], r[m]["within_vllm"]) for r in per
                if r[m]["cross"] is not None and r[m]["within_hf"] is not None]
        if not rows:
            out["metrics"][m] = {"n": 0}
            continue
        arr = np.array(rows, float)
        mean_d, lo, hi = _boot_ci(arr[:, 0] - arr[:, 1], bs["B"], bs["seed"], bs["level"])
        rec = {"n": len(rows), "cross_mean": float(arr[:, 0].mean()), "within_hf_mean": float(arr[:, 1].mean()),
               "within_vllm_mean": float(arr[:, 2].mean()), "D_mean": mean_d, "D_ci": [lo, hi]}
        if m in crit["primary"]:
            tol = crit["primary"][m]["tolerance"]
            rec.update(tolerance=tol, passed=lo >= -tol)
            if not rec["passed"]:
                fails.append(m)
        out["metrics"][m] = rec
    for tag in ("hf", "vllm"):
        e = eng[tag]
        out["rates"][tag] = {"n": len(e), "finish_length": float(np.mean([x["finish_length"] for x in e])) if e else None,
                             "unknown_token_rate": float(np.mean([x["unknown_rate"] for x in e])) if e else None,
                             "mean_n_listed": float(np.mean([x["n_listed"] for x in e])) if e else None,
                             "mean_repeats": float(np.mean([x["n_repeats"] for x in e])) if e else None}
    if eng["hf"] and eng["vllm"]:
        for k, bound in crit["rates"].items():
            key = "finish_length" if k == "finish_length" else "unknown_token_rate"
            diff = abs(out["rates"]["vllm"][key] - out["rates"]["hf"][key])
            out["rates"][f"{k}_abs_diff"] = {"value": diff, "bound": bound, "passed": diff <= bound}
            if diff > bound:
                fails.append(k)
        ratio = out["rates"]["vllm"]["mean_n_listed"] / max(1e-9, out["rates"]["hf"]["mean_n_listed"])
        lo, hi = crit["list_length_ratio"]
        out["rates"]["list_length_ratio"] = {"value": ratio, "bounds": [lo, hi], "passed": lo <= ratio <= hi}
        if not lo <= ratio <= hi:
            fails.append("list_length_ratio")
    for d in sorted({r["decoder"] for r in per}):
        sub = [r for r in per if r["decoder"] == d]
        out["by_decoder"][d] = {m: {"cross": float(np.mean([r[m]["cross"] for r in sub if r[m]["cross"] is not None])),
                                    "within_hf": float(np.mean([r[m]["within_hf"] for r in sub
                                                                if r[m]["within_hf"] is not None]))}
                                for m in crit["primary"]}
        out["by_decoder"][d]["n"] = len(sub)
    if len(per) < crit["min_profiles"]:
        fails.append(f"only {len(per)} complete profiles (< {crit['min_profiles']})")
    out["failures"] = fails
    out["passed"] = not fails
    out["per_profile"] = per
    return out
