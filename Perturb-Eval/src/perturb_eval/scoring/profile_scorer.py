"""P04 vector scoring (spec §7 P04, §13.1), numpy only (runs inside the verifier).

Gold arrays (private ``/tests/gold_profile.npz``): ``genes`` (U, unicode HGNC IDs), ``delta`` and ``se`` (U),
``eligible`` (U bool: control-expression rules), ``target`` (U bool: directly targeted genes, excluded from the main
downstream metric), ``affected_sign`` (U int8: −1/0/+1 from the frozen pointwise rule |Δ̂| − c_ref·se > ε).

* ``delta_profile`` artifact (genes, values on the declared scale): MAE, RMSE, Pearson and Spearman over the
  eligible non-target genes PRESENT in the submission; absent genes reduce ``coverage`` and are never filled with 0.
  A constant prediction has undefined correlation (``None``), with its valid error metrics kept (§7 P04).
* ``ranked_genes`` artifact (genes in rank order, values = predicted sign ±1): signed precision/recall at K = 20, 50,
  100 against the affected set. Rank-only outputs never receive numeric-expression metrics.

Convenience reward: max(0, Pearson) for a profile, precision@50 for a ranked list (0 when undefined); the scientific
endpoints are the metrics themselves, aggregated host-side.
"""

from __future__ import annotations

from typing import Any

import numpy as np

KS = (20, 50, 100)


def _rank(x: np.ndarray) -> np.ndarray:
    order = np.argsort(x, kind="mergesort")
    r = np.empty(len(x), dtype=np.float64)
    r[order] = np.arange(len(x), dtype=np.float64)
    # average ties
    xs = x[order]
    i = 0
    while i < len(xs):
        j = i
        while j + 1 < len(xs) and xs[j + 1] == xs[i]:
            j += 1
        if j > i:
            r[order[i:j + 1]] = (i + j) / 2.0
        i = j + 1
    return r


def _corr(a: np.ndarray, b: np.ndarray) -> float | None:
    if len(a) < 3 or np.std(a) == 0 or np.std(b) == 0:
        return None
    return float(np.corrcoef(a, b)[0, 1])


def score_delta_profile(gold: dict[str, np.ndarray], genes: np.ndarray, values: np.ndarray) -> dict[str, Any]:
    gpos = {g: i for i, g in enumerate(gold["genes"].tolist())}
    keep = gold["eligible"] & ~gold["target"]
    n_eligible = int(keep.sum())
    idx_g, vals = [], []
    for g, v in zip(genes.tolist(), values.tolist()):
        i = gpos.get(g)
        if i is not None and keep[i]:
            idx_g.append(i)
            vals.append(v)
    idx = np.array(idx_g, dtype=np.int64)
    pred = np.array(vals, dtype=np.float64)
    true = gold["delta"][idx].astype(np.float64) if len(idx) else np.zeros(0)
    out: dict[str, Any] = {"n_eligible": n_eligible, "n_scored": int(len(idx)),
                           "coverage": (len(idx) / n_eligible) if n_eligible else 0.0}
    if len(idx) == 0:
        out.update(mae=None, rmse=None, pearson=None, spearman=None, reward=0.0)
        return out
    err = pred - true
    pear = _corr(pred, true)
    spear = _corr(_rank(pred), _rank(true)) if pear is not None else None
    out.update(mae=float(np.mean(np.abs(err))), rmse=float(np.sqrt(np.mean(err ** 2))), pearson=pear,
               spearman=spear, reward=max(0.0, pear) if pear is not None else 0.0)
    return out


def score_ranked(gold: dict[str, np.ndarray], genes: np.ndarray, signs: np.ndarray) -> dict[str, Any]:
    gpos = {g: i for i, g in enumerate(gold["genes"].tolist())}
    aff = gold["affected_sign"].astype(np.int64)
    keep = gold["eligible"] & ~gold["target"]
    n_aff = int(((aff != 0) & keep).sum())
    seq = []
    seen = set()
    for g, s in zip(genes.tolist(), signs.tolist()):
        i = gpos.get(g)
        if i is None or not keep[i] or g in seen:
            continue
        seen.add(g)
        seq.append((i, 1 if s > 0 else -1 if s < 0 else 0))
    out: dict[str, Any] = {"n_affected": n_aff, "n_ranked_valid": len(seq)}
    for k in KS:
        top = seq[:k]
        hits = sum(1 for i, s in top if s != 0 and aff[i] == s)
        out[f"signed_precision_at_{k}"] = hits / k
        out[f"signed_recall_at_{k}"] = (hits / n_aff) if n_aff else None
    out["reward"] = out["signed_precision_at_50"]
    return out
