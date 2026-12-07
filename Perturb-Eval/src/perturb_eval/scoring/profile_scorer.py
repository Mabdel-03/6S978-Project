"""P04 vector scoring (spec §7 P04, §13.1), numpy only (runs inside the verifier).

Gold arrays (private ``/tests/gold_profile.npz``): ``genes`` (U, unicode HGNC IDs), ``delta`` and ``se`` (U),
``eligible`` (U bool: control-expression rules), ``target`` (U bool: directly targeted genes and their readthrough
constituents, excluded from the main downstream metric), ``affected_sign`` (U int8: −1/0/+1 from the frozen pointwise
rule |Δ̂| − c_ref·se > ε).

* ``delta_profile`` artifact (genes, values). Every evaluation set is chosen from GOLD ONLY, on the scorer side, never
  from what the system submitted (spec §7 P04 "select top-K evaluations using measured gold only on the scorer side;
  include all-gene metrics to reveal selection effects"). Over the eligible non-target genes ``keep``:

  - ``all``: every gene of ``keep``;
  - ``gold_top{20,50,100}``: the K genes of ``keep`` with the largest measured |Δ| (ties: HGNC ID ascending);
  - ``affected``: genes of ``keep`` with a non-zero ``affected_sign``;
  - ``submitted``: genes of ``keep`` present in the submission (diagnostic only: this is the set a system chooses).

  A ``keep`` gene absent from the submission is scored as a predicted change of exactly 0 (no change) in every
  gold-selected set, and the per-set ``coverage`` says how many were submitted. The prompt states this rule, so
  submitting fewer genes can never raise a score (DR-028). Per set: Pearson, Spearman and sign agreement (scale-free),
  and, only when the artifact is on the query's declared scale, MAE, MSE, RMSE and skill over no-change
  (1 − MSE/MSE_zero). A profile on a declared native model scale (``NATIVE_DELTA_SCALES``) gets the scale-free
  metrics only; no numeric-expression error is invented for it (spec §7 P04, §13.1 "capability-specific outputs must
  not be conflated"). Skill over the context mean-shift baseline is a host-side ratio of MSEs of the two systems on
  the same episodes and set. A constant prediction has undefined correlation (``None``) with its valid error metrics
  kept (§7 P04).
* ``ranked_genes`` artifact (genes in rank order, values = predicted sign ±1): signed precision/recall at K = 20, 50,
  100 against the gold affected set. Rank-only outputs never receive numeric-expression metrics.

Convenience reward: q01 = max(0, Pearson over ``gold_top50``) (0 when undefined); q02 = signed hits in the top 50 over
the achievable maximum min(50, n_affected) (``normalized_signed_precision_at_50``). The scientific endpoints are the
metrics themselves, aggregated host-side.
"""

from __future__ import annotations

import math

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
    """Pearson r with exactly rounded sums (math.fsum): no BLAS, so host and verifier container agree bitwise
    whatever their BLAS kernels (DR-017)."""
    if len(a) < 3:
        return None
    x, y = [float(v) for v in a], [float(v) for v in b]
    n = len(x)
    mx, my = math.fsum(x) / n, math.fsum(y) / n
    dx, dy = [v - mx for v in x], [v - my for v in y]
    sxx, syy = math.fsum(v * v for v in dx), math.fsum(v * v for v in dy)
    if sxx == 0 or syy == 0:
        return None
    return math.fsum(u * v for u, v in zip(dx, dy)) / math.sqrt(sxx * syy)


NATIVE_DELTA_SCALES = frozenset({"cellgemma_log1p_delta", "c2s_rank_model_log1p_delta"})
REWARD_SET = "gold_top50"


def _mean(v: list[float]) -> float:
    return math.fsum(v) / len(v)


def gold_sets(gold: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Evaluation sets (indices into the gold universe) chosen from gold alone."""
    keep = np.asarray(gold["eligible"], bool) & ~np.asarray(gold["target"], bool)
    idx = np.where(keep)[0]
    genes = gold["genes"]
    mag = np.abs(np.asarray(gold["delta"], np.float64))
    # |delta| descending, ties by gene ID ascending: lexsort uses the LAST key as primary
    order = idx[np.lexsort((genes[idx], -mag[idx]))]
    sets = {"all": idx}
    for k in KS:
        sets[f"gold_top{k}"] = np.sort(order[:k])
    sets["affected"] = idx[np.asarray(gold["affected_sign"])[idx] != 0]
    return sets


def _set_metrics(pred: np.ndarray, true: np.ndarray, have: np.ndarray, numeric: bool) -> dict[str, Any]:
    n = int(len(true))
    out: dict[str, Any] = {"n": n, "n_submitted": int(have.sum()), "coverage": (float(have.sum()) / n) if n else None,
                           "pearson": None, "spearman": None, "sign_agreement": None, "mae": None, "mse": None,
                           "rmse": None, "mse_no_change": None, "skill_vs_no_change": None}
    if n == 0:
        return out
    pear = _corr(pred, true)
    out["pearson"] = pear
    out["spearman"] = _corr(_rank(pred), _rank(true)) if pear is not None else None
    nz = true != 0
    if nz.any():
        out["sign_agreement"] = float(np.sum(np.sign(pred[nz]) == np.sign(true[nz]))) / int(nz.sum())
    if numeric:
        err = [float(x) for x in (pred - true)]
        mse = _mean([e * e for e in err])
        mse0 = _mean([float(t) * float(t) for t in true])
        out.update(mae=_mean([abs(e) for e in err]), mse=mse, rmse=math.sqrt(mse), mse_no_change=mse0,
                   skill_vs_no_change=(1.0 - mse / mse0) if mse0 > 0 else None)
    return out


def score_delta_profile(gold: dict[str, np.ndarray], genes: np.ndarray, values: np.ndarray,
                        numeric: bool = True) -> dict[str, Any]:
    """``numeric``: the artifact is on the query's declared scale (error metrics valid); False for a native scale."""
    gpos = {g: i for i, g in enumerate(gold["genes"].tolist())}
    keep = np.asarray(gold["eligible"], bool) & ~np.asarray(gold["target"], bool)
    u = len(gpos)
    pred = np.zeros(u, np.float64)
    have = np.zeros(u, bool)
    n_dup = n_out = n_excl = 0
    for g, v in zip(genes.tolist(), values.tolist()):
        i = gpos.get(g)
        if i is None:
            n_out += 1
        elif have[i]:
            n_dup += 1  # first occurrence wins
        elif not keep[i]:
            n_excl += 1
            have[i] = True
        else:
            pred[i] = float(v)
            have[i] = True
    have &= keep
    true = np.asarray(gold["delta"], np.float64)
    sets = gold_sets(gold)
    sets["submitted"] = np.where(have)[0]
    per = {name: _set_metrics(pred[ix], true[ix], have[ix], numeric) for name, ix in sets.items()}
    out: dict[str, Any] = {"numeric_scale": bool(numeric), "n_eligible": int(keep.sum()),
                           "n_scored": int(have.sum()), "coverage": per["all"]["coverage"] or 0.0,
                           "n_duplicate_genes": n_dup, "n_outside_universe": n_out,
                           "n_excluded_submitted": n_excl, "reward_set": REWARD_SET}
    for name, m in per.items():
        for k, v in m.items():
            out[f"{name}.{k}"] = v
    # headline fields kept under their old names, now over the gold-selected reward set (absent genes = 0)
    r = per[REWARD_SET]
    out.update(pearson=r["pearson"], spearman=r["spearman"], mae=r["mae"], rmse=r["rmse"],
               reward=max(0.0, r["pearson"]) if r["pearson"] is not None else 0.0)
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
    # reward: signed hits in the top 50 over the achievable maximum min(50, n_affected), so a perfect ranking scores
    # 1.0 whatever the number of affected genes (raw precision/recall at k stay as metrics)
    hits50 = round(out["signed_precision_at_50"] * 50)
    out["normalized_signed_precision_at_50"] = (hits50 / min(50, n_aff)) if n_aff else None
    out["reward"] = out["normalized_signed_precision_at_50"] or 0.0
    return out
