"""Direction-given-change readout (DR-053 §3.3; ``configs/runs/headline_rules.yaml`` ``direction_readout``).

Secondary and descriptive, never in the Holm family. It asks: when the gene really moved (gold up or down at the
family's primary margin), did the model put more weight on the right direction?

* Population: eligible direction3 queries of P03/P06/P07/P08/P09 (P09 on D09 = P09t) whose gold is up or down. For
  P06 only the contrast (component c) enters: the cell's headline eligibility is computed on contrast labels, and the
  arm queries a and b ask a different question at a different margin (DR-056, audit C7).
* Cells are split by gold ``variant`` like the main tables, so information regimes are never pooled (audit C2).
  Models answered every query as usual; rows are selected by gold only here, host-side, so nothing reaches a model.
* Score: s = P(up) / (P(up) + P(down)) from the submission the verifier validated (``QRow.probs`` is set only for
  scored answers); P(no change) does not enter. A label-only answer is its one-hot vector. s = 0.5 (including
  P(up) + P(down) = 0) is ``tied``.
* Sign accuracy: gold up is correct iff s > 0.5, gold down iff s < 0.5; ties and model failures (invalid_output,
  length_limit, missing answer, abstained, ...) are incorrect. Balanced = mean of the up and down recalls (chance 0.5).
* AUROC of s between gold up and gold down (Mann-Whitney with midranks); a failure enters at s = 0.5 (B6).
* ``unsupported_interface`` and ``protocol_only`` rows are excluded and counted.
* Status: ``headline`` only where the cell's up and down classes each reach K_eff >= 30 in the train/dev labels
  (``headline_eligibility.json``) AND the scored cohort itself has >= 30 up and >= 30 down clusters (the registry's
  estimability minimum, ``primary.MIN_CLUSTERS``); otherwise ``descriptive`` (or ``not_assessed``) with the reason.
* Cluster bootstrap over the gold cluster_id: B = 2,000, seed 20261207, 95% percentile intervals; both metrics are
  recomputed on each draw of whole clusters (a draw with no up or no down cluster is skipped and counted). Two systems
  are compared on the same queries with the same draws (``paired``).

Deterministic for fixed inputs (T-A09). The scorer, per_query rows and task trees are unchanged.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from typing import Any, Sequence

import numpy as np

from .aggregate import BOOT_B, BOOT_SEED, QRow, _r, _view_label, cell_key as aggregate_cell_key, split_cell_key, variant_of

FAMILIES = ("P03", "P06", "P07", "P08", "P09")
CELL_ALIASES = {"P09/D09": "P09t/D09"}
CONTRAST_ONLY = {"P06": "c"}  # family -> the gold ``component`` its headline eligibility is computed on
EXCLUDED_STATUSES = ("unsupported_interface", "protocol_only")
CHUNK = 250  # bootstrap draws per vectorised block (bounds memory for large cohorts)


def sign_score(probs: dict[str, float] | None, label: str | None) -> tuple[float | None, str]:
    """(s, how). s is None for a model failure (no validated answer)."""
    if probs:
        pu, pdn = float(probs.get("up", 0.0) or 0.0), float(probs.get("down", 0.0) or 0.0)
        if pu + pdn <= 0.0:
            return 0.5, "zero_directional_mass"
        return pu / (pu + pdn), "probabilities"
    if label is not None:
        return {"up": 1.0, "down": 0.0}.get(label, 0.5), "label_only"
    return None, "failed"


def population(rows: Sequence[QRow], families: Sequence[str] = FAMILIES) -> tuple[list[QRow], dict[str, int]]:
    """Readout rows and the counts of what was left out (by reason)."""
    keep, out = [], Counter()
    for r in rows:
        if r.family not in families or r.kind != "direction3" or not r.eligible:
            continue
        if r.family in CONTRAST_ONLY and r.strata.get("component") != CONTRAST_ONLY[r.family]:
            out[f"{r.family}_not_contrast"] += 1
            continue
        if r.gold not in ("up", "down"):
            out["gold_not_up_or_down"] += 1
            continue
        if r.estatus in EXCLUDED_STATUSES or r.qstatus in EXCLUDED_STATUSES:
            out[r.qstatus if r.qstatus in EXCLUDED_STATUSES else r.estatus] += 1
            continue
        keep.append(r)
    return keep, dict(sorted(out.items()))


def _arrays(rows: Sequence[QRow]) -> dict[str, Any]:
    sc = [sign_score(r.probs if r.qstatus == "scored" else None, r.label if r.qstatus == "scored" else None)
          for r in rows]
    y = np.array([1 if r.gold == "up" else 0 for r in rows], dtype=np.int64)
    fail = np.array([x is None for x, _ in sc], dtype=bool)
    sv = np.array([0.5 if x is None else float(x) for x, _ in sc], dtype=np.float64)
    correct = (np.where(y == 1, sv > 0.5, sv < 0.5) & ~fail).astype(np.float64)
    keys = sorted({r.cluster for r in rows})
    kidx = {k: i for i, k in enumerate(keys)}
    cid = np.array([kidx[r.cluster] for r in rows], dtype=np.int64)
    c = len(keys)
    up, dn = y == 1, y == 0
    uniq, vidx = np.unique(sv, return_inverse=True)
    return {"s": sv, "y": y, "fail": fail, "correct": correct, "cid": cid, "n_clusters": c,
            "how": [h for _, h in sc], "status": [r.qstatus for r in rows],
            # per-cluster sufficient statistics of the sign accuracy (a draw is a vector of cluster multiplicities)
            "cu": np.bincount(cid[up], minlength=c).astype(np.float64),
            "cd": np.bincount(cid[dn], minlength=c).astype(np.float64),
            "ku": np.bincount(cid[up], weights=correct[up], minlength=c),
            "kd": np.bincount(cid[dn], weights=correct[dn], minlength=c),
            "vidx": vidx, "nv": len(uniq)}


def _auc_weighted(vidx: np.ndarray, y: np.ndarray, w: np.ndarray, nv: int) -> float:
    """AUROC with row weights (bootstrap multiplicities); ties at half credit = the midrank statistic."""
    pos, neg = y == 1, y == 0
    P = np.bincount(vidx[pos], weights=w[pos], minlength=nv)
    N = np.bincount(vidx[neg], weights=w[neg], minlength=nv)
    tp, tn = P.sum(), N.sum()
    if tp == 0 or tn == 0:
        return float("nan")
    below = np.cumsum(N) - N
    return float((P * (below + 0.5 * N)).sum() / (tp * tn))


def _metric_draws(a: dict[str, Any], mult: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Balanced sign accuracy and AUROC for each row of cluster multiplicities ``mult`` (draws, clusters)."""
    m = mult.astype(np.float64)
    with np.errstate(invalid="ignore", divide="ignore"):
        ba = 0.5 * ((m @ a["ku"]) / (m @ a["cu"]) + (m @ a["kd"]) / (m @ a["cd"]))
    auc = np.array([_auc_weighted(a["vidx"], a["y"], m[i, a["cid"]], a["nv"]) for i in range(m.shape[0])])
    return ba, auc


def _multiplicities(n_clusters: int, b: int, seed: int):
    rng = np.random.default_rng(seed)
    done = 0
    while done < b:
        m = min(CHUNK, b - done)
        idx = rng.integers(0, n_clusters, size=(m, n_clusters))
        yield np.stack([np.bincount(row, minlength=n_clusters) for row in idx])
        done += m


def _ci(v: np.ndarray) -> tuple[list[float | None], int]:
    ok = v[np.isfinite(v)]
    if ok.size == 0:
        return [None, None], int(v.size)
    lo, hi = np.quantile(ok, [0.025, 0.975])
    return [_r(float(lo)), _r(float(hi))], int(v.size - ok.size)


def readout(rows: Sequence[QRow], b: int = BOOT_B, seed: int = BOOT_SEED) -> dict[str, Any]:
    """One readout over already-selected population rows (see ``population``)."""
    if not rows:
        return {"n": 0}
    a = _arrays(rows)
    one = np.ones((1, a["n_clusters"]), dtype=np.int64)
    ba, auc = _metric_draws(a, one)
    up, dn = a["y"] == 1, a["y"] == 0
    tied = (~a["fail"]) & (a["s"] == 0.5)
    out: dict[str, Any] = {
        "n": int(len(rows)), "n_up": int(up.sum()), "n_down": int(dn.sum()), "n_clusters": a["n_clusters"],
        "n_clusters_up": len(set(a["cid"][up].tolist())), "n_clusters_down": len(set(a["cid"][dn].tolist())),
        "recall_up": _r(float(a["correct"][up].mean())) if up.any() else None,
        "recall_down": _r(float(a["correct"][dn].mean())) if dn.any() else None,
        "balanced_sign_accuracy": _r(float(ba[0])), "auroc": _r(float(auc[0])),
        "n_failed": int(a["fail"].sum()), "n_tied": int(tied.sum()), "tie_rate": _r(float(tied.mean())),
        "failed_status": dict(sorted(Counter(st for st, f in zip(a["status"], a["fail"]) if f).items())),
        "score_source": dict(sorted(Counter(a["how"]).items())),
    }
    if up.any() and dn.any() and b > 0:
        bas, aucs = [], []
        for mult in _multiplicities(a["n_clusters"], b, seed):
            x, y = _metric_draws(a, mult)
            bas.append(x)
            aucs.append(y)
        bas_, aucs_ = np.concatenate(bas), np.concatenate(aucs)
        out["balanced_sign_accuracy_ci95"], deg = _ci(bas_)
        out["auroc_ci95"], _ = _ci(aucs_)
        out["bootstrap"] = {"B": b, "seed": seed, "unit": "gold cluster_id", "degenerate_draws": deg}
    return out


def paired(rows_a: Sequence[QRow], rows_b: Sequence[QRow], b: int = BOOT_B, seed: int = BOOT_SEED) -> dict[str, Any]:
    """System A minus system B on the SAME population queries, the same cluster draws for both. A query present for
    one system only is an error (never a silent subset)."""
    ka = {(r.episode_id, r.query_id): r for r in rows_a}
    kb = {(r.episode_id, r.query_id): r for r in rows_b}
    if set(ka) != set(kb):
        raise ValueError(f"paired direction readout: query sets differ ({len(set(ka) ^ set(kb))} unmatched)")
    keys = sorted(ka)
    ra, rb = [ka[k] for k in keys], [kb[k] for k in keys]
    if any(x.cluster != y.cluster or x.gold != y.gold for x, y in zip(ra, rb)):
        raise ValueError("paired direction readout: gold or cluster differs between systems")
    aa, ab = _arrays(ra), _arrays(rb)
    one = np.ones((1, aa["n_clusters"]), dtype=np.int64)
    d_ba = float(_metric_draws(aa, one)[0][0] - _metric_draws(ab, one)[0][0])
    d_auc = float(_metric_draws(aa, one)[1][0] - _metric_draws(ab, one)[1][0])
    out: dict[str, Any] = {"n": len(keys), "n_clusters": aa["n_clusters"], "diff_balanced_sign_accuracy": _r(d_ba),
                           "diff_auroc": _r(d_auc)}
    if b > 0 and (aa["y"] == 1).any() and (aa["y"] == 0).any():
        dba, dau = [], []
        for mult in _multiplicities(aa["n_clusters"], b, seed):
            xa, ya = _metric_draws(aa, mult)
            xb, yb = _metric_draws(ab, mult)
            dba.append(xa - xb)
            dau.append(ya - yb)
        out["diff_balanced_sign_accuracy_ci95"], deg = _ci(np.concatenate(dba))
        out["diff_auroc_ci95"], _ = _ci(np.concatenate(dau))
        out["bootstrap"] = {"B": b, "seed": seed, "unit": "gold cluster_id", "paired": True, "degenerate_draws": deg}
    return out


def cell_key(family: str, sources: tuple) -> str:
    k = f"{family}/{'+'.join(sources) or '?'}"
    return CELL_ALIASES.get(k, k)


def by_cell(allrows: Sequence[QRow], eligibility: dict[str, Any] | None, eligibility_sha256: str | None,
            b: int = BOOT_B, seed: int = BOOT_SEED) -> dict[str, Any]:
    """Readout per (system, draw, family, view, variant) cell and source, with its headline status from the built
    eligibility artifact (``not_assessed`` if it has not been built or does not list the cell)."""
    pop, excluded = population(allrows)
    groups: dict[tuple, list[QRow]] = defaultdict(list)
    for r in pop:
        groups[(r.system, r.draw, r.family, r.view, variant_of(r), cell_key(r.family, r.sources))].append(r)
    from .primary import MIN_CLUSTERS

    cells = (eligibility or {}).get("cells") or {}
    out: dict[str, Any] = {}
    for key in sorted(groups, key=lambda k: tuple(map(str, k))):
        sysid, draw, fam, view, variant, ck = key
        e = cells.get(ck)
        res = readout(groups[key], b, seed)
        cohort = min(res.get("n_clusters_up", 0), res.get("n_clusters_down", 0))
        if e is None:
            status, why = "not_assessed", "no headline-eligibility record for the cell"
        elif not e.get("direction_readout_headline"):
            status, why = "descriptive", "cell: up or down K_eff < 30 in train/dev labels (DR-053 §3.1)"
        elif cohort < MIN_CLUSTERS:  # the scored cohort itself must reach the registered estimability minimum
            status, why = "descriptive", f"cohort: {cohort} < {MIN_CLUSTERS} up or down clusters"
        else:
            status, why = "headline", None
        out[aggregate_cell_key(sysid, draw, fam, view, variant) + f"|{ck}"] = {
            "cell": ck, "variant": variant or None, "status": status, "status_reason": why, **res}
    return {"decision": "DR-053", "primary": False, "holm_family": False,
            "eligibility_sha256": eligibility_sha256, "excluded_rows": excluded, "cells": out}


def markdown(section: dict[str, Any]) -> list[str]:
    if not section or not section.get("cells"):
        return []
    lines = ["", "Direction given change (DR-053 §3.3; secondary, not in the Holm family): gold up/down queries only; "
                 "s = P(up)/(P(up)+P(down)); ties and failures incorrect. Headline only where the cell's up and down "
                 "each have >= 30 effective train/dev clusters and the scored cohort >= 30 up and 30 down clusters.", "",
             "| system | draw | family | view | cell | status | n up/down | clusters | bal. sign acc [95% CI] | "
             "AUROC [95% CI] | tie rate | failed |", "|" + "---|" * 12]

    def _f(v, ci):
        if v is None:
            return "—"
        lo, hi = ci or [None, None]
        return f"{v:.3f}" + (f" [{lo:.3f}, {hi:.3f}]" if lo is not None else "")
    for key, c in section["cells"].items():
        head, ck = key.rsplit("|", 1)
        sysid, draw, fam, view, variant = split_cell_key(head)
        if not c.get("n"):
            continue
        lines.append(f"| {sysid} | {draw} | {fam} | {_view_label(view, variant)} | {ck} | {c['status']} | {c['n_up']}/{c['n_down']} | "
                     f"{c['n_clusters']} | {_f(c.get('balanced_sign_accuracy'), c.get('balanced_sign_accuracy_ci95'))} | "
                     f"{_f(c.get('auroc'), c.get('auroc_ci95'))} | {c['tie_rate']:.3f} | {c['n_failed']} |")
    return lines
