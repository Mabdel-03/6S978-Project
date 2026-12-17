"""Preregistered primary comparisons (DR-036; ``configs/runs/core_primary_comparisons.yaml``; spec §13.5-§13.6, T-A08).

The engine works on ``aggregate.QRow`` lists, so a comparison is the same whether its rows came from Harbor receipts
or host-scored baseline submissions (both go through ``aggregate.episode_rows``):

* ``system`` vs ``comparator`` (PC1-PC6): rows are aligned on (episode_id, query_id); the comparator must cover every
  eligible system query (a comparator gap is an error, never a silent subset);
* ``paired_views`` (PC7-PC8): the two views of one experimental unit are aligned on (pair_key, query_id, readout);
  ``pair_key`` is the view-independent unit (P01-P03/P05: family|split profile|units; I02: parent_episode_id).

Only eligible queries count. Model failures stay in the denominator as incorrect (label ``<failed>``; spec §13.6);
for MSE skill a missing numeric answer is scored as the no-change prediction (``missing_numeric: no_change``); for
the scale-free Pearson gain (PC5, DR-044) it counts 0.
Uncertainty: paired cluster bootstrap (clusters resampled with replacement; both arms recomputed on the same draw),
95% percentile interval, two-sided bootstrap p (floored at 1/B). The resampled unit is always the gold ``cluster_id``,
and each result states it beside the registered unit. The two differ for PC8: registered ``episode``, resampled the
target gene (``I02:<HGNC>``), which is coarser and so more conservative (audit C9). Holm over the whole registered
family; a non-estimable comparison enters with p = 1. Deterministic for fixed inputs and seed (T-A09).
"""

from __future__ import annotations

import hashlib
import math
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
import yaml

from ..paths import CONFIG_DIR
from ..scoring import metrics as M
from .aggregate import FAILED, QRow, shown_label, tie_summary, variant_of

REGISTRY = CONFIG_DIR / "runs" / "core_primary_comparisons.yaml"
MIN_CLUSTERS = 30
CLUSTER_UNIT = "gold cluster_id"  # what the bootstrap resamples, whatever unit name the registry gives


class RegistryChanged(RuntimeError):
    """The registry differs from the one recorded when test predictions began (protocol violation)."""


def load_registry(path: Path = REGISTRY, expected_sha256: str | None = None) -> tuple[dict[str, Any], str]:
    raw = Path(path).read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    if expected_sha256 is not None and sha != expected_sha256:
        raise RegistryChanged(f"primary-comparison registry sha {sha[:12]} != recorded {expected_sha256[:12]}")
    reg = yaml.safe_load(raw)
    if len(reg["comparisons"]) > 8:
        raise ValueError("at most 8 preregistered primary comparisons (DR-036)")
    return reg, sha


# ------------------------------------------------------------------------------------------------------- metrics
# A metric takes aligned pairs [(row_a, row_b)] and returns (value_a, value_b).
def _labels(rows: Sequence[QRow]) -> list[str]:
    return [FAILED if r.label is None else r.label for r in rows]


def _bal(rows: Sequence[QRow]) -> float:
    gold = [r.gold for r in rows]
    classes = sorted({g for g in gold if g is not None})
    return M.balanced_accuracy(_labels(rows), gold, classes)


def _acc(rows: Sequence[QRow]) -> float:
    return math.fsum(float(r.correct or 0.0) for r in rows) / len(rows)


def _mse(r: QRow, scope: str, other: QRow | None = None) -> float:
    v = r.detail.get(f"{scope}.mse")
    if v is None:  # failed / absent numeric answer -> no-change prediction (its MSE depends on gold only, so the
        # paired row of the same query supplies it when the failed row carries no detail)
        v = r.detail.get(f"{scope}.mse_no_change")
        if v is None and other is not None:
            v = other.detail.get(f"{scope}.mse_no_change")
    if v is None:
        raise ValueError(f"{r.episode_id}/{r.query_id}: no {scope}.mse or {scope}.mse_no_change to score")
    return float(v)


def _pearson(r: QRow, scope: str) -> float:
    """Scale-free P04 endpoint (DR-028, DR-044): Pearson over the gold-selected set; a failed, absent or constant
    prediction carries no correlation and counts 0 (the q01 reward's convention)."""
    v = r.detail.get(f"{scope}.pearson")
    return float(v) if v is not None and math.isfinite(float(v)) else 0.0


def metric_fn(name: str, scope: str = "all") -> Callable[[list[tuple[QRow, QRow]]], tuple[float, float]]:
    if name == "balanced_accuracy":
        return lambda P: (_bal([a for a, _ in P]), _bal([b for _, b in P]))
    if name == "accuracy":
        return lambda P: (_acc([a for a, _ in P]), _acc([b for _, b in P]))
    if name == "skill_mse_vs_mean_shift":
        def skill(P):
            sa = math.fsum(_mse(a, scope, b) for a, b in P)
            sb = math.fsum(_mse(b, scope, a) for a, b in P)
            # value_a is the system's skill over the comparator; value_b (the comparator against itself) is 0
            return ((1.0 - sa / sb) if sb > 0 else float("nan")), 0.0
        return skill
    if name == "pearson_gain_vs_mean_shift":  # DR-044: PC5 for a native-scale system (no MSE by construction)
        return lambda P: (math.fsum(_pearson(a, scope) for a, _ in P) / len(P),
                          math.fsum(_pearson(b, scope) for _, b in P) / len(P))
    raise ValueError(f"unknown primary metric {name}")


NUMERIC_METRICS = ("skill_mse_vs_mean_shift", "pearson_gain_vs_mean_shift")


# ------------------------------------------------------------------------------------------------------ alignment
def align(sys_rows: Sequence[QRow], cmp_rows: Sequence[QRow], by_parent: bool) -> list[tuple[QRow, QRow]]:
    """Eligible system queries paired with the comparator's same query. ``by_parent``: views of one unit, matched on
    the view-independent ``pair_key`` (falling back to ``parent``), the query id and its readout."""
    key = ((lambda r: (r.pair_key or r.parent, r.query_id, r.readout)) if by_parent
           else (lambda r: (r.episode_id, r.query_id)))
    cmp = {}
    for r in cmp_rows:
        if r.eligible:
            k = key(r)
            if k in cmp:
                raise ValueError(f"duplicate comparator row {k}")
            cmp[k] = r
    out, missing = [], []
    for r in sys_rows:
        if not r.eligible:
            continue
        k = key(r)
        if k not in cmp:
            missing.append(k)
            continue
        out.append((r, cmp[k]))
    if missing:
        raise ValueError(f"comparator does not cover {len(missing)} eligible system queries, e.g. {missing[:3]}")
    return sorted(out, key=lambda p: (p[0].cluster, p[0].episode_id, p[0].query_id))


# ------------------------------------------------------------------------------------------------------ inference
def paired_cluster_bootstrap(pairs: list[tuple[QRow, QRow]], metric: Callable, B: int, seed: int
                             ) -> dict[str, Any]:
    by: dict[str, list[tuple[QRow, QRow]]] = defaultdict(list)
    for p in pairs:
        by[p[0].cluster].append(p)
    clusters = sorted(by)
    va, vb = metric(pairs)
    est = va - vb
    rng = np.random.default_rng(seed)
    diffs = np.empty(B)
    for i in range(B):
        pick = rng.integers(0, len(clusters), len(clusters))
        sample = [p for j in pick for p in by[clusters[j]]]
        a, b = metric(sample)
        diffs[i] = a - b
    diffs = diffs[np.isfinite(diffs)]
    if diffs.size == 0 or not math.isfinite(est):
        return {"estimate": None, "ci95": [None, None], "p_value": 1.0, "n_boot_finite": int(diffs.size)}
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    p = 2.0 * min(float(np.mean(diffs <= 0)), float(np.mean(diffs >= 0)))
    p = min(1.0, max(p, 1.0 / B))
    return {"estimate": float(est), "value_system": float(va), "value_comparator": float(vb),
            "ci95": [float(lo), float(hi)], "p_value": p, "n_boot_finite": int(diffs.size)}


def holm(pvals: dict[str, float], alpha: float) -> dict[str, dict[str, Any]]:
    order = sorted(pvals, key=lambda k: (pvals[k], k))
    m = len(order)
    out, running = {}, 0.0
    for i, k in enumerate(order):
        running = max(running, min(1.0, (m - i) * pvals[k]))
        out[k] = {"p_holm": running, "reject": running < alpha}
    return out


def estimability(pairs: list[tuple[QRow, QRow]], metric: str) -> str | None:
    if not pairs:
        return "no eligible aligned queries (unsupported or empty cohort)"
    if len({a.cluster for a, _ in pairs}) < MIN_CLUSTERS:
        return f"fewer than {MIN_CLUSTERS} clusters"
    if metric in ("balanced_accuracy",) and len({a.gold for a, _ in pairs if a.gold is not None}) < 2:
        return "fewer than 2 gold classes (not class-sufficient)"
    return None


def check_registered_scope(comp: dict[str, Any], sys_rows: Sequence[QRow], cmp_rows: Sequence[QRow]) -> None:
    """The rows supplied for a comparison must be the registered view and variant. A wrong or absent view is a fault in
    the analysis, so it is an error here and never a quiet "not estimable" (DR-056, audit C1 and C2). Both sides
    empty stays a legitimate outcome: the system does not support the cohort."""
    pv = comp.get("paired_views")
    want = (pv["full"], pv["ablated"]) if pv else (comp.get("view"), comp.get("view"))
    for side, rows, view in (("system", sys_rows, want[0]), ("comparator", cmp_rows, want[1])):
        got = {r.view for r in rows}
        if view is not None and got - {view}:
            raise ValueError(f"{comp['id']}: {side} rows have views {sorted(got)}, registered {view!r}")
        if comp.get("variant"):
            gv = {variant_of(r) for r in rows}
            if gv - {comp["variant"]}:
                raise ValueError(f"{comp['id']}: {side} rows have variants {sorted(gv)}, registered "
                                 f"{comp['variant']!r}")
    if pv and bool(sys_rows) != bool(cmp_rows):
        absent = want[1] if sys_rows else want[0]
        raise ValueError(f"{comp['id']}: no rows for the registered view {absent!r}")


def run_comparison(comp: dict[str, Any], sys_rows: Sequence[QRow], cmp_rows: Sequence[QRow],
                   test: dict[str, Any]) -> dict[str, Any]:
    by_parent = "paired_views" in comp
    check_registered_scope(comp, sys_rows, cmp_rows)
    if comp.get("query_kind"):  # e.g. P04 q01 numeric_delta: the q02 signed_rank rows have no numeric endpoint
        sys_rows = [r for r in sys_rows if r.kind == comp["query_kind"]]
        cmp_rows = [r for r in cmp_rows if r.kind == comp["query_kind"]]
    pairs = align(sys_rows, cmp_rows, by_parent)
    why = estimability(pairs, comp["metric"])
    base = {"id": comp["id"], "claim": comp["claim"], "family": comp["family"], "profile": comp["profile"],
            "system": comp["system"], "comparator": comp.get("comparator") or comp["paired_views"],
            "metric": comp["metric"], "n_queries": len(pairs), "n_clusters": len({a.cluster for a, _ in pairs}),
            "cluster_registered": comp.get("cluster"), "cluster_resampled": CLUSTER_UNIT}
    if why:
        return {**base, "estimable": False, "reason": why, "p_value": 1.0}
    iv = test["interval"]
    res = paired_cluster_bootstrap(pairs, metric_fn(comp["metric"], comp.get("scope", "all")),
                                   int(iv["B"]), int(iv["seed"]))
    if comp["metric"] not in NUMERIC_METRICS:
        a_rows, b_rows = [a for a, _ in pairs], [b for _, b in pairs]
        # ties shown as ties, for both arms (DR-049): the metric scores them by the frozen rule, unchanged
        base["predicted_class_distribution"] = M.class_distribution([shown_label(r) for r in a_rows])
        base["comparator_predicted_class_distribution"] = M.class_distribution([shown_label(r) for r in b_rows])
        base["gold_class_distribution"] = M.class_distribution([r.gold for r in a_rows])
        base["ties"] = {"system": tie_summary(a_rows), "comparator": tie_summary(b_rows)}
    return {**base, "estimable": res["estimate"] is not None, **res}


def run_family(reg: dict[str, Any], rows: dict[str, tuple[Sequence[QRow], Sequence[QRow]]]) -> dict[str, Any]:
    """``rows``: comparison id -> (system rows, comparator rows). A missing id is non-estimable (p = 1)."""
    results = {}
    for comp in reg["comparisons"]:
        if comp["id"] not in rows:
            results[comp["id"]] = {"id": comp["id"], "claim": comp["claim"], "estimable": False,
                                   "reason": "no rows supplied", "p_value": 1.0}
            continue
        s, c = rows[comp["id"]]
        results[comp["id"]] = run_comparison(comp, s, c, reg["test"])
    adj = holm({k: float(v["p_value"]) for k, v in results.items()}, float(reg["correction"]["alpha"]))
    for k, v in results.items():
        v.update(adj[k])
    return {"registry_id": reg["registry_id"], "correction": reg["correction"], "comparisons": results}
