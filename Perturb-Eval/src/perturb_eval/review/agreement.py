"""Inter-judge and test-retest agreement (DR-001): quadratic-weighted kappa, ordinal Krippendorff's alpha, Cohen's
kappa for support status, exact agreement; percentile bootstrap CIs with the ITEM as the resampling cluster (all
claims of an answer move together), or with a caller-given cluster such as the episode (every system's answer to one
episode moves together; used for the dev rounds). Only pairable units (both judges scored a numeric 0/1/2) enter the ordinal
statistics; unassessable/not_applicable rates are reported beside them.
"""

from __future__ import annotations

from typing import Any, Callable, Sequence

import numpy as np

from ..schemas.judge import INTERP_DIMS, MECH_DIMS

LEVELS = (0, 1, 2)
STATUSES = ("supported", "partly", "contradicted", "unassessable")


def weighted_kappa(a: Sequence[int], b: Sequence[int], k: int = 3) -> float | None:
    """Quadratic-weighted Cohen's kappa on ordinal categories 0..k-1."""
    if len(a) == 0:
        return None
    o = np.zeros((k, k))
    for x, y in zip(a, b):
        o[x, y] += 1
    o /= o.sum()
    e = np.outer(o.sum(1), o.sum(0))
    i, j = np.indices((k, k))
    w = (i - j) ** 2 / (k - 1) ** 2
    de = float((w * e).sum())
    return None if de == 0 else 1.0 - float((w * o).sum()) / de


def krippendorff_alpha_ordinal(a: Sequence[int], b: Sequence[int], k: int = 3) -> float | None:
    """Two coders, no missing values within a pair; ordinal distance metric (Krippendorff 2011)."""
    if len(a) < 2:
        return None
    o = np.zeros((k, k))
    for x, y in zip(a, b):  # m_u = 2: each pair contributes once in each direction
        o[x, y] += 1
        o[y, x] += 1
    nc = o.sum(1)
    n = nc.sum()
    d2 = np.zeros((k, k))
    for c in range(k):
        for kk in range(k):
            lo, hi = min(c, kk), max(c, kk)
            d2[c, kk] = (nc[lo:hi + 1].sum() - (nc[c] + nc[kk]) / 2.0) ** 2
    de = float((np.outer(nc, nc) * d2).sum())
    if de == 0:
        return None
    return 1.0 - float(n - 1) * float((o * d2).sum()) / de


def cohen_kappa(a: Sequence[str], b: Sequence[str]) -> float | None:
    if len(a) == 0:
        return None
    cats = sorted(set(a) | set(b))
    ix = {c: i for i, c in enumerate(cats)}
    o = np.zeros((len(cats), len(cats)))
    for x, y in zip(a, b):
        o[ix[x], ix[y]] += 1
    o /= o.sum()
    po = float(np.trace(o))
    pe = float((o.sum(1) * o.sum(0)).sum())
    return None if pe == 1.0 else (po - pe) / (1.0 - pe)


def _units(kind: str, v: dict) -> dict[str, dict]:
    if kind == "mechanism":
        return {str(c["claim_index"]): c for c in v["claims"]}
    return {"0": v}


def _pairs(kind: str, A: dict[str, dict], B: dict[str, dict], items: Sequence[str]):
    """Per item: list of (unit dict A, unit dict B) for units present in both verdicts."""
    out = []
    for iid in items:
        ua, ub = _units(kind, A[iid]), _units(kind, B[iid])
        out.append([(ua[u], ub[u]) for u in sorted(set(ua) & set(ub))])
    return out


def _stats(kind: str, per_item: list[list[tuple[dict, dict]]]) -> dict[str, Any]:
    dims = MECH_DIMS if kind == "mechanism" else INTERP_DIMS
    res: dict[str, Any] = {}
    flat = [p for xs in per_item for p in xs]
    for d in dims:
        num = [(x[d], y[d]) for x, y in flat if isinstance(x[d], int) and isinstance(y[d], int)]
        same = sum(1 for x, y in flat if x[d] == y[d])
        applicable = [(x, y) for x, y in flat if "not_applicable" not in (x[d], y[d])]
        res[d] = {
            "n_units": len(applicable), "n_pairable": len(num),
            "exact_agreement": (sum(1 for x, y in applicable if x[d] == y[d]) / len(applicable)) if applicable else None,
            "unassessable_rate_a": (sum(1 for x, _ in applicable if x[d] == "unassessable") / len(applicable))
            if applicable else None,
            "unassessable_rate_b": (sum(1 for _, y in applicable if y[d] == "unassessable") / len(applicable))
            if applicable else None,
            "quadratic_kappa": weighted_kappa([p for p, _ in num], [q for _, q in num]) if num else None,
            "krippendorff_alpha_ordinal": krippendorff_alpha_ordinal([p for p, _ in num], [q for _, q in num])
            if num else None,
        }
        res[d]["_same_including_status"] = same
    if kind == "mechanism":
        sa = [x["support_status"] for x, _ in flat]
        sb = [y["support_status"] for _, y in flat]
        res["support_status"] = {"n_units": len(flat), "cohen_kappa": cohen_kappa(sa, sb),
                                 "exact_agreement": (sum(1 for x, y in zip(sa, sb) if x == y) / len(flat))
                                 if flat else None}
    for d in list(res):
        res[d].pop("_same_including_status", None)
    return res


def _bootstrap(fn: Callable[[list], dict], per_item: list, draws: int, seed: int) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    n = len(per_item)
    samples: dict[str, dict[str, list[float]]] = {}
    for _ in range(draws):
        idx = rng.integers(0, n, n)
        s = fn([per_item[i] for i in idx])
        for d, m in s.items():
            for k, v in m.items():
                if isinstance(v, float):
                    samples.setdefault(d, {}).setdefault(k, []).append(v)
    ci = {}
    for d, m in samples.items():
        for k, xs in m.items():
            ci.setdefault(d, {})[k] = [float(np.percentile(xs, 2.5)), float(np.percentile(xs, 97.5)), len(xs)]
    return ci


def agreement_report(kind: str, A: dict[str, dict], B: dict[str, dict], *, draws: int = 2000,
                     seed: int = 20261207, low_alpha: float = 0.6,
                     clusters: dict[str, str] | None = None, min_clusters: int = 10) -> dict[str, Any]:
    """A, B: item_id -> host verdict dict for two judges (or one judge's two retest rounds).

    ``clusters``: item_id -> cluster key (e.g. the episode); the bootstrap then resamples clusters, not items.
    """
    items = sorted(set(A) & set(B))
    per_item = _pairs(kind, A, B, items)
    point = _stats(kind, per_item)
    units, cluster = per_item, "item"
    if clusters is not None:
        groups: dict[str, list] = {}
        for iid, xs in zip(items, per_item):
            groups.setdefault(clusters[iid], []).extend(xs)
        units, cluster = [groups[k] for k in sorted(groups)], "given"
    ci = _bootstrap(lambda xs: _stats(kind, xs), units, draws, seed) if len(units) >= 2 else {}
    for d, m in point.items():
        m["ci95"] = ci.get(d, {})
        a = m.get("krippendorff_alpha_ordinal")
        if a is not None:
            m["low_reliability"] = bool(a < low_alpha)
    return {"kind": kind, "n_items": len(items), "only_a": len(set(A) - set(B)), "only_b": len(set(B) - set(A)),
            "dimensions": point, "bootstrap": {"draws": draws, "seed": seed, "cluster": cluster,
                                               "n_clusters": len(units),
                                               # a resampling CI over a handful of clusters is not an interval
                                               "few_clusters": len(units) < min_clusters}}
