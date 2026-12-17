"""Measured combination arithmetic (spec §7 P07/P08; T-D07).

On the declared scale (``mean_log1p_tp10k_delta``) the interaction of a double perturbation AB with singles A and B,
all measured against the same matched control, is

    I_AB = Δ_AB − Δ_A − Δ_B = M_AB − M_A − M_B + M_0.

Intervals use JOINT bootstrap draws: each arm's draws use the same Philox key as its own panel intervals
(``effects.panel_intervals``: (seed, source, control context, condition_id)), and the control draw is the shared
context draw, so the shared-control dependence enters I* exactly once (with sign +1). A missing single arm blocks the
contrast: nothing is imputed (T-D07, T-D10).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .effects import ControlDraws, LabelPolicy, base_eligibility, bootstrap_means, label_from_interval, philox

BLOCKED_MISSING_SINGLE = "blocked_missing_single_arm"


def interaction(delta_ab: np.ndarray | None, delta_a: np.ndarray | None,
                delta_b: np.ndarray | None) -> np.ndarray | str:
    """Exact point interaction; a missing component returns the blocking reason instead of a number."""
    if delta_ab is None or delta_a is None or delta_b is None:
        return BLOCKED_MISSING_SINGLE
    return np.asarray(delta_ab, np.float64) - np.asarray(delta_a, np.float64) - np.asarray(delta_b, np.float64)


@dataclass
class InteractionResult:
    genes: list[int]
    interaction: np.ndarray
    se: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    critical_value: float
    eligible: np.ndarray
    labels: list[str] = field(default_factory=list)


def interaction_intervals(z_ab: np.ndarray, z_a: np.ndarray | None, z_b: np.ndarray | None, ctrl: ControlDraws,
                          panel: list[int], policy: LabelPolicy, keys: tuple[str, str, str],
                          eps: float | None = None, eligible_base: np.ndarray | None = None) -> InteractionResult | str:
    """Simultaneous max-t intervals for I_AB over a panel. ``keys`` are the condition_ids of (AB, A, B).
    ``eligible_base``: the context-pooled eligibility (``effects.base_eligibility``; required for a plate group)."""
    if z_a is None or z_b is None:
        return BLOCKED_MISSING_SINGLE
    eps = policy.equivalence_margin if eps is None else eps
    panel = list(panel)
    draws = []
    means = []
    for z, key in zip((z_ab, z_a, z_b), keys):
        zp = z[:, panel]
        means.append(zp.mean(0).astype(np.float64))
        draws.append(bootstrap_means(zp, philox(policy.seed, ctrl.source, ctrl.context, key), policy.bootstrap_draws))
    m0, d0 = ctrl.mean[panel], ctrl.draws[:, panel]
    i_hat = means[0] - means[1] - means[2] + m0
    boot = draws[0] - draws[1] - draws[2] + d0
    se_raw = boot.std(axis=0, ddof=1)
    eligible = base_eligibility(ctrl, panel, policy, eligible_base) & (se_raw > 0)
    se = np.maximum(se_raw, policy.variance_floor)
    if eligible.any():
        t = np.abs(boot[:, eligible] - i_hat[eligible]) / se[eligible]
        c = float(np.quantile(t.max(axis=1), policy.confidence_level))
    else:
        c = float("nan")
    lo, hi = i_hat - c * se, i_hat + c * se
    labels = [("synergy_up" if (lab := label_from_interval(lo[i], hi[i], eps)) == "up" else
               "synergy_down" if lab == "down" else "additive" if lab == "equivalent_mean" else lab)
              if eligible[i] else "ineligible" for i in range(len(panel))]
    return InteractionResult(panel, i_hat, se, lo, hi, c, eligible, labels)


# --------------------------------------------------------------------------------------------------------------
# P07/P08 item construction (private phase). Reuses the outcome-blind P03 panel of each double arm.

INTERACTION_MARGINS = (0.05, 0.10, 0.20)


def seen_stratum(part_a: str | None, part_b: str | None) -> str:
    n = (part_a == "train") + (part_b == "train")
    return {2: "both_seen", 1: "one_seen", 0: "neither_seen"}[n]


def build_interaction_labels(sid: str, stem: str, context_key: str, store, constructs, features, fmt,
                             p03_panels, splits: dict[str, dict[str, str]], policy: LabelPolicy, out_labels,
                             out_panels, partitions=("dev", "test")) -> dict:
    """For every (profile, held-out double AB) of the P03 panels whose single arms A and B were measured and passed QC
    in the same context: joint-draw interaction intervals on the AB panel, the seen stratum and whether
    ``single_support`` is permitted (both singles TRAIN in the profile). Doubles with a missing single are recorded
    as ``blocked_missing_single_arm`` and never imputed."""
    import hashlib
    import json
    import os
    from collections import Counter

    import pandas as pd

    from .labels import parents_of
    from .outcomes import ContextControls, context_inputs, z_rows

    cons = constructs[constructs.context_key == context_key].reset_index(drop=True)
    par = parents_of(cons, sid, stem)
    by_key = {r.intervention_key: r for r in par.itertuples(index=False)}
    by_cid = {r.condition_id: r for r in par.itertuples(index=False)}
    ids, proj, lib = context_inputs(store, features, fmt)
    pos = {h: i for i, h in enumerate(ids)}
    cc = ContextControls(store, cons, fmt, proj, lib)
    ctrl_cache: dict[str, ControlDraws] = {}
    pan = p03_panels[p03_panels.partition.isin(partitions)]
    rows, prow = [], []
    stats: Counter = Counter()
    zcache: dict[str, np.ndarray] = {}

    def z_of(r):
        if r.condition_id not in zcache:
            zcache[r.condition_id] = z_rows(store, int(r.start), int(r.stop), proj, lib)
        return zcache[r.condition_id]

    for (prof, cid), g in pan.groupby(["profile", "condition_id"], sort=True):
        r_ab = by_cid[cid]
        parts_k = str(r_ab.intervention_key).split("+")
        if len(parts_k) != 2:
            continue
        r_a, r_b = by_key.get(parts_k[0]), by_key.get(parts_k[1])
        if r_a is None or r_b is None:
            stats[f"{prof}:{BLOCKED_MISSING_SINGLE}"] += 1
            continue
        grp = r_ab.control_group if isinstance(r_ab.control_group, str) else ""
        if grp not in ctrl_cache:
            ctrl_cache[grp] = cc.draws(grp, policy, sid, context_key)
        genes = list(g.sort_values("rank").gene)
        res = interaction_intervals(z_of(r_ab), z_of(r_a), z_of(r_b), ctrl_cache[grp], [pos[x] for x in genes],
                                    policy, (r_ab.condition_id, r_a.condition_id, r_b.condition_id))
        asg = splits[prof]
        pa, pb = asg.get(r_a.node), asg.get(r_b.node)
        base = {"profile": prof, "partition": str(g.partition.iloc[0]), "condition_ab": cid, "node_ab": r_ab.node,
                "condition_a": r_a.condition_id, "node_a": r_a.node, "condition_b": r_b.condition_id,
                "node_b": r_b.node, "seen": seen_stratum(pa, pb),
                "single_support_ok": bool(pa == "train" and pb == "train"), "source_id": sid, "store": stem,
                "context_key": context_key}
        pool = dict(zip(g.gene, g.pool))
        for i, x in enumerate(genes):
            prow.append({**base, "gene": x, "pool": pool[x], "rank": i})
            rec = {**base, "gene": x, "pool": pool[x], "interaction": float(res.interaction[i]),
                   "se": float(res.se[i]), "lower": float(res.lower[i]), "upper": float(res.upper[i]),
                   "c": res.critical_value, "eligible": bool(res.eligible[i])}
            for m in INTERACTION_MARGINS:
                rec[f"label_i{int(round(m * 100)):03d}"] = (label_from_interval(res.lower[i], res.upper[i], m)
                                                            if res.eligible[i] else "ineligible")
            rows.append(rec)
        stats[f"{prof}:{base['seen']}"] += 1
    out = {}
    for path, data in ((out_labels, rows), (out_panels, prow)):
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp")
        pd.DataFrame(data).to_parquet(tmp, index=False)
        os.replace(tmp, path)
        out[path] = hashlib.sha256(path.read_bytes()).hexdigest()
    df = pd.DataFrame(rows)
    dist = {f"{p}/{s}": dict(Counter(d.label_i010)) for (p, s), d in df.groupby(["profile", "seen"])} if len(df) else {}
    rep = {"source_id": sid, "store": stem, "context_key": context_key, "stats": dict(stats),
           "labels_sha256": out[out_labels], "panels_sha256": out[out_panels], "class_distribution_i010": dist,
           "policy_sha256": policy.sha256()}
    out_labels.with_suffix(".json").write_text(json.dumps(rep, indent=1, sort_keys=True, default=str))
    return rep
