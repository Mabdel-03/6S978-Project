"""P09 dose-series gold (spec §7 P09; profiles G08i interpolation / G08e extrapolation).

A series is one compound in one context (cell line × time) measured at the frozen dose order DOSE_ORDER_NM. Each
dose arm keeps its own plate-matched control and its P03 Philox key, so a per-dose interval here equals the P03
interval on the same panel. The panel is common to the series (outcome-blind, parent = compound|context) so a
gene's dose trajectory is defined.

Dose shape per gene, from the four per-dose direction3 labels (down=-1, equivalent=0, up=+1) in dose order:
``flat`` (all equivalent), ``monotone_increasing`` (non-decreasing and not constant, or constant ``up``),
``monotone_decreasing`` (non-increasing and not constant, or constant ``down``), otherwise ``nonmonotone``. A constant
non-zero series is monotone in its own sign: "down at every dose" is a decreasing response, never an increasing one. Any unresolved/ineligible dose label, or a dose level that
was not measured/QC-passing, makes the shape ``unresolved`` (never imputed: an absent measurement is not a dose
range, spec §7 P09). The shape is a LABEL-SEQUENCE shape on the declared margin, reported as such.
"""

from __future__ import annotations

import hashlib
import json
import os
from collections import Counter
from typing import Any

import numpy as np

from .effects import LabelPolicy, panel_intervals

DOSE_ORDER_NM = (10.0, 100.0, 1000.0, 10000.0)
_SIGN = {"down": -1, "equivalent_mean": 0, "up": 1}


def dose_shape(labels: list[str | None], order: tuple[float, ...] = DOSE_ORDER_NM) -> str:
    """``order``: the series' frozen level order (default D06; D11 Tahoe and D09 KD-1 levels pass their own,
    DR-031 §6)."""
    if len(labels) != len(order) or any(lab not in _SIGN for lab in labels):
        return "unresolved"
    s = [_SIGN[lab] for lab in labels]  # type: ignore[index]
    if all(x == 0 for x in s):
        return "flat"
    if len(set(s)) == 1:  # constant up / constant down: the shape is the sign (a constant series is both
        return "monotone_increasing" if s[0] > 0 else "monotone_decreasing"  # non-decreasing and non-increasing)
    if all(b >= a for a, b in zip(s, s[1:])):
        return "monotone_increasing"
    if all(b <= a for a, b in zip(s, s[1:])):
        return "monotone_decreasing"
    return "nonmonotone"


def shape_distribution(shapes: list[dict[str, Any]]) -> dict[str, dict[str, int]]:
    """Per-profile counts of the ``shape`` values of the series rows (the label-file summary)."""
    out: dict[str, Counter] = {}
    for r in shapes:
        out.setdefault(r["profile"], Counter())[r["shape"]] += 1
    return {p: dict(c) for p, c in sorted(out.items())}


def dose_series(parents) -> dict[str, dict[float, Any]]:
    """compound_id -> {dose_nM: parent row} over chemical arms (one arm per dose)."""
    out: dict[str, dict[float, Any]] = {}
    for r in parents.itertuples(index=False):
        if not isinstance(r.compound_id, str):
            continue
        d = round(float(r.dose_value), 6)
        out.setdefault(r.compound_id, {})
        if d in out[r.compound_id]:
            raise ValueError(f"two primary arms for {r.compound_id} at {d} nM")
        out[r.compound_id][d] = r
    return out


def build_dose_labels(sid: str, stem: str, context_key: str, store, constructs, features, fmt, outcomes,
                      splits: dict[str, dict[str, str]], resp: dict[str, dict[str, Any]], policy: LabelPolicy,
                      split_version: str, out_labels, out_panels, profiles=("G08i", "G08e"),
                      dose_order: tuple[float, ...] = DOSE_ORDER_NM,
                      row_extra: dict[str, Any] | None = None) -> dict[str, Any]:
    """``dose_order`` (default D06) and ``row_extra`` (constant columns, e.g. D11 ``dose_plate_confounded``) are
    GX-b additions (DR-031 §6); the defaults reproduce the core D06 output exactly."""
    extra = dict(row_extra or {})
    import pandas as pd

    from ..tasks.panels import PanelContext, select_panel
    from .labels import eligible_mask, panel_salt, parents_of, ranked_responsive
    from .outcomes import ContextControls, context_inputs, z_rows

    cons = constructs[constructs.context_key == context_key].reset_index(drop=True)
    par = parents_of(cons, sid, stem)
    ids, proj, lib = context_inputs(store, features, fmt)
    if ids != outcomes.hgnc_ids:
        raise ValueError("feature universe differs from the outcomes file")
    pos = {h: i for i, h in enumerate(ids)}
    elig = eligible_mask(outcomes, policy)
    cc = ContextControls(store, cons, fmt, proj, lib)
    ctrl_cache: dict[str, Any] = {}
    series = dose_series(par)
    rows, prow, shapes = [], [], []
    stats: Counter = Counter()
    for prof in profiles:
        if prof not in splits:
            continue
        asg = splits[prof]
        r = resp[prof]
        pc = PanelContext(ids, elig, outcomes.m0, ranked_responsive(ids, r["frac"], elig), r["source"], r["n_train"])
        for comp, arms in sorted(series.items()):
            parts = {d: asg.get(a.node) for d, a in arms.items()}
            held = sorted(d for d, p in parts.items() if p in ("dev", "test"))
            if not held:
                continue
            hp = {parts[d] for d in held}
            if len(hp) != 1:
                stats["mixed_heldout_partitions"] += 1
                continue
            parent = f"{comp}|{context_key}"
            panel = select_panel(parent, [], pc, set(), panel_salt(split_version, prof) + "|P09")
            pidx = panel.indices(pos)
            pool_of = {g: n for n, gs in panel.pools.items() for g in gs}
            per_dose: dict[float, list[str]] = {}
            for d, a in sorted(arms.items()):
                grp = a.control_group if isinstance(a.control_group, str) else ""
                if grp not in ctrl_cache:
                    if len(ctrl_cache) > 8:
                        ctrl_cache.pop(next(iter(ctrl_cache)))
                    ctrl_cache[grp] = cc.draws(grp, policy, sid, context_key)
                res = panel_intervals(z_rows(store, int(a.start), int(a.stop), proj, lib), ctrl_cache[grp], pidx,
                                      policy, a.condition_id, eligible_base=elig)  # pooled rule (DR-014)
                per_dose[d] = res.labels
                for i, g in enumerate(panel.genes):
                    rows.append({**extra, "profile": prof, "partition": parts[d] or "unassigned", "compound_id": comp,
                                 "dose_nM": d, "condition_id": a.condition_id, "node": a.node, "gene": g,
                                 "pool": pool_of[g], "delta": float(res.delta[i]), "se": float(res.se[i]),
                                 "lower": float(res.lower[i]), "upper": float(res.upper[i]),
                                 "eligible": bool(res.eligible[i]), "label_e010": res.labels[i]})
            complete = all(d in arms for d in dose_order)
            for i, g in enumerate(panel.genes):
                labs = [per_dose[d][i] if d in per_dose else None for d in dose_order]
                shapes.append({**extra, "profile": prof, "compound_id": comp, "context_key": context_key, "gene": g,
                               "series_complete": complete,
                               "shape": dose_shape(labs, dose_order) if complete else "unresolved",
                               "labels": "|".join(lab or "missing" for lab in labs)})
            base = {**extra, "profile": prof, "partition": hp.pop(), "compound_id": comp, "context_key": context_key,
                    "source_id": sid, "store": stem, "series_complete": complete,
                    "doses": json.dumps({str(d): {"condition_id": a.condition_id, "node": a.node,
                                                  "partition": parts[d] or "unassigned"}
                                         for d, a in sorted(arms.items())}, sort_keys=True)}
            prow += [{**base, "gene": g, "pool": pool_of[g], "rank": i} for i, g in enumerate(panel.genes)]
            stats[f"{prof}:series"] += 1
    out = {}
    for path, data in ((out_labels, rows), (out_panels, prow), (out_labels.with_name(out_labels.stem + ".shapes.parquet"),
                                                                shapes)):
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp")
        pd.DataFrame(data).to_parquet(tmp, index=False)
        os.replace(tmp, path)
        out[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
    rep = {"source_id": sid, "store": stem, "context_key": context_key, "stats": dict(stats), "sha256": out,
           "shape_distribution": shape_distribution(shapes),
           "policy_sha256": policy.sha256(), "dose_order_nM": list(dose_order)}
    out_labels.with_suffix(".json").write_text(json.dumps(rep, indent=1, sort_keys=True, default=str))
    return rep
