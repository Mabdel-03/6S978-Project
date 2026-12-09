"""D09 (Jost 2020) knockdown-strength rule KD-1 and P09t strength-series labels (DR-031 §4–§6).

KD-1 reads ONLY the target gene's counts in each guide arm and in the context's non-targeting control pool:
tp10k = 1e4 · count(target) / library; kd = 1 − mean_arm(tp10k) / mean_ctrl(tp10k); the control must detect the
target in ≥ 10% of cells (and have a non-zero mean); levels = QC-passing guide arms of one target ranked by kd
ascending (ties by guide id); a series needs ≥ 4 levels. No other gene is read, and the target (and its readthrough
constituents) is excluded from every P09t panel.

P09t labels reuse the P09 machinery (panel selection with the profile's training responsiveness, each arm's own
matched-control Philox draws, ``panel_intervals`` max-t intervals, ``dose_shape`` over the series' level order).
"""

from __future__ import annotations

import hashlib
import json
import os
from collections import Counter
from typing import Any

import numpy as np

from .dose import dose_shape, shape_distribution
from .effects import LabelPolicy, panel_intervals

KD_RULE = "KD-1"
MIN_LEVELS = 4
MIN_CTRL_DETECTION = 0.10
TP10K = 1e4


def _target_counts(store, rows: np.ndarray, cols: list[int]) -> np.ndarray:
    """Summed raw counts of the target's feature columns for the given store rows (exact integers)."""
    out = np.zeros(len(rows), dtype=np.int64)
    cset = np.asarray(sorted(cols), dtype=np.int64)
    for i, r in enumerate(rows):
        a, b = store.indptr[r], store.indptr[r + 1]
        idx = np.asarray(store.indices[a:b], dtype=np.int64)
        hit = np.isin(idx, cset)
        if hit.any():
            out[i] = int(np.asarray(store.data[a:b])[hit].astype(np.int64).sum())
    return out


def _rows(a: int, b: int) -> np.ndarray:
    return np.arange(int(a), int(b), dtype=np.int64)


def knockdown_strength(store, constructs, features, fmt: dict[str, Any], sid: str, stem: str,
                       context_key: str) -> Any:
    """One row per treated guide arm of the context (QC-passing or not): KD-1 strength, level rank, series status."""
    import pandas as pd

    from .lineage_build import cond_node

    cons = constructs[constructs.context_key == context_key].reset_index(drop=True)
    lib = store.obs[fmt["library_size"]["column"]].to_numpy(dtype=np.float64)
    f = features[features.in_mapped_universe]
    cols_of: dict[str, list[int]] = {}
    for hid, j in zip(f.hgnc_id, f.feature_idx):
        cols_of.setdefault(hid, []).append(int(j))
    ctrl = cons[cons.is_control]
    crow = np.concatenate([_rows(a, b) for a, b in zip(ctrl.start, ctrl.stop)])
    out = []
    ctrl_cache: dict[str, tuple[float, float, int]] = {}
    tr = cons[(~cons.is_control) & cons.intervention_key.notna()]
    for r in tr.itertuples(index=False):
        hid = str(r.hgnc_id)
        rec = {"source_id": sid, "store": stem, "context_key": context_key, "target_hgnc": hid,
               "target_symbol": r.hgnc_symbol, "construct": r.construct, "intervention_key": r.intervention_key,
               "condition_id": r.condition_id, "node": cond_node(sid, stem, r.intervention_key, r.context_key),
               "n_cells": int(r.n_cells), "qc_pass": bool(r.qc_pass), "primary_construct": bool(r.primary_construct),
               "guide": str(r.intervention_key).split("#", 1)[1] if "#" in str(r.intervention_key) else "",
               "m_arm_tp10k": np.nan, "m_ctrl_tp10k": np.nan, "det_ctrl": np.nan, "kd": np.nan, "status": ""}
        cols = cols_of.get(hid)
        if not cols:
            rec["status"] = "unresolved_target_feature"
            out.append(rec)
            continue
        if hid not in ctrl_cache:
            c0 = _target_counts(store, crow, cols)
            x0 = TP10K * c0 / lib[crow]
            ctrl_cache[hid] = (float(x0.mean()), float((c0 > 0).mean()), int(len(crow)))
        m0, det0, n0 = ctrl_cache[hid]
        rows = _rows(r.start, r.stop)
        x = TP10K * _target_counts(store, rows, cols) / lib[rows]
        m = float(x.mean())
        rec.update(m_arm_tp10k=m, m_ctrl_tp10k=m0, det_ctrl=det0, n_ctrl=n0)
        if det0 < MIN_CTRL_DETECTION or m0 <= 0:
            rec["status"] = "target_below_detection"
        else:
            rec["kd"] = 1.0 - m / m0
            rec["status"] = "measured"
        out.append(rec)
    df = pd.DataFrame(out)
    df["level_rank"] = 0
    df["n_levels"] = 0
    df["series_status"] = ""
    for hid, g in df.groupby("target_hgnc"):
        lev = g[(g.status == "measured") & g.qc_pass & g.primary_construct]
        if (g.status == "target_below_detection").any():
            df.loc[g.index, "series_status"] = "target_below_detection"
            continue
        if (g.status == "unresolved_target_feature").any():
            df.loc[g.index, "series_status"] = "unresolved_target_feature"
            continue
        if len(lev) < MIN_LEVELS:
            df.loc[g.index, "series_status"] = f"lt_{MIN_LEVELS}_levels"
            continue
        order = lev.sort_values(["kd", "guide"], kind="mergesort")
        df.loc[order.index, "level_rank"] = np.arange(1, len(order) + 1)
        df.loc[g.index, "n_levels"] = len(order)
        df.loc[g.index, "series_status"] = "series"
    df["rule"] = KD_RULE
    return df.sort_values(["target_hgnc", "level_rank", "guide"]).reset_index(drop=True)


def titration_levels(strength) -> dict[str, list[tuple[str, int]]]:
    """target -> [(node, rank)] for complete series (input of the G08ti/G08te titration folds)."""
    s = strength[(strength.series_status == "series") & (strength.level_rank > 0)]
    return {t: [(n, int(k)) for n, k in zip(g.node, g.level_rank)] for t, g in s.groupby("target_hgnc")}


def build_titration_labels(sid: str, stem: str, context_key: str, store, constructs, features, fmt, outcomes,
                           strength, splits: dict[str, dict[str, str]], resp: dict[str, dict[str, Any]],
                           policy: LabelPolicy, split_version: str, out_labels, out_panels, hgnc,
                           profiles=("G08ti", "G08te")) -> dict[str, Any]:
    """P09t: per level direction3 labels (max-t over the series panel) and the shape over KD-1 level order."""
    import pandas as pd

    from ..tasks.panels import PanelContext, select_panel
    from .labels import eligible_mask, panel_salt, parents_of, ranked_responsive
    from .outcomes import ContextControls, context_inputs, z_rows

    cons = constructs[constructs.context_key == context_key].reset_index(drop=True)
    par = parents_of(cons, sid, stem).set_index("condition_id", drop=False)
    ids, proj, lib = context_inputs(store, features, fmt)
    if ids != outcomes.hgnc_ids:
        raise ValueError("feature universe differs from the outcomes file")
    pos = {h: i for i, h in enumerate(ids)}
    elig = eligible_mask(outcomes, policy)
    cc = ContextControls(store, cons, fmt, proj, lib)
    ctrl = cc.draws("", policy, sid, context_key)
    st = strength[(strength.series_status == "series") & (strength.level_rank > 0)]
    rows, prow, shapes = [], [], []
    stats: Counter = Counter()
    for prof in profiles:
        if prof not in splits:
            continue
        asg = splits[prof]
        r = resp[prof]
        pc = PanelContext(ids, elig, outcomes.m0, ranked_responsive(ids, r["frac"], elig), r["source"], r["n_train"])
        for tgt, g in sorted(st.groupby("target_hgnc")):
            g = g.sort_values("level_rank")
            parts = {int(k): asg.get(n) for k, n in zip(g.level_rank, g.node)}
            held = sorted(k for k, p in parts.items() if p in ("dev", "test"))
            if not held:
                continue
            hp = {parts[k] for k in held}
            if len(hp) != 1:
                stats["mixed_heldout_partitions"] += 1
                continue
            (held_partition,) = hp  # read once per series: every panel row of the series carries it
            excl = {tgt} | {hgnc.approved[s] for s in hgnc.readthrough_constituents(tgt) if s in hgnc.approved}
            parent = f"titration:{tgt}|{context_key}"
            panel = select_panel(parent, sorted(excl), pc, set(), panel_salt(split_version, prof) + "|P09t")
            pidx = panel.indices(pos)
            pool_of = {gg: n for n, gs in panel.pools.items() for gg in gs}
            per_level: dict[int, list[str]] = {}
            for lv in g.itertuples(index=False):
                a = par.loc[lv.condition_id]
                res = panel_intervals(z_rows(store, int(a.start), int(a.stop), proj, lib), ctrl, pidx, policy,
                                      a.condition_id)
                k = int(lv.level_rank)
                per_level[k] = res.labels
                for i, gene in enumerate(panel.genes):
                    rows.append({"profile": prof, "partition": parts[k] or "unassigned", "target_hgnc": tgt,
                                 "level_rank": k, "kd": float(lv.kd), "guide": lv.guide,
                                 "condition_id": a.condition_id, "node": lv.node, "gene": gene,
                                 "pool": pool_of[gene], "delta": float(res.delta[i]), "se": float(res.se[i]),
                                 "lower": float(res.lower[i]), "upper": float(res.upper[i]),
                                 "eligible": bool(res.eligible[i]), "label_e010": res.labels[i]})
            order = tuple(float(k) for k in sorted(per_level))
            for i, gene in enumerate(panel.genes):
                labs = [per_level[int(k)][i] for k in order]
                shapes.append({"profile": prof, "target_hgnc": tgt, "context_key": context_key, "gene": gene,
                               "n_levels": len(order), "series_complete": True,
                               "shape": dose_shape(labs, order), "labels": "|".join(labs)})
            prow += [{"profile": prof, "partition": held_partition, "target_hgnc": tgt, "context_key": context_key,
                      "source_id": sid, "store": stem, "gene": gene, "pool": pool_of[gene], "rank": i,
                      "levels": json.dumps({str(int(k)): n for k, n in zip(g.level_rank, g.node)}, sort_keys=True)}
                     for i, gene in enumerate(panel.genes)]
            stats[f"{prof}:series"] += 1
    out = {}
    for path, data in ((out_labels, rows), (out_panels, prow),
                       (out_labels.with_name(out_labels.stem + ".shapes.parquet"), shapes)):
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp")
        pd.DataFrame(data).to_parquet(tmp, index=False)
        os.replace(tmp, path)
        out[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
    rep = {"source_id": sid, "store": stem, "context_key": context_key, "stats": dict(stats), "sha256": out,
           "shape_distribution": shape_distribution(shapes),
           "policy_sha256": policy.sha256(), "strength_rule": KD_RULE}
    out_labels.with_suffix(".json").write_text(json.dumps(rep, indent=1, sort_keys=True, default=str))
    return rep
