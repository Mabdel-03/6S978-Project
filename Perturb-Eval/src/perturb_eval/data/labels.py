"""Private P03 gold: per (split profile, parent condition) K=48 panel labels (spec §6.3-6.4, §8.4; plan A4/A5; G3).

For one store context:

1. Parents are the primary QC-passing arms that have a partition in a profile (train/dev/test; excluded units
   get no labels).
2. The panel is outcome-blind (``tasks.panels.select_panel``). Pool 1 is ranked by TRAINING responsiveness of
   that profile, meaning the fraction of the profile's train arms with |Δ̂|/s.e. > 3. Train arms come from the
   same context, or, when the context has none (e.g. G04 held-out K562), from all other contexts by HGNC ID.
   Pool 2 is pinned Reactome/HGNC-group neighbours of the target. Pool 3 is expression strata of the
   context-pooled control. The target and its readthrough constituents (resolved to HGNC IDs) are excluded.
3. Intervals come from ``effects.panel_intervals``: one shared control bootstrap per (context[, plate group]),
   built by ``outcomes.ContextControls`` exactly as the outcomes were, and the arm bootstrap is keyed by
   condition_id. That makes the pointwise s.e. identical to the stored outcomes, which ``check_parity`` asserts.
4. Labels are given at ε ∈ {0.05, 0.10 (primary), 0.20}; c and the intervals do not depend on ε.
5. Gene eligibility is the context-pooled control rule (``eligible_mask``), also when the arm's Δ̂ and bootstrap use
   a plate-matched control group (DR-014; audit B3, DR-055).

The NT pseudo-perturbation null runs on the context's control cells with this context's panels and arm sizes.
Nothing here writes a public artifact.
"""

from __future__ import annotations

import hashlib
import json
import os
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from ..tasks.panels import PanelContext, responsiveness, select_panel
from .effects import LabelPolicy, label_from_interval, nt_null_rate, panel_intervals
from .hgnc import readthrough_ids
from .lineage_build import cond_node
from .outcomes import ContextControls, Outcomes, context_inputs, z_rows

EPSILONS = (0.05, 0.10, 0.20)
RESPONSIVE_T = 3.0


def panel_salt(split_version: str, profile: str) -> str:
    return f"perturb-eval/{split_version}/panel/{profile}"


def eligible_mask(o: Outcomes, policy: LabelPolicy) -> np.ndarray:
    return (o.m0 >= policy.min_control_mean) & (o.det0 >= policy.min_control_detection)


def train_fraction(o: Outcomes, rows: np.ndarray, policy: LabelPolicy) -> np.ndarray:
    """Per-gene fraction of the given (training) arms with |Δ̂|/s.e. > 3."""
    if len(rows) == 0:
        return np.zeros(len(o.hgnc_ids))
    t = np.abs(o.delta[rows]) / np.maximum(o.se_raw[rows], policy.variance_floor)
    return responsiveness(t, RESPONSIVE_T)


def ranked_responsive(genes: list[str], frac: np.ndarray, eligible: np.ndarray) -> list[str]:
    """Eligible genes with non-zero training responsiveness, most responsive first (ties by HGNC ID)."""
    idx = [i for i in range(len(genes)) if eligible[i] and frac[i] > 0]
    return [genes[i] for i in sorted(idx, key=lambda i: (-frac[i], genes[i]))]


def parents_of(constructs, sid: str, stem: str) -> Any:
    p = constructs[(~constructs.is_control) & constructs.qc_pass & constructs.primary_construct].copy()
    p["node"] = [cond_node(sid, stem, k, c) for k, c in zip(p.intervention_key, p.context_key)]
    return p.sort_values(["control_group", "condition_id"]).reset_index(drop=True)


def responsiveness_by_profile(contexts: list[dict[str, Any]], splits: dict[str, dict[str, str]],
                              policy: LabelPolicy) -> dict[tuple[str, str], dict[str, Any]]:
    """(profile, context id) -> {frac per universe gene, n_train, source}. ``contexts`` items: {cid, outcomes,
    parents}. A context with no training arms in a profile uses the other contexts' training arms, pooled per HGNC
    gene: frac = Σ_contexts #(train arms with |t| > 3) / Σ_contexts #(train arms measuring the gene)."""
    hits: dict[tuple[str, str], dict[str, float]] = {}
    arms: dict[tuple[str, str], int] = {}
    for c in contexts:
        o, par = c["outcomes"], c["parents"]
        for prof, assign in splits.items():
            rows = np.array(sorted(o.row[cid] for cid, node in zip(par.condition_id, par.node)
                                   if assign.get(node) == "train"), dtype=np.int64)
            frac = train_fraction(o, rows, policy)
            hits[(prof, c["cid"])] = {h: float(f) * len(rows) for h, f in zip(o.hgnc_ids, frac)}
            arms[(prof, c["cid"])] = len(rows)
    out = {}
    for c in contexts:
        o = c["outcomes"]
        for prof in splits:
            n = arms[(prof, c["cid"])]
            if n > 0:
                h = hits[(prof, c["cid"])]
                out[(prof, c["cid"])] = {"frac": np.array([h[g] / n for g in o.hgnc_ids]), "n_train": n,
                                         "source": "same_context_train"}
                continue
            others = [d["cid"] for d in contexts if d["cid"] != c["cid"] and arms[(prof, d["cid"])] > 0]
            num = np.zeros(len(o.hgnc_ids))
            den = np.zeros(len(o.hgnc_ids))
            for oc in others:
                h = hits[(prof, oc)]
                for k, g in enumerate(o.hgnc_ids):
                    if g in h:
                        num[k] += h[g]
                        den[k] += arms[(prof, oc)]
            out[(prof, c["cid"])] = {"frac": np.where(den > 0, num / np.maximum(den, 1), 0.0),
                                     "n_train": int(sum(arms[(prof, oc)] for oc in others)),
                                     "source": "pooled_other_context_train" if others else "no_training_arms"}
    return out


def build_context_labels(sid: str, stem: str, context_key: str, store, constructs, features, fmt: dict[str, Any],
                         outcomes: Outcomes, splits: dict[str, dict[str, str]], resp: dict[str, dict[str, Any]],
                         knowledge, hgnc_symbol, policy: LabelPolicy, split_version: str, out_path: Path,
                         nt_pseudo: int = 200, log_every: int = 500, panels_path: Path | None = None,
                         approved: dict[str, str] | None = None) -> dict[str, Any]:
    """``approved``: ``HGNC.approved`` (symbol -> HGNC ID), required when any parent targets a readthrough locus:
    its constituents are stored as symbols and are excluded from the panel by HGNC ID (``hgnc.readthrough_ids``).
    Eligibility is the context-POOLED control rule for every panel (DR-014), also under plate matching."""
    import pandas as pd

    cons = constructs[constructs.context_key == context_key].reset_index(drop=True)
    par = parents_of(cons, sid, stem)
    ids, proj, lib = context_inputs(store, features, fmt)
    if ids != outcomes.hgnc_ids:
        raise ValueError("feature universe differs from the outcomes file (stale tables?)")
    cc = ContextControls(store, cons, fmt, proj, lib)
    elig = eligible_mask(outcomes, policy)
    pos = {h: i for i, h in enumerate(ids)}
    pctx = {prof: PanelContext(ids, elig, outcomes.m0, ranked_responsive(ids, r["frac"], elig), r["source"],
                               r["n_train"]) for prof, r in resp.items()}
    rows: list[dict[str, Any]] = []
    panel_rows: list[dict[str, Any]] = []  # outcome-blind query panels (no labels): input to public builders
    panels_for_null: list[list[int]] = []
    group, ctrl = None, None
    stats: Counter = Counter()
    for k, r in enumerate(par.itertuples(index=False)):
        parts = {prof: a.get(r.node) for prof, a in splits.items()}
        parts = {p: v for p, v in parts.items() if v in ("train", "dev", "test")}
        if not parts:
            stats["parent_without_partition"] += 1
            continue
        if r.control_group != group or ctrl is None:
            group, ctrl = r.control_group, None
            ctrl = cc.draws(group, policy, sid, context_key)
        zp = z_rows(store, int(r.start), int(r.stop), proj, lib)
        targets = [t for t in str(r.hgnc_id).split("+")] if isinstance(r.hgnc_id, str) else []
        rt = r.readthrough_constituents
        if isinstance(rt, str) and rt and approved is None:
            raise ValueError(f"{r.condition_id}: readthrough constituents {rt!r} need the HGNC approved map")
        excl = readthrough_ids(rt, approved or {})
        nb: set[str] = set()
        for t in targets:
            nb |= knowledge.neighbours(t)
        for prof, part in sorted(parts.items()):
            panel = select_panel(r.condition_id, targets, pctx[prof], nb, panel_salt(split_version, prof),
                                 exclude=excl)
            pidx = panel.indices(pos)
            if prof == "G01":
                panels_for_null.append(pidx)
            res = panel_intervals(zp, ctrl, pidx, policy, r.condition_id, eligible_base=elig)
            pool_of = {g: name for name, gs in panel.pools.items() for g in gs}
            panel_rows += [{"profile": prof, "partition": part, "condition_id": r.condition_id, "node": r.node,
                            "gene": g, "pool": pool_of[g], "rank": i, "shortfall": bool(panel.shortfall)}
                           for i, g in enumerate(panel.genes)]
            for i, g in enumerate(panel.genes):
                rec = {"profile": prof, "partition": part, "condition_id": r.condition_id, "node": r.node,
                       "gene": g, "pool": pool_of[g], "delta": float(res.delta[i]), "se": float(res.se[i]),
                       "lower": float(res.lower[i]), "upper": float(res.upper[i]), "c": res.critical_value,
                       "eligible": bool(res.eligible[i])}
                for e in EPSILONS:
                    rec[f"label_e{int(round(e * 100)):03d}"] = (
                        label_from_interval(res.lower[i], res.upper[i], e) if res.eligible[i] else "ineligible")
                rows.append(rec)
            stats[f"panels:{prof}"] += 1
            if panel.shortfall:
                stats[f"shortfall:{prof}"] += 1
        if log_every and (k + 1) % log_every == 0:
            print(f"[labels] {sid}/{stem}/{context_key[:40]} {k + 1}/{len(par)}", flush=True)
    df = pd.DataFrame(rows)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_name(out_path.name + ".tmp")
    df.to_parquet(tmp, index=False)
    os.replace(tmp, out_path)
    sha = hashlib.sha256(out_path.read_bytes()).hexdigest()
    panels_sha = None
    if panels_path is not None:
        panels_path.parent.mkdir(parents=True, exist_ok=True)
        ptmp = panels_path.with_name(panels_path.name + ".tmp")
        pd.DataFrame(panel_rows).to_parquet(ptmp, index=False)
        os.replace(ptmp, panels_path)
        panels_sha = hashlib.sha256(panels_path.read_bytes()).hexdigest()
    sizes = [int(n) for n in par.n_cells] or [100]
    null = nt_null_rate(cc.z, sizes, panels_for_null or [list(range(min(48, len(ids))))], policy, sid,
                        context_key, n_pseudo=nt_pseudo) if cc.z.shape[0] >= 200 else {"status": "too_few_control_cells"}
    dist = {}
    if len(df):
        for (prof, part), d in df[df.eligible].groupby(["profile", "partition"]):
            dist[f"{prof}/{part}"] = {f"e{int(round(e * 100)):03d}": dict(Counter(d[f"label_e{int(round(e * 100)):03d}"]))
                                      for e in EPSILONS}
    rep = {"source_id": sid, "store": stem, "context_key": context_key, "labels_sha256": sha, "n_rows": len(df),
           "panels_sha256": panels_sha,
           "n_parents": int(len(par)), "stats": dict(stats), "nt_null": null, "class_distribution": dist,
           "policy_sha256": policy.sha256(), "split_version": split_version,
           "responsiveness_source": {p: r["source"] for p, r in resp.items()}}
    out_path.with_suffix(".json").write_text(json.dumps(rep, indent=1, sort_keys=True, default=str))
    return rep


def check_parity(labels_df, outcomes: Outcomes, policy: LabelPolicy, n: int = 200) -> dict[str, Any]:
    """Panel s.e. and Δ̂ equal the stored pointwise outcomes (same Philox keys) on a deterministic sample."""
    if not len(labels_df):
        return {"n": 0, "passes": False}
    d = labels_df.sort_values(["condition_id", "gene", "profile"]).head(n)
    i = np.array([outcomes.row[c] for c in d.condition_id])
    j = np.array([outcomes.pos[g] for g in d.gene])
    se = np.maximum(outcomes.se_raw[i, j], policy.variance_floor)
    ok_se = np.allclose(d.se.to_numpy(), se, rtol=1e-4)
    ok_d = np.allclose(d.delta.to_numpy(), outcomes.delta[i, j], atol=1e-5)
    return {"n": int(len(d)), "se_match": bool(ok_se), "delta_match": bool(ok_d), "passes": bool(ok_se and ok_d)}
