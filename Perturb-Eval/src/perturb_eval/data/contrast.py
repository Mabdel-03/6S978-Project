"""P06 matched-context treatment-effect contrast gold (spec §7 P06; plan "P06").

For one intervention measured in contexts A and B, each against its OWN matched control,

    C_g = Δ_{B,g} − Δ_{A,g}.

A and B are independent experiments (different cells, different controls), so their bootstraps are independent; each
arm reuses exactly the Philox key of its own P03 intervals ((seed, source, control context, condition_id)) and the
context's shared control draw, so the component intervals here are the P03 intervals restricted to the P06 panel.
C* = Δ*_B − Δ*_A per draw; simultaneous max-t over the panel gives the contrast interval. Baseline expression
differences between A and B never enter C (each Δ is relative to its own control).

Labels per panel gene:
* component A and B: direction3 at ε (the P03 margin),
* contrast: ``up`` (C > ε_C: response larger in B), ``down`` (C < −ε_C) or ``equivalent_mean`` (invariant: the
  whole contrast interval inside ±ε_C; a non-significant contrast is NOT invariant, it is ``unresolved``).

ε_C is prespecified (``CONTRAST_MARGINS``) before any contrast is computed: a difference of two independent
estimates has ~√2 the sampling spread of one, so the primary ε_C = 0.15 ≈ √2·0.10, with 0.10 and 0.20 as
sensitivity margins.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from .effects import ControlDraws, LabelPolicy, base_eligibility, bootstrap_means, label_from_interval, philox
from .hgnc import readthrough_ids

CONTRAST_MARGINS = (0.10, 0.15, 0.20)
PRIMARY_CONTRAST_MARGIN = 0.15


@dataclass
class ArmInput:
    z: np.ndarray  # (cells × universe) log1p TP10K of the treated arm
    ctrl: ControlDraws  # the context's shared control draws (full universe)
    key: str  # condition_id (Philox arm key)
    panel: list[int]  # panel gene indices in THIS context's universe (same gene order as the other arm)
    eligible: np.ndarray | None = None  # context-POOLED control eligibility over the universe (DR-014; required
    #                                      when ``ctrl`` is a plate-matched group)


@dataclass
class ContrastResult:
    delta_a: np.ndarray
    delta_b: np.ndarray
    contrast: np.ndarray
    se_a: np.ndarray
    se_b: np.ndarray
    se_c: np.ndarray
    lower_a: np.ndarray
    upper_a: np.ndarray
    lower_b: np.ndarray
    upper_b: np.ndarray
    lower_c: np.ndarray
    upper_c: np.ndarray
    c_a: float
    c_b: float
    c_c: float
    eligible_a: np.ndarray
    eligible_b: np.ndarray
    eligible_c: np.ndarray


def _arm(a: ArmInput, policy: LabelPolicy) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    zp = a.z[:, a.panel]
    d_hat = zp.mean(0).astype(np.float64) - a.ctrl.mean[a.panel]
    rng = philox(policy.seed, a.ctrl.source, a.ctrl.context, a.key)
    boot = bootstrap_means(zp, rng, policy.bootstrap_draws) - a.ctrl.draws[:, a.panel]
    elig = base_eligibility(a.ctrl, a.panel, policy, a.eligible)
    return d_hat, boot, elig


def _maxt(est: np.ndarray, boot: np.ndarray, elig: np.ndarray, policy: LabelPolicy):
    se_raw = boot.std(axis=0, ddof=1)
    elig = elig & (se_raw > 0)
    se = np.maximum(se_raw, policy.variance_floor)
    if elig.any():
        t = np.abs(boot[:, elig] - est[elig]) / se[elig]
        c = float(np.quantile(t.max(axis=1), policy.confidence_level))
    else:
        c = float("nan")
    return se, est - c * se, est + c * se, c, elig


def contrast_intervals(a: ArmInput, b: ArmInput, policy: LabelPolicy) -> ContrastResult:
    if len(a.panel) != len(b.panel):
        raise ValueError("panels of A and B must list the same genes in the same order")
    da, ba, ea = _arm(a, policy)
    db, bb, eb = _arm(b, policy)
    se_a, lo_a, hi_a, c_a, ea = _maxt(da, ba, ea, policy)
    se_b, lo_b, hi_b, c_b, eb = _maxt(db, bb, eb, policy)
    cc = db - da
    se_c, lo_c, hi_c, c_c, ec = _maxt(cc, bb - ba, ea & eb, policy)
    return ContrastResult(da, db, cc, se_a, se_b, se_c, lo_a, hi_a, lo_b, hi_b, lo_c, hi_c, c_a, c_b, c_c, ea, eb, ec)


def contrast_rows(res: ContrastResult, genes: list[str], policy: LabelPolicy) -> list[dict]:
    rows = []
    for i, g in enumerate(genes):
        r = {"gene": g, "delta_a": float(res.delta_a[i]), "delta_b": float(res.delta_b[i]),
             "contrast": float(res.contrast[i]), "se_a": float(res.se_a[i]), "se_b": float(res.se_b[i]),
             "se_c": float(res.se_c[i]), "lower_a": float(res.lower_a[i]), "upper_a": float(res.upper_a[i]),
             "lower_b": float(res.lower_b[i]), "upper_b": float(res.upper_b[i]), "lower_c": float(res.lower_c[i]),
             "upper_c": float(res.upper_c[i]), "c_a": res.c_a, "c_b": res.c_b, "c_c": res.c_c,
             "eligible_a": bool(res.eligible_a[i]), "eligible_b": bool(res.eligible_b[i]),
             "eligible_c": bool(res.eligible_c[i]),
             "label_a": label_from_interval(res.lower_a[i], res.upper_a[i], policy.equivalence_margin)
             if res.eligible_a[i] else "ineligible",
             "label_b": label_from_interval(res.lower_b[i], res.upper_b[i], policy.equivalence_margin)
             if res.eligible_b[i] else "ineligible"}
        for m in CONTRAST_MARGINS:
            r[f"label_c{int(round(m * 100)):03d}"] = (label_from_interval(res.lower_c[i], res.upper_c[i], m)
                                                      if res.eligible_c[i] else "ineligible")
        rows.append(r)
    return rows


# --------------------------------------------------------------------------------------------------------------
# pair construction (private phase: writes labels AND a label-free panels file for the public builder)

HELD_OUT = ("dev", "test")


def match_key(row, match: str):
    if match == "target":
        k = str(row.intervention_key)
        return None if "+" in k else k  # single-target genetic arms only
    if match == "compound_dose":
        return (str(row.compound_id), round(float(row.dose_value), 6))
    raise ValueError(match)


def matched_pairs(par_a, par_b, match: str) -> list[tuple[Any, Any]]:
    kb = {}
    for r in par_b.itertuples(index=False):
        k = match_key(r, match)
        if k is not None:
            kb[k] = r
    out = []
    for r in par_a.itertuples(index=False):
        k = match_key(r, match)
        if k is not None and k in kb:
            out.append((r, kb[k]))
    return sorted(out, key=lambda p: p[0].condition_id)


def orientation(part_a: str | None, part_b: str | None) -> tuple[str, bool] | None:
    """(variant, swapped) for one profile, or None when the pair is not an item of that profile.
    both_hidden: both arms held out in the SAME partition (config orientation A -> B).
    source_supported: one arm is TRAIN (its measured response may be supplied) and the other held out; the
    contrast is oriented supported -> scored (swapped when the config's B is the training arm)."""
    if part_a in HELD_OUT and part_a == part_b:
        return "both_hidden", False
    if part_a == "train" and part_b in HELD_OUT:
        return "source_supported", False
    if part_b == "train" and part_a in HELD_OUT:
        return "source_supported", True
    return None


@dataclass
class ContextSide:
    sid: str
    stem: str
    context_key: str
    store: Any
    parents: Any  # parents_of(...) rows of this context
    ids: list[str]
    proj: Any
    lib: Any
    controls: Any  # outcomes.ContextControls
    eligible: np.ndarray  # control-expression eligibility over ids
    m0: np.ndarray
    _draws: dict = None  # type: ignore[assignment]

    def draws(self, group: str, policy: LabelPolicy):
        if self._draws is None:
            self._draws = {}
        if group not in self._draws:
            if len(self._draws) > 4:
                self._draws.pop(next(iter(self._draws)))
            self._draws[group] = self.controls.draws(group, policy, self.sid, self.context_key)
        return self._draws[group]


def build_pair_labels(pair: dict[str, Any], a: ContextSide, b: ContextSide, splits: dict[str, dict[str, str]],
                      resp: dict[tuple[str, str], dict[str, Any]], knowledge, policy: LabelPolicy,
                      split_version: str, out_labels, out_panels, log_every: int = 200,
                      approved: dict[str, str] | None = None) -> dict[str, Any]:
    """``resp[(profile, side)]`` with side in {"a", "b"}: TRAIN-only responsiveness of that context (pooled when the
    context has no training arms), used for the scored context's responsive pool. ``approved`` (``HGNC.approved``)
    resolves readthrough constituents, stored as symbols, to the HGNC IDs the panel excludes (DR-055). Each arm's
    eligibility is its side's context-pooled rule (``ContextSide.eligible``, DR-014)."""
    import hashlib
    import json
    import os
    from collections import Counter

    import pandas as pd

    from ..tasks.panels import PanelContext, select_panel
    from .labels import panel_salt, ranked_responsive
    from .outcomes import z_rows

    pairs = matched_pairs(a.parents, b.parents, pair["match"])
    rows, prow = [], []
    stats: Counter = Counter()
    pctx_cache: dict[tuple[str, bool], tuple[Any, dict, dict]] = {}

    def panel_ctx(prof: str, swapped: bool):
        if (prof, swapped) not in pctx_cache:
            src, dst = (b, a) if swapped else (a, b)
            pos_s = {h: i for i, h in enumerate(src.ids)}
            common = [h for h in dst.ids if h in pos_s]
            el = np.array([dst.eligible[dst.ids.index(h)] and src.eligible[pos_s[h]] for h in common]) \
                if common else np.zeros(0, bool)
            pos_d = {h: i for i, h in enumerate(dst.ids)}
            m0 = np.array([dst.m0[pos_d[h]] for h in common])
            r = resp[(prof, "a" if swapped else "b")]
            frac = np.array([r["frac"][pos_d[h]] for h in common])
            pc = PanelContext(common, el, m0, ranked_responsive(common, frac, el), r["source"], r["n_train"])
            pctx_cache[(prof, swapped)] = (pc, pos_s, pos_d)
        return pctx_cache[(prof, swapped)]

    for k, (ra, rb) in enumerate(pairs):
        items = {}
        for prof, asg in splits.items():
            o = orientation(asg.get(ra.node), asg.get(rb.node))
            if o is not None:
                items[prof] = o
        if not items:
            stats["pair_not_in_any_profile"] += 1
            continue
        za = z_rows(a.store, int(ra.start), int(ra.stop), a.proj, a.lib)
        zb = z_rows(b.store, int(rb.start), int(rb.stop), b.proj, b.lib)
        ca = a.draws(ra.control_group if isinstance(ra.control_group, str) else "", policy)
        cb = b.draws(rb.control_group if isinstance(rb.control_group, str) else "", policy)
        targets = [] if pair["match"] != "target" else str(ra.hgnc_id).split("+")
        rts = [getattr(r, "readthrough_constituents", "") for r in (ra, rb)]
        if approved is None and any(isinstance(x, str) and x for x in rts):
            raise ValueError(f"{ra.condition_id}/{rb.condition_id}: readthrough constituents need the HGNC approved map")
        excl = sorted({h for x in rts for h in readthrough_ids(x, approved or {})})
        nb: set[str] = set()
        for t in targets:
            nb |= knowledge.neighbours(t)
        for prof, (variant, swapped) in sorted(items.items()):
            pc, pos_s, pos_d = panel_ctx(prof, swapped)
            (rs, zs, cs, side_s), (rd, zd, cd, side_d) = (((rb, zb, cb, b), (ra, za, ca, a)) if swapped
                                                           else ((ra, za, ca, a), (rb, zb, cb, b)))
            panel = select_panel(f"{pair['id']}|{rs.condition_id}|{rd.condition_id}", targets, pc, nb,
                                 panel_salt(split_version, prof) + f"|P06|{pair['id']}", exclude=excl)
            res = contrast_intervals(ArmInput(zs, cs, rs.condition_id, [pos_s[g] for g in panel.genes], side_s.eligible),
                                     ArmInput(zd, cd, rd.condition_id, [pos_d[g] for g in panel.genes], side_d.eligible),
                                     policy)
            pool_of = {g: name for name, gs in panel.pools.items() for g in gs}
            base = {"profile": prof, "variant": variant, "pair_id": pair["id"], "swapped": swapped,
                    "partition": splits[prof][rd.node], "supported_partition": splits[prof][rs.node],
                    "condition_supported": rs.condition_id, "condition_scored": rd.condition_id,
                    "context_supported": side_s.context_key, "context_scored": side_d.context_key,
                    "source_supported": side_s.sid, "source_scored": side_d.sid,
                    "store_supported": side_s.stem, "store_scored": side_d.stem,
                    "node_supported": rs.node, "node_scored": rd.node}
            for i, (g, rec) in enumerate(zip(panel.genes, contrast_rows(res, panel.genes, policy))):
                prow.append({**base, "gene": g, "pool": pool_of[g], "rank": i, "shortfall": bool(panel.shortfall)})
                rows.append({**base, "pool": pool_of[g], **rec})
            stats[f"{prof}:{variant}"] += 1
        if log_every and (k + 1) % log_every == 0:
            print(f"[P06] {pair['id']} {k + 1}/{len(pairs)}", flush=True)
    out = {}
    for path, data in ((out_labels, rows), (out_panels, prow)):
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp")
        pd.DataFrame(data).to_parquet(tmp, index=False)
        os.replace(tmp, path)
        out[path] = hashlib.sha256(path.read_bytes()).hexdigest()
    df = pd.DataFrame(rows)
    dist = {}
    if len(df):
        for (prof, var), d in df.groupby(["profile", "variant"]):
            dist[f"{prof}/{var}"] = {"contrast_c015": dict(Counter(d.label_c015)), "scored": dict(Counter(d.label_b))}
    rep = {"pair_id": pair["id"], "role": pair["role"], "n_matched_pairs": len(pairs), "stats": dict(stats),
           "labels_sha256": out[out_labels], "panels_sha256": out[out_panels], "class_distribution": dist,
           "policy_sha256": policy.sha256(), "split_version": split_version}
    out_labels.with_suffix(".json").write_text(json.dumps(rep, indent=1, sort_keys=True, default=str))
    return rep
