"""Legacy (D01) joins against our own outcomes (plan B7; T-D01 follow-up; G3).

B7: PerturbQA direction rows encode 1 = increase, 0 = decrease. On TRAIN rows, the sign of our independently
computed Δ̂ (primary construct of the perturbed target vs the matched NT pool, same source screen) must agree
with the label in more than 90% of joinable rows; otherwise our scorer could not reproduce gold (hard stop).

DE sanity (reported, not a gate): on train DE rows, |Δ̂|/s.e. should separate label-1 from label-0 pairs
(AUROC well above 0.5). Both checks touch train rows only; no test row is read here.

Symbols are resolved through the locked HGNC table; ambiguous or unmapped symbols are counted and skipped.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

from ..scoring.metrics import auroc
from .hgnc import HGNC
from .importers.perturbqa import read_rows
from .outcomes import Outcomes

B7_THRESHOLD = 0.90


class LegacyHardStop(RuntimeError):
    pass


def _cond_by_target(constructs) -> dict[str, str]:
    prim = constructs[(~constructs.is_control) & constructs.primary_construct & constructs.qc_pass]
    return dict(zip(prim.hgnc_id, prim.condition_id))


def join_rows(rows, hgnc: HGNC, outcomes: Outcomes, cond_by_target: dict[str, str]):
    stats: Counter = Counter()
    out = []
    cache: dict[str, Any] = {}

    def res(s):
        if s not in cache:
            cache[s] = hgnc.resolve(s)
        return cache[s]

    for r in rows:
        rp, rg = res(r.pert), res(r.gene)
        if not rp.hgnc_id:
            stats[f"pert_{rp.how}"] += 1
            continue
        if not rg.hgnc_id:
            stats[f"gene_{rg.how}"] += 1
            continue
        cid = cond_by_target.get(rp.hgnc_id)
        if cid is None or cid not in outcomes.row:
            stats["pert_condition_missing_or_failed_qc"] += 1
            continue
        j = outcomes.pos.get(rg.hgnc_id)
        if j is None:
            stats["gene_not_in_universe"] += 1
            continue
        i = outcomes.row[cid]
        stats["joined"] += 1
        out.append((r, float(outcomes.delta[i, j]), float(max(outcomes.se_raw[i, j], 0.005))))
    return out, stats


def b7_direction(datasets_dir: Path, subset: str, hgnc: HGNC, outcomes: Outcomes, constructs) -> dict[str, Any]:
    rows = [r for r in read_rows(datasets_dir, subset, "dir") if r.split == "train"]
    joined, stats = join_rows(rows, hgnc, outcomes, _cond_by_target(constructs))
    agree = [(d > 0) == (r.label == "1") for r, d, _ in joined if d != 0]
    zero = sum(1 for _, d, _ in joined if d == 0)
    frac = float(np.mean(agree)) if agree else float("nan")
    by_label = {lab: float(np.mean([(d > 0) == (lab == "1") for r, d, _ in joined if r.label == lab and d != 0]))
                for lab in ("0", "1") if any(r.label == lab for r, _, _ in joined)}
    return {"subset": subset, "n_train_rows": len(rows), "join": dict(stats), "n_compared": len(agree),
            "n_zero_delta": zero, "sign_agreement": frac, "agreement_by_label": by_label,
            "threshold": B7_THRESHOLD, "passes": bool(agree) and frac > B7_THRESHOLD}


def de_separation(datasets_dir: Path, subset: str, hgnc: HGNC, outcomes: Outcomes, constructs) -> dict[str, Any]:
    rows = [r for r in read_rows(datasets_dir, subset, "de") if r.split == "train"]
    joined, stats = join_rows(rows, hgnc, outcomes, _cond_by_target(constructs))
    y = [int(r.label) for r, _, _ in joined]
    t = [abs(d) / s for _, d, s in joined]
    return {"subset": subset, "n_train_rows": len(rows), "join": dict(stats),
            "auroc_abs_t_vs_de_label": auroc(y, t) if joined else float("nan"),
            "label_counts": dict(Counter(y))}


def b7_set_direction(datasets_dir: Path, hgnc: HGNC, outcomes: Outcomes, constructs,
                     subset: str = "k562_set") -> dict[str, Any]:
    """K562-Set direction rows are (perturbation, gene CLUSTER) pairs; cluster members come from
    ``k562_set-mapping.json``. Our set-level direction is the sign of the mean Δ̂ over members in the mapped
    universe (an approximation of the upstream set statistic; reported with member coverage)."""
    mapping = json.loads((datasets_dir / f"{subset}-mapping.json").read_text())
    members: dict[str, list[int]] = {}
    unmapped = Counter()
    for name, genes in mapping.items():
        idx = []
        for g in genes:
            r = hgnc.resolve(g)
            j = outcomes.pos.get(r.hgnc_id) if r.hgnc_id else None
            if j is None:
                unmapped[name] += 1
            else:
                idx.append(j)
        members[name] = idx
    cond = _cond_by_target(constructs)
    rows = [r for r in read_rows(datasets_dir, subset, "dir") if r.split == "train"]
    stats: Counter = Counter()
    agree = []
    for r in rows:
        rp = hgnc.resolve(r.pert)
        cid = cond.get(rp.hgnc_id) if rp.hgnc_id else None
        if cid is None or cid not in outcomes.row:
            stats["pert_missing"] += 1
            continue
        idx = members.get(r.gene)
        if not idx:
            stats["set_unknown_or_empty"] += 1
            continue
        d = float(np.mean(outcomes.delta[outcomes.row[cid], idx]))
        stats["joined"] += 1
        if d != 0:
            agree.append((d > 0) == (r.label == "1"))
    frac = float(np.mean(agree)) if agree else float("nan")
    return {"subset": subset, "n_train_rows": len(rows), "join": dict(stats), "n_compared": len(agree),
            "sign_agreement": frac, "threshold": B7_THRESHOLD, "passes": bool(agree) and frac > B7_THRESHOLD,
            "set_member_coverage": {k: f"{len(v)}/{len(v) + unmapped[k]}" for k, v in sorted(members.items())}}
