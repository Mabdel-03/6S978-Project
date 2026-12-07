"""P09 dose-series episodes (spec §7 P09), PUBLIC and PRIVATE halves.

One parent per (profile, compound, context) series with held-out doses. Interventions are the measured dose arms in
the frozen order (10, 100, 1000, 10000 nM). Per common-panel gene: direction3 on each HELD-OUT dose arm and one
dose_shape query over the full series (contrast kind dose_series over all four arms). Variants:

* ``hidden``: every dose arm is an intervention; nothing measured is supplied (information regime ``closed``).
* ``dose_support``: the TRAINING dose arms of the same series are supplied as support observations (G08i:
  10 nM and 10 µM measured, predict 100 nM and 1 µM; G08e: 10 nM to 1 µM measured, predict 10 µM); information
  regime ``support`` (spec §3.3).

Each dose arm has its OWN plate-matched vehicle control (DR-014; 598 of 610 series use four distinct control groups).
The episode therefore names one context per dose (``ctx_<dose>nM``, identical public cell context), binds each dose's
intervention or support observation to it and, in ``baseline_profile``, supplies that dose's own control asset. Gene
symbols are given as ``gene_annotation`` evidence, as in every other measured family.

Shape gold is a label-sequence shape (``data.dose``); unresolved series are ineligible, never forced monotone.
Interpolation vs extrapolation is the profile (G08i vs G08e), reported separately.
"""

from __future__ import annotations

import json
from typing import Any, Callable, Iterable

from ..data.dose import DOSE_ORDER_NM
from ..data.effects import LabelPolicy
from ..schemas.base import SCHEMA_VERSION
from .common import PROMPT_VERSION, TaskRecord, balanced_shards, gene_annotation_evidence, opaque, output_contract, parent_id
from .measured import public_context
from ..scoring.episode_scorer import SCORER_VERSION

P09_QUESTION = (
    "The compound is applied at the listed concentrations. Each concentration is compared with its own plate-matched "
    "vehicle controls: context ctx_<concentration> names that control set (the cells are the same). For each "
    "query gene: (1) for each queried concentration predict up, down (mean change larger than {eps} in magnitude on "
    "the scale mean log1p(counts per 10,000) treated minus control) or equivalent_mean (within plus or minus {eps}); "
    "(2) classify the gene's dose trajectory across ALL listed concentrations in increasing order, using the same "
    "per-concentration classes: flat (equivalent at every concentration), monotone_increasing, monotone_decreasing "
    "or nonmonotone. Do not assume monotonicity.{support}")
SUPPORT_NOTE = " Measured responses at some concentrations are supplied as support observations."
SHAPES = ["monotone_increasing", "monotone_decreasing", "nonmonotone", "flat"]


def _dose_tag(d: float) -> str:
    return f"{int(d)}nM"


def _ctx_id(d: float) -> str:
    return f"ctx_{_dose_tag(d)}"


def public_p09(panels, cons_of: Callable[[str], Any], asset_of: Callable[[str, str], dict],
               support_of: Callable[[str, str], dict | None], partitions: Iterable[str] = ("dev", "test"),
               policy: LabelPolicy | None = None, view: str = "baseline_profile",
               symbol_of: Callable[[str], str | None] = lambda h: None) -> tuple[list[TaskRecord], dict]:
    pol = policy or LabelPolicy()
    eps = pol.equivalence_margin
    out: list[TaskRecord] = []
    skipped: dict[str, int] = {}
    pan = panels[panels.partition.isin(set(partitions)) & panels.series_complete]
    for (prof, comp, ctx), g in pan.groupby(["profile", "compound_id", "context_key"], sort=True):
        g = g.sort_values("rank")
        doses = {float(k): v for k, v in json.loads(g.doses.iloc[0]).items()}
        held = [d for d in DOSE_ORDER_NM if doses[d]["partition"] in ("dev", "test")]
        train = [d for d in DOSE_ORDER_NM if doses[d]["partition"] == "train"]
        rows = {d: cons_of(doses[d]["condition_id"]) for d in DOSE_ORDER_NM}
        name = comp.split(":", 1)[1]
        genes = list(g.gene)
        for variant in ("hidden", "dose_support"):
            sup = {}
            if variant == "dose_support":
                if not train:
                    continue
                sup = {d: support_of(prof, doses[d]["condition_id"]) for d in train}
                if any(v is None for v in sup.values()):
                    skipped["missing_support_export"] = skipped.get("missing_support_export", 0) + 1
                    continue
            ref, inters, support = {}, [], []
            for k, d in enumerate(DOSE_ORDER_NM):
                inter = {"kind": "chemical", "targets": [name], "dose": {"value": d, "unit": "nM"},
                         "compound": {"name": name, "smiles": None, "pubchem_cid": None}, "context_id": _ctx_id(d)}
                if variant == "dose_support" and d in sup:
                    oid = f"s{k + 1}"
                    support.append({"observation_id": oid, "interventions": [{"intervention_id": f"{oid}i", **inter}],
                                    "handle": sup[d]["handle"], "effect_scale": "mean_log1p_tp10k_delta",
                                    "reference_frame": "matched_control", "sha256": sup[d]["sha256"],
                                    "n_cells": sup[d]["n_cells"]})
                    ref[d] = oid
                else:
                    iid = f"i{k + 1}"
                    inters.append({"intervention_id": iid, **inter})
                    ref[d] = iid
            per_gene = len(held) + 1
            pid = parent_id(f"P09|{prof}|{comp}|{ctx}", f"{view}|{variant}")
            for si, sg in enumerate(balanced_shards(genes, key=lambda x: x, salt=f"P09/{prof}/{variant}/{comp}/{ctx}",
                                                    max_n=max(1, 32 // per_gene))):
                queries, qmap = [], {}
                for k, gene in enumerate(sg):
                    for d in held:
                        qid = f"q{k + 1:02d}d{_dose_tag(d)}"
                        queries.append({"query_id": qid, "condition_id": ref[d], "readout": {"kind": "gene", "id": gene},
                                        "prediction_kind": "direction3", "classes": ["up", "down", "equivalent_mean"],
                                        "effect_scale": "mean_log1p_tp10k_delta", "reference_frame": "matched_control",
                                        "equivalence_margin": eps})
                        qmap[qid] = (gene, d)
                    qid = f"q{k + 1:02d}shape"
                    queries.append({"query_id": qid, "contrast": {"kind": "dose_series",
                                                                  "condition_ids": [ref[d] for d in DOSE_ORDER_NM]},
                                    "readout": {"kind": "gene", "id": gene}, "prediction_kind": "dose_shape",
                                    "classes": SHAPES, "effect_scale": "mean_log1p_tp10k_delta",
                                    "reference_frame": "matched_control", "equivalence_margin": eps})
                    qmap[qid] = (gene, "shape")
                cg = {d: rows[d].control_group if isinstance(rows[d].control_group, str) else "" for d in DOSE_ORDER_NM}
                base = []
                if view == "baseline_profile":
                    for d in DOSE_ORDER_NM:  # each dose's own plate-matched control
                        a = asset_of(ctx, cg[d])
                        base.append({"handle": a["handle"], "kind": "profile",
                                     "representation": "matched_control_pseudobulk_mean_log1p_tp10k",
                                     "effect_scale": "mean_log1p_tp10k",
                                     "gene_universe_sha256": a["gene_universe_sha256"], "sha256": a["sha256"],
                                     "n_cells": a["n_cells"], "context_id": _ctx_id(d),
                                     "missingness": "genes outside the mapped HGNC universe are absent, not zero"})
                pctx = public_context(ctx, "chemical")
                ep = {"schema_version": SCHEMA_VERSION, "episode_id": opaque("P09", prof, variant, comp, ctx, view, si),
                      "parent_episode_id": pid, "task_family": "P09", "track": "prediction",
                      "information_regime": "support" if variant == "dose_support" else "closed", "context": pctx,
                      "contexts": {_ctx_id(d): pctx for d in DOSE_ORDER_NM},
                      "interventions": inters, "baseline_inputs": base,
                      "evidence": [gene_annotation_evidence(list(sg), symbol_of)], "support_observations": support,
                      "queries": queries,
                      "output_contract": output_contract(), "prompt_version": PROMPT_VERSION,
                      "question": P09_QUESTION.format(eps=eps, support=SUPPORT_NOTE if support else "")}
                meta = {"family": "P09", "profile": prof, "partition": str(g.partition.iloc[0]), "variant": variant,
                        "compound_id": comp, "context_key": ctx, "source_id": str(g.source_id.iloc[0]),
                        "doses": {str(d): doses[d]["condition_id"] for d in DOSE_ORDER_NM},
                        "control_groups": {str(d): cg[d] for d in DOSE_ORDER_NM},
                        "nodes": [doses[d]["node"] for d in DOSE_ORDER_NM], "held_out_doses": held,
                        "fold": "interpolation" if prof == "G08i" else "extrapolation" if prof == "G08e" else prof,
                        "query_map": {q: [gn, dd] for q, (gn, dd) in qmap.items()},
                        "pools": {x: str(p) for x, p in zip(g.gene, g.pool)}, "cluster_id": comp, "shard": si}
                out.append(TaskRecord("P09", ep, None, meta))
    return out, skipped


def gold_p09(rec: TaskRecord, dose_labels: dict[tuple, dict], shapes: dict[tuple, dict], policy: LabelPolicy,
             exposure: str) -> dict[str, Any]:
    """``dose_labels[(profile, condition_id, gene)]`` and ``shapes[(profile, compound_id, context_key, gene)]``."""
    m = rec.meta
    qs = []
    # gold follows the PUBLIC query order: the meta's query_map is re-read from a sort_keys JSON index, where
    # "q01d1000nM" sorts before "q01d100nM" (G4 addendum scan 2026-12-07: 5,910 G08i episodes out of order)
    for qid in (q["query_id"] for q in rec.episode["queries"]):
        gene, d = m["query_map"][qid]
        if d == "shape":
            s = shapes[(m["profile"], m["compound_id"], m["context_key"], gene)]
            ok = s["shape"] in SHAPES
            q = {"eligible": ok, "ineligibility_reason": None if ok else "unresolved_series",
                 "label_state": None, "categorical_label": s["shape"] if ok else None, "point_estimate": None,
                 "interval": None, "eligible_metrics": ["dose_shape"] if ok else []}
        else:
            row = dose_labels[(m["profile"], m["doses"][str(float(d))], gene)]
            lab = row["label_e010"] if row["eligible"] else "ineligible"
            det = lab in ("up", "down", "equivalent_mean")
            q = {"eligible": det, "ineligibility_reason": None if det else (
                "unresolved_interval" if lab == "unresolved" else "control_expression_below_threshold_or_zero_information"),
                 "label_state": lab if det else ("unresolved" if lab == "unresolved" else None),
                 "categorical_label": None, "point_estimate": float(row["delta"]),
                 "interval": (float(row["lower"]), float(row["upper"])) if row["eligible"] else None,
                 "eligible_metrics": ["direction3"] if det else []}
        qs.append({"query_id": qid, **q, "accepted_alternatives": [], "cluster_id": m["cluster_id"],
                   "experimental_units": list(m["doses"].values()),
                   "strata": {"profile": m["profile"], "partition": m["partition"], "variant": m["variant"],
                              "fold": m["fold"], "dose_nM": str(d), "pool": m["pools"][gene], "exposure": exposure,
                              "source_id": m["source_id"], "context_key": m["context_key"]}})
    return {"schema_version": SCHEMA_VERSION, "episode_id": rec.episode_id, "truth_type": "measured_outcome",
            "inference_scope": policy.inference_scope, "label_policy_id": policy.name,
            "label_policy_sha256": policy.sha256(),
            "scorer": {"family": "P09", "version": SCORER_VERSION, "config": {"label_column": "label_e010"}},
            "queries": qs, "mechanism_reference": None,
            "provenance": {"source_ids": [m["source_id"]], "lineage_component_ids": m["nodes"],
                           "split_profile": m["profile"], "partition": m["partition"],
                           "parent_episode_id": rec.episode["parent_episode_id"]}}
