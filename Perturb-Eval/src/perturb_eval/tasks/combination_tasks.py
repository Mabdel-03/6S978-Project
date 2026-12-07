"""P07 (single-to-combination response) and P08 (statistical interaction) episodes, PUBLIC and PRIVATE halves
(spec §7 P07/P08).

Items are held-out double arms AB of one context whose singles A and B were measured there (Norman D04 CRISPRa;
A+B and B+A are one unordered item). Both families reuse the outcome-blind P03 panel of AB (the label-free
P07/P08 panels file from ``labels interactions``).

* P07: per panel gene, direction3 on the AB response (matched-control frame, margin ε). Gold = the P03 label of AB.
* P08: per panel gene, direction3 on I = Δ_AB − Δ_A − Δ_B (scale interaction_mean_log1p_tp10k, frame
  additive_expectation): up = joint response above the additive expectation by more than the margin, down = below,
  equivalent_mean = additive within the margin. Gold = joint-draw interaction intervals.

Variants: ``components_hidden`` (interventions only) and ``single_support`` (the measured singles are supplied as
TRAINING support observations; only when both singles are TRAIN in the profile). Every item carries its seen stratum
(both/one/neither singles in training). ``partial_support`` is not built in v0.1 (recorded).
"""

from __future__ import annotations

from typing import Any, Callable, Iterable

from ..data.effects import LabelPolicy
from ..schemas.base import SCHEMA_VERSION
from .common import (PROMPT_VERSION, TaskRecord, balanced_shards, gene_annotation_evidence, opaque, output_contract,
                     parent_id)
from .measured import public_context
from ..scoring.episode_scorer import SCORER_VERSION

P07_QUESTION = {
    "components_hidden": (
        "Two genes are perturbed together (a combination). For each query gene predict how its mean expression changes "
        "under the COMBINATION relative to matched control cells, on the scale mean log1p(counts per 10,000) treated "
        "minus control: up, down (change larger than {eps} in magnitude) or equivalent_mean (within plus or minus "
        "{eps}), with a probability for each class."),
    "single_support": (
        "Two genes are perturbed together (a combination). The measured responses to each single perturbation are "
        "supplied as support observations. For each query gene predict how its mean expression changes under the "
        "COMBINATION relative to matched control cells, on the scale mean log1p(counts per 10,000) treated minus "
        "control: up, down (change larger than {eps} in magnitude) or equivalent_mean (within plus or minus {eps})."),
}
P08_QUESTION = {
    "components_hidden": (
        "For each query gene, compare the response to the combination with the additive expectation from the two "
        "single perturbations, all relative to the same matched controls on the scale mean log1p(counts per 10,000): "
        "interaction = change(A+B) minus change(A) minus change(B). Answer up (interaction above +{eps}), down (below "
        "-{eps}) or equivalent_mean (additive: within plus or minus {eps}), with a probability for each class."),
    "single_support": (
        "The measured responses to each single perturbation are supplied as support observations. For each query "
        "gene, predict the interaction = change(A+B) minus change(A) minus change(B) on the scale mean "
        "log1p(counts per 10,000) relative to the shared matched controls: up (above +{eps}), down (below -{eps}) or "
        "equivalent_mean (additive within plus or minus {eps})."),
}


def _single(cons_row) -> dict[str, Any]:
    return {"kind": "crispra" if str(cons_row.intervention_key).startswith("crispra") else
            str(cons_row.intervention_key).split(":", 1)[0], "targets": [str(cons_row.hgnc_id)]}


def public_combination(family: str, panels, cons_of: Callable[[str], Any], asset_of: Callable[[str, str], dict],
                       support_of: Callable[[str, str], dict | None], symbol_of: Callable[[str], str | None],
                       partitions: Iterable[str] = ("dev", "test"), policy: LabelPolicy | None = None,
                       view: str = "baseline_profile") -> tuple[list[TaskRecord], dict]:
    assert family in ("P07", "P08")
    pol = policy or LabelPolicy()
    eps = pol.equivalence_margin
    out: list[TaskRecord] = []
    skipped: dict[str, int] = {}
    pan = panels[panels.partition.isin(set(partitions))]
    for (prof, cab), g in pan.groupby(["profile", "condition_ab"], sort=True):
        g = g.sort_values("rank")
        f = g.iloc[0]
        r_ab, r_a, r_b = cons_of(cab), cons_of(f.condition_a), cons_of(f.condition_b)
        sa, sb = _single(r_a), _single(r_b)
        ab = {"kind": sa["kind"], "targets": sorted(sa["targets"] + sb["targets"])}
        asset = asset_of(f.context_key, r_ab.control_group if isinstance(r_ab.control_group, str) else "")
        genes = list(g.gene)
        variants = ["components_hidden"] + (["single_support"] if bool(f.single_support_ok) else [])
        for variant in variants:
            sups = None
            if variant == "single_support":
                sups = (support_of(prof, f.condition_a), support_of(prof, f.condition_b))
                if None in sups:
                    skipped["missing_support_export"] = skipped.get("missing_support_export", 0) + 1
                    continue
            pid = parent_id(f"{family}|{prof}|{cab}", f"{view}|{variant}")
            for si, sg in enumerate(balanced_shards(genes, key=lambda x: x, salt=f"{family}/{prof}/{variant}/{cab}")):
                eid = opaque(family, prof, variant, cab, view, si)
                if variant == "components_hidden" and family == "P08":
                    inters = [{"intervention_id": "i1", **sa}, {"intervention_id": "i2", **sb},
                              {"intervention_id": "i3", **ab}]
                    ab_id, refs = "i3", ["i3", "i1", "i2"]
                else:
                    inters = [{"intervention_id": "i1", **ab}]
                    ab_id, refs = "i1", ["i1", "s1", "s2"]
                support = []
                if sups:
                    for oid, s, rec in (("s1", sa, sups[0]), ("s2", sb, sups[1])):
                        support.append({"observation_id": oid, "interventions": [{"intervention_id": f"{oid}i", **s}],
                                        "handle": rec["handle"], "effect_scale": "mean_log1p_tp10k_delta",
                                        "reference_frame": "matched_control", "sha256": rec["sha256"],
                                        "n_cells": rec["n_cells"]})
                if family == "P07":
                    queries = [{"query_id": f"q{k + 1:02d}", "condition_id": ab_id,
                                "readout": {"kind": "gene", "id": x}, "prediction_kind": "direction3",
                                "classes": ["up", "down", "equivalent_mean"], "effect_scale": "mean_log1p_tp10k_delta",
                                "reference_frame": "matched_control", "equivalence_margin": eps}
                               for k, x in enumerate(sg)]
                else:
                    queries = [{"query_id": f"q{k + 1:02d}", "contrast": {"kind": "interaction", "condition_ids": refs},
                                "readout": {"kind": "gene", "id": x}, "prediction_kind": "direction3",
                                "classes": ["up", "down", "equivalent_mean"],
                                "effect_scale": "interaction_mean_log1p_tp10k",
                                "reference_frame": "additive_expectation", "equivalence_margin": eps}
                               for k, x in enumerate(sg)]
                ep = {"schema_version": SCHEMA_VERSION, "episode_id": eid, "parent_episode_id": pid,
                      "task_family": family, "track": "prediction",
                      "information_regime": "support" if support else "closed",
                      "context": public_context(f.context_key, sa["kind"]), "interventions": inters,
                      "baseline_inputs": [{"handle": asset["handle"], "kind": "profile",
                                           "representation": "matched_control_pseudobulk_mean_log1p_tp10k",
                                           "effect_scale": "mean_log1p_tp10k",
                                           "gene_universe_sha256": asset["gene_universe_sha256"],
                                           "sha256": asset["sha256"], "n_cells": asset["n_cells"],
                                           "missingness": "genes outside the mapped HGNC universe are absent, not zero"}]
                      if view == "baseline_profile" else [],
                      "evidence": [gene_annotation_evidence(list(sg) + ab["targets"], symbol_of)],
                      "support_observations": support, "queries": queries, "output_contract": output_contract(),
                      "prompt_version": PROMPT_VERSION,
                      "question": (P07_QUESTION if family == "P07" else P08_QUESTION)[variant].format(eps=eps)}
                meta = {"family": family, "profile": prof, "partition": str(f.partition), "variant": variant,
                        "condition_id": cab, "condition_a": str(f.condition_a), "condition_b": str(f.condition_b),
                        "node": str(f.node_ab), "seen": str(f.seen), "source_id": str(f.source_id),
                        "store": str(f.store), "context_key": str(f.context_key), "shard": si,
                        "query_genes": {q["query_id"]: q["readout"]["id"] for q in queries},
                        "pools": {x: str(p) for x, p in zip(g.gene, g.pool)}, "cluster_id": "+".join(ab["targets"]),
                        "modality": sa["kind"], "asset": asset["handle"]}
                out.append(TaskRecord(family, ep, None, meta))
    return out, skipped


def gold_combination(rec: TaskRecord, labels: dict[tuple[str, str, str], dict[str, Any]], policy: LabelPolicy,
                     exposure: str, label_col: str) -> dict[str, Any]:
    """P07: ``labels`` = P03 rows {(profile, condition_ab, gene)}, label_col label_e010, value 'delta'.
    P08: interaction rows {(profile, condition_ab, gene)}, label_col label_i010, value 'interaction'."""
    m = rec.meta
    value = "delta" if m["family"] == "P07" else "interaction"
    qs = []
    for qid, gene in m["query_genes"].items():
        row = labels[(m["profile"], m["condition_id"], gene)]
        lab = row[label_col] if row["eligible"] else "ineligible"
        determinate = lab in ("up", "down", "equivalent_mean")
        reason = None if determinate else ("unresolved_interval" if lab == "unresolved"
                                           else "control_expression_below_threshold_or_zero_information")
        qs.append({"query_id": qid, "eligible": determinate, "ineligibility_reason": reason,
                   "label_state": lab if determinate else ("unresolved" if lab == "unresolved" else None),
                   "categorical_label": None, "point_estimate": float(row[value]),
                   "interval": (float(row["lower"]), float(row["upper"])) if row["eligible"] else None,
                   "eligible_metrics": ["direction3"] if determinate else [], "accepted_alternatives": [],
                   "cluster_id": m["cluster_id"],
                   "experimental_units": [m["condition_id"], m["condition_a"], m["condition_b"]],
                   "strata": {"source_id": m["source_id"], "context_key": m["context_key"], "profile": m["profile"],
                              "partition": m["partition"], "variant": m["variant"], "seen": m["seen"],
                              "pool": m["pools"][gene], "modality": m["modality"], "exposure": exposure}})
    return {"schema_version": SCHEMA_VERSION, "episode_id": rec.episode_id, "truth_type": "measured_outcome",
            "inference_scope": policy.inference_scope, "label_policy_id": policy.name,
            "label_policy_sha256": policy.sha256(),
            "scorer": {"family": m["family"], "version": SCORER_VERSION, "config": {"label_column": label_col}},
            "queries": qs, "mechanism_reference": None,
            "provenance": {"source_ids": [m["source_id"]], "lineage_component_ids": [m["node"]],
                           "split_profile": m["profile"], "partition": m["partition"],
                           "parent_episode_id": rec.episode["parent_episode_id"]}}
