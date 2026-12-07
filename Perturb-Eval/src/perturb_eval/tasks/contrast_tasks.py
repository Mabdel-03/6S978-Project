"""P06 matched-context contrast episodes (spec §7 P06), PUBLIC and PRIVATE halves.

Episode shape (one per (profile, pair, variant) parent; balanced shards keep each gene's queries together):

* ``both_hidden``: contexts ``ctxA`` (first) and ``ctxB`` (second); interventions i1@ctxA and i2@ctxB (the same
  intervention). Per panel gene: qNNa (direction3 on i1), qNNb (direction3 on i2), qNNc (direction3 on the contrast
  [i1, i2], scale context_contrast_mean_log1p_tp10k, margin ε_C).
* ``source_supported``: i1@ctxB (scored) plus a support observation s1@ctxA carrying the measured TRAINING response
  (handle from ``tasks.support``). Per gene: qNNb on i1 and qNNc on the contrast [s1, i1]. Such items never claim
  the perturbation is experimentally unseen (the same perturbation was measured in ctxA).

The contrast is always (second − first) = (scored − supported). The public half reads only the label-free P06 panels
file, construct tables, control-asset and support indexes.
"""

from __future__ import annotations

from typing import Any, Callable, Iterable

from ..data.contrast import PRIMARY_CONTRAST_MARGIN
from ..data.effects import LabelPolicy
from ..schemas.base import SCHEMA_VERSION
from .common import (PROMPT_VERSION, TaskRecord, balanced_shards, gene_annotation_evidence, opaque, output_contract,
                     parent_id)
from .measured import intervention_of, modality_of, public_context
from ..scoring.episode_scorer import SCORER_VERSION

P06_QUESTION = {
    "both_hidden": (
        "The same intervention was applied in two contexts, ctxA and ctxB, each compared with matched control cells "
        "of its own context. For each query gene predict (a) the change under the intervention in ctxA, (b) the "
        "change in ctxB, both on the scale mean log1p(counts per 10,000) treated minus control with margin {eps}, "
        "and (c) the CONTEXT CONTRAST = change in ctxB minus change in ctxA: up (the response is larger in ctxB by "
        "more than {eps_c}), down (smaller by more than {eps_c}) or equivalent_mean (the contrast lies within plus or "
        "minus {eps_c}). Differences in baseline expression between the contexts are NOT response differences."),
    "source_supported": (
        "The measured response of this intervention in ctxA (relative to ctxA's matched controls) is supplied as a "
        "support observation. For each query gene predict the change in ctxB relative to ctxB's matched controls "
        "(scale mean log1p(counts per 10,000) treated minus control, margin {eps}) and the CONTEXT CONTRAST = change "
        "in ctxB minus change in ctxA: up (larger in ctxB by more than {eps_c}), down (smaller by more than "
        "{eps_c}) or equivalent_mean (within plus or minus {eps_c}). Differences in baseline expression between the "
        "contexts are NOT response differences."),
}
GENES_PER_SHARD = {"both_hidden": 10, "source_supported": 16}


def _baseline(asset: dict[str, Any], label: str) -> dict[str, Any]:
    return {"handle": asset["handle"], "kind": "profile",
            "representation": f"matched_control_pseudobulk_mean_log1p_tp10k ({label})",
            "effect_scale": "mean_log1p_tp10k", "gene_universe_sha256": asset["gene_universe_sha256"],
            "sha256": asset["sha256"], "n_cells": asset["n_cells"],
            "missingness": "genes outside the mapped HGNC universe are absent, not zero", "context_id": label}


def public_p06(panels, cons_of: Callable[[str, str, str], Any], asset_of: Callable[[str, str, str, str], dict[str, Any]],
               support_of: Callable[[str, str], dict[str, Any] | None], symbol_of: Callable[[str], str | None],
               partitions: Iterable[str] = ("dev", "test"), policy: LabelPolicy | None = None,
               eps_c: float = PRIMARY_CONTRAST_MARGIN, view: str = "baseline_profile") -> tuple[list[TaskRecord], dict]:
    """``panels``: label-free P06 panel rows; ``cons_of(source, store, condition_id)`` -> construct row;
    ``asset_of(source, store, context_key, control_group)`` -> control asset; ``support_of(profile, condition_id)`` -> support
    record (None if not exported: the item is then skipped and counted, never silently degraded)."""
    pol = policy or LabelPolicy()
    eps = pol.equivalence_margin
    parts = set(partitions)
    out: list[TaskRecord] = []
    skipped: dict[str, int] = {}
    pan = panels[panels.partition.isin(parts)]
    keys = ["profile", "variant", "pair_id", "condition_supported", "condition_scored"]
    for (prof, variant, pair_id, cs, cd), g in pan.groupby(keys, sort=True):
        g = g.sort_values("rank")
        first = g.iloc[0]
        rs = cons_of(first.source_supported, first.store_supported, cs)
        rd = cons_of(first.source_scored, first.store_scored, cd)
        mod = modality_of(rd.intervention_key)
        inter_s, inter_d = intervention_of(rs, mod), intervention_of(rd, mod)
        a_s = asset_of(first.source_supported, first.store_supported, first.context_supported,
                       rs.control_group if isinstance(rs.control_group, str) else "")
        a_d = asset_of(first.source_scored, first.store_scored, first.context_scored,
                       rd.control_group if isinstance(rd.control_group, str) else "")
        ctx_s, ctx_d = public_context(first.context_supported, mod), public_context(first.context_scored, mod)
        genes = list(g.gene)
        pid = parent_id(f"P06|{pair_id}|{prof}|{cs}|{cd}", f"{view}|{variant}")
        sup = None
        if variant == "source_supported":
            sup = support_of(prof, cs)
            if sup is None:
                skipped["missing_support_export"] = skipped.get("missing_support_export", 0) + 1
                continue
        shards = balanced_shards(genes, key=lambda x: x, salt=f"P06/{prof}/{variant}/{pair_id}/{cs}/{cd}",
                                 max_n=GENES_PER_SHARD[variant])
        for si, sg in enumerate(shards):
            eid = opaque("P06", prof, variant, pair_id, cs, cd, view, si)
            queries, qmap = [], {}
            for k, gene in enumerate(sg):
                stem = f"q{k + 1:02d}"
                if variant == "both_hidden":
                    queries.append({"query_id": f"{stem}a", "condition_id": "i1", "readout": {"kind": "gene", "id": gene},
                                    "prediction_kind": "direction3", "classes": ["up", "down", "equivalent_mean"],
                                    "effect_scale": "mean_log1p_tp10k_delta", "reference_frame": "matched_control",
                                    "equivalence_margin": eps})
                    qmap[f"{stem}a"] = (gene, "a")
                scored = "i2" if variant == "both_hidden" else "i1"
                first_id = "i1" if variant == "both_hidden" else "s1"
                queries.append({"query_id": f"{stem}b", "condition_id": scored, "readout": {"kind": "gene", "id": gene},
                                "prediction_kind": "direction3", "classes": ["up", "down", "equivalent_mean"],
                                "effect_scale": "mean_log1p_tp10k_delta", "reference_frame": "matched_control",
                                "equivalence_margin": eps})
                queries.append({"query_id": f"{stem}c", "contrast": {"kind": "context_contrast",
                                                                     "condition_ids": [first_id, scored]},
                                "readout": {"kind": "gene", "id": gene}, "prediction_kind": "direction3",
                                "classes": ["up", "down", "equivalent_mean"],
                                "effect_scale": "context_contrast_mean_log1p_tp10k",
                                "reference_frame": "other_context", "equivalence_margin": eps_c})
                qmap[f"{stem}b"], qmap[f"{stem}c"] = (gene, "b"), (gene, "c")
            if variant == "both_hidden":
                inters = [{**inter_s, "intervention_id": "i1", "context_id": "ctxA"},
                          {**inter_d, "intervention_id": "i2", "context_id": "ctxB"}]
                support = []
                base = [_baseline(a_s, "ctxA"), _baseline(a_d, "ctxB")] if view == "baseline_profile" else []
            else:
                inters = [{**inter_d, "intervention_id": "i1", "context_id": "ctxB"}]
                support = [{"observation_id": "s1", "interventions": [{**inter_s, "intervention_id": "s1i",
                                                                         "context_id": "ctxA"}],
                            "handle": sup["handle"], "effect_scale": "mean_log1p_tp10k_delta",
                            "reference_frame": "matched_control", "sha256": sup["sha256"], "n_cells": sup["n_cells"]}]
                base = [_baseline(a_s, "ctxA"), _baseline(a_d, "ctxB")] if view == "baseline_profile" else []
            ids = list(sg) + ([] if mod == "chemical" else list(inter_d["targets"]))
            ep = {"schema_version": SCHEMA_VERSION, "episode_id": eid, "parent_episode_id": pid, "task_family": "P06",
                  "track": "prediction", "information_regime": "support" if support else "closed", "context": ctx_d,
                  "contexts": {"ctxA": ctx_s, "ctxB": ctx_d}, "interventions": inters, "baseline_inputs": base,
                  "evidence": [gene_annotation_evidence(ids, symbol_of)], "support_observations": support,
                  "queries": queries, "output_contract": output_contract(), "prompt_version": PROMPT_VERSION,
                  "question": P06_QUESTION[variant].format(eps=eps, eps_c=eps_c)}
            meta = {"family": "P06", "profile": prof, "partition": str(first.partition), "variant": variant,
                    "pair_id": pair_id, "condition_supported": cs, "condition_scored": cd,
                    "node_supported": str(first.node_supported), "node_scored": str(first.node_scored),
                    "context_supported": first.context_supported, "context_scored": first.context_scored,
                    "source_supported": first.source_supported, "source_scored": first.source_scored,
                    "swapped": bool(first.swapped), "shard": si, "n_shards": len(shards), "modality": mod,
                    "query_map": qmap, "pools": {gene: str(p) for gene, p in zip(g.gene, g.pool)},
                    "cluster_id": "+".join(inter_d["targets"]),
                    "support_handle": sup["handle"] if sup else None}
            out.append(TaskRecord("P06", ep, None, meta))
    return out, skipped


def gold_p06(rec: TaskRecord, labels_by_key: dict[tuple, dict[str, Any]], policy: LabelPolicy, exposure: str,
             contrast_col: str = "label_c015") -> dict[str, Any]:
    """``labels_by_key[(profile, pair_id, condition_supported, condition_scored, gene)]`` -> P06 label row."""
    m = rec.meta
    qs = []
    for qid in (q["query_id"] for q in rec.episode["queries"]):  # public order (the meta index is sort_keys JSON)
        gene, part = m["query_map"][qid]
        row = labels_by_key[(m["profile"], m["pair_id"], m["condition_supported"], m["condition_scored"], gene)]
        col, est, lo, hi, el = {"a": ("label_a", "delta_a", "lower_a", "upper_a", "eligible_a"),
                                "b": ("label_b", "delta_b", "lower_b", "upper_b", "eligible_b"),
                                "c": (contrast_col, "contrast", "lower_c", "upper_c", "eligible_c")}[part]
        lab = row[col] if row[el] else "ineligible"
        determinate = lab in ("up", "down", "equivalent_mean")
        reason = None if determinate else ("unresolved_interval" if lab == "unresolved"
                                           else "control_expression_below_threshold_or_zero_information")
        qs.append({"query_id": qid, "eligible": determinate, "ineligibility_reason": reason,
                   "label_state": lab if determinate else ("unresolved" if lab == "unresolved" else None),
                   "categorical_label": None, "point_estimate": float(row[est]),
                   "interval": (float(row[lo]), float(row[hi])) if row[el] else None,
                   "eligible_metrics": ["direction3"] if determinate else [], "accepted_alternatives": [],
                   "cluster_id": m["cluster_id"], "experimental_units": [m["condition_supported"], m["condition_scored"]],
                   "strata": {"pair_id": m["pair_id"], "variant": m["variant"], "component": part,
                              "gene": gene, "pool": m["pools"][gene], "profile": m["profile"],
                              "partition": m["partition"], "modality": m["modality"], "exposure": exposure,
                              "change_class": ("changing" if lab in ("up", "down") else "invariant"
                                               if lab == "equivalent_mean" else "undetermined") if part == "c" else ""}})
    return {"schema_version": SCHEMA_VERSION, "episode_id": rec.episode_id, "truth_type": "measured_outcome",
            "inference_scope": policy.inference_scope, "label_policy_id": policy.name,
            "label_policy_sha256": policy.sha256(),
            "scorer": {"family": "P06", "version": SCORER_VERSION,
                       "config": {"contrast_label_column": contrast_col}},
            "queries": qs, "mechanism_reference": None,
            "provenance": {"source_ids": sorted({m["source_supported"], m["source_scored"]}),
                           "lineage_component_ids": [m["node_supported"], m["node_scored"]],
                           "split_profile": m["profile"], "partition": m["partition"],
                           "parent_episode_id": rec.episode["parent_episode_id"]}}
