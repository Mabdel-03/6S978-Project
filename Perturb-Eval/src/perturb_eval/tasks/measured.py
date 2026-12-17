"""Measured-outcome task builders, split into a PUBLIC half and a PRIVATE half (spec §8.4; T-L05).

``public_p03`` reads only label-free inputs: the panels file written by ``labels build`` (profile, condition, gene,
pool, rank), the construct table (identities, contexts) and the control-asset index. It never opens outcomes or
labels, so it can run under ``access.forbid_private_reads``. ``gold_p03`` then joins the private labels to the
query map that the public half produced. The split profile and partition are private run metadata (``meta``), never
part of the episode.
"""

from __future__ import annotations

from typing import Any, Callable, Iterable

from ..data.effects import LabelPolicy
from ..data.interventions import is_combination, key_modality
from ..data.lineage_build import cond_node
from ..schemas.base import SCHEMA_VERSION
from .common import (PROMPT_VERSION, TaskRecord, balanced_shards, gene_annotation_evidence, opaque, output_contract,
                     parent_id)
from ..scoring.episode_scorer import SCORER_VERSION

MODALITY_PROTOCOL = {"crispri": "CRISPR interference (dCas9-KRAB) single-cell Perturb-seq",
                     "crispra": "CRISPR activation single-cell Perturb-seq",
                     "chemical": "single-cell chemical transcriptomics (sci-Plex) after 24 h or 72 h compound exposure"}
P03_QUESTION = ("For each query gene, predict how its mean expression changes under the intervention relative to the "
                "matched control cells of the same context, on the scale mean log1p(counts per 10,000) treated minus "
                "control. Answer up (increase larger than the margin), down (decrease larger than the margin) or "
                "equivalent_mean (the true mean change lies within plus or minus the margin), with a probability for "
                "each class.")


def ctx_fields(context_key: str) -> dict[str, str]:
    out = {}
    for part in context_key.split("|"):
        k, _, v = part.partition("=")
        out[k] = v
    return out


def public_context(context_key: str, modality: str) -> dict[str, Any]:
    f = ctx_fields(context_key)
    ctx: dict[str, Any] = {"species": f.get("species", "human")}
    if f.get("cell_line"):
        ctx["cell_line"] = f["cell_line"]
    if f.get("treatment"):
        ctx["state"] = f"cells treated with {f['treatment']}"
    if f.get("time"):
        ctx["time_value"], ctx["time_unit"] = float(f["time"]), "h"
    elif f.get("day"):
        ctx["time_value"], ctx["time_unit"] = float(f["day"]), "d"
    ctx["protocol"] = MODALITY_PROTOCOL.get(modality, modality)
    return ctx


def intervention_of(row, modality: str) -> dict[str, Any]:
    if modality == "chemical":
        name = str(row.compound_id).split(":", 1)[1]
        return {"intervention_id": "i1", "kind": "chemical", "targets": [name],
                "dose": {"value": float(row.dose_value), "unit": "nM"},
                "compound": {"name": name, "smiles": None, "pubchem_cid": None}}
    return {"intervention_id": "i1", "kind": modality, "targets": sorted(str(row.hgnc_id).split("+"))}


def modality_of(intervention_key: str) -> str:
    return key_modality(intervention_key)  # prefix-aware: "+" inside a compound name is not a combination (DR-038)


def public_p03(sid: str, stem: str, panels, constructs, asset_of: Callable[[str, str], dict[str, Any]],
               symbol_of: Callable[[str], str | None], partitions: Iterable[str] = ("dev", "test"),
               profiles: Iterable[str] | None = None, view: str = "baseline_profile",
               policy: LabelPolicy | None = None, exclude_combinations: bool = True,
               exclude_profiles: Iterable[str] = ("G08i", "G08e")) -> list[TaskRecord]:
    """``panels``: label-free panel rows of ONE store file; ``asset_of(context_key, control_group)`` -> asset record.
    Ownership (DR-015): combination arms (A+B) belong to P07/P08 and the G08 dose folds to P09, so P03 builds neither
    and no measured direction3 item is scored twice."""
    pol = policy or LabelPolicy()
    parts = set(partitions)
    want = set(profiles) if profiles else None
    rows = constructs.set_index("condition_id")
    out: list[TaskRecord] = []
    pan = panels[panels.partition.isin(parts)]
    if want is not None:
        pan = pan[pan.profile.isin(want)]
    pan = pan[~pan.profile.isin(set(exclude_profiles))]
    for (prof, cid), g in pan.groupby(["profile", "condition_id"], sort=True):
        r = rows.loc[cid]
        if exclude_combinations and is_combination(r.intervention_key):
            continue
        mod = modality_of(r.intervention_key)
        ctx_key = r.context_key
        node = cond_node(sid, stem, r.intervention_key, ctx_key)
        asset = asset_of(ctx_key, r.control_group if isinstance(r.control_group, str) else "")
        inter = intervention_of(r, mod)
        genes = list(g.sort_values("rank").gene)
        pid = parent_id(node, view)
        shards = balanced_shards(genes, key=lambda x: x, salt=f"P03/{prof}/{cid}")
        for si, sg in enumerate(shards):
            eid = opaque("P03", prof, cid, view, si)
            queries = [{"query_id": f"q{k + 1:02d}", "condition_id": "i1", "readout": {"kind": "gene", "id": gene},
                        "prediction_kind": "direction3", "classes": ["up", "down", "equivalent_mean"],
                        "effect_scale": "mean_log1p_tp10k_delta", "reference_frame": "matched_control",
                        "equivalence_margin": pol.equivalence_margin} for k, gene in enumerate(sg)]
            ids = list(sg) + ([t for t in inter["targets"]] if mod != "chemical" else [])
            ep = {"schema_version": SCHEMA_VERSION, "episode_id": eid, "parent_episode_id": pid, "task_family": "P03",
                  "track": "prediction", "information_regime": "closed", "context": public_context(ctx_key, mod),
                  "interventions": [inter],
                  "baseline_inputs": [{"handle": asset["handle"], "kind": "profile",
                                       "representation": "matched_control_pseudobulk_mean_log1p_tp10k",
                                       "effect_scale": "mean_log1p_tp10k", "gene_universe_sha256":
                                       asset["gene_universe_sha256"], "sha256": asset["sha256"],
                                       "n_cells": asset["n_cells"],
                                       "missingness": "genes outside the mapped HGNC universe are absent, not zero"}]
                  if view == "baseline_profile" else [],
                  "evidence": [gene_annotation_evidence(ids, symbol_of)], "support_observations": [],
                  "queries": queries, "output_contract": output_contract(), "prompt_version": PROMPT_VERSION,
                  "question": P03_QUESTION}
            meta = {"family": "P03", "profile": prof, "partition": str(g.partition.iloc[0]), "source_id": sid,
                    "store": stem, "context_key": ctx_key, "condition_id": cid, "node": node, "view": view,
                    "shard": si, "n_shards": len(shards), "modality": mod,
                    "query_genes": {q["query_id"]: q["readout"]["id"] for q in queries},
                    "pools": {q["query_id"]: str(g.set_index("gene").loc[q["readout"]["id"], "pool"]) for q in queries},
                    "cluster_id": "+".join(inter["targets"]), "asset": asset["handle"]}
            out.append(TaskRecord("P03", ep, None, meta))
    return out


def gold_p03(rec: TaskRecord, labels_by_key: dict[tuple[str, str, str], dict[str, Any]], policy: LabelPolicy,
             label_col: str = "label_e010", exposure: str = "audited_no_known_overlap") -> dict[str, Any]:
    """Private gold for one public P03 record from the private labels {(profile, condition_id, gene): row}."""
    m = rec.meta
    qs = []
    for qid, gene in m["query_genes"].items():
        row = labels_by_key[(m["profile"], m["condition_id"], gene)]
        lab = row[label_col] if row["eligible"] else "ineligible"
        determinate = lab in ("up", "down", "equivalent_mean")
        reason = None if determinate else ("unresolved_interval" if lab == "unresolved"
                                           else "control_expression_below_threshold_or_zero_information")
        qs.append({"query_id": qid, "eligible": determinate, "ineligibility_reason": reason,
                   "label_state": lab if determinate else ("unresolved" if lab == "unresolved" else None),
                   "categorical_label": None, "point_estimate": float(row["delta"]),
                   "interval": (float(row["lower"]), float(row["upper"])) if row["eligible"] else None,
                   "eligible_metrics": ["direction3"] if determinate else [], "accepted_alternatives": [],
                   "cluster_id": m["cluster_id"], "experimental_units": [m["condition_id"]],
                   "strata": {"source_id": m["source_id"], "context_key": m["context_key"], "profile": m["profile"],
                              "partition": m["partition"], "pool": m["pools"][qid], "modality": m["modality"],
                              "exposure": exposure}})
    if not any(q["eligible"] for q in qs):
        pass  # all-unresolved shards stay in the release; the scorer reports them as ineligible, never dropped
    return {"schema_version": SCHEMA_VERSION, "episode_id": rec.episode_id, "truth_type": "measured_outcome",
            "inference_scope": policy.inference_scope, "label_policy_id": policy.name,
            "label_policy_sha256": policy.sha256(),
            "scorer": {"family": "P03", "version": SCORER_VERSION, "config": {"label_column": label_col}},
            "queries": qs, "mechanism_reference": None,
            "provenance": {"source_ids": [m["source_id"]], "lineage_component_ids": [m["node"]],
                           "split_profile": m["profile"], "partition": m["partition"],
                           "parent_episode_id": rec.episode["parent_episode_id"]}}


P04_QUESTION = ("Predict the full response of the intervention relative to the matched control cells, on the scale mean "
                "log1p(counts per 10,000) treated minus control, for every gene of the mapped universe given by the "
                "baseline profile. Query q01 asks for the numeric change of every gene as a delta_profile artifact; "
                "query q02 asks for genes ranked from most to least affected, each with the predicted sign, as a "
                "ranked_genes artifact. In q01, every gene of the universe you do not list is scored as a predicted "
                "change of exactly 0 (no change); in q02, only the genes you list are ranked.")


def public_p04(sid: str, stem: str, parents, constructs, assignments: dict[str, dict[str, str]],
               asset_of: Callable[[str, str], dict[str, Any]], symbol_of: Callable[[str], str | None],
               partitions: Iterable[str] = ("dev", "test"), view: str = "baseline_profile",
               approved: dict[str, str] | None = None) -> list[TaskRecord]:
    """One episode per measured condition (P04 content does not depend on the split profile); ``meta['membership']``
    lists every (profile, partition) the condition belongs to. ``parents``: primary QC-passing arms with ``node``.
    ``approved`` (``HGNC.approved``) resolves the readthrough constituents, stored as symbols, to the HGNC IDs that
    ``meta['readthrough_ids']`` carries into the gold ``target`` mask (DR-055)."""
    from ..data.hgnc import readthrough_ids

    parts = set(partitions)
    out = []
    for r in parents.itertuples(index=False):
        rt = getattr(r, "readthrough_constituents", "")
        if approved is None and isinstance(rt, str) and rt:
            raise ValueError(f"{r.condition_id}: readthrough constituents {rt!r} need the HGNC approved map")
        member = {p: a[r.node] for p, a in sorted(assignments.items()) if a.get(r.node) in parts}
        if not member:
            continue
        mod = modality_of(r.intervention_key)
        asset = asset_of(r.context_key, r.control_group if isinstance(r.control_group, str) else "")
        inter = intervention_of(r, mod)
        eid = opaque("P04", r.condition_id, view)
        ep = {"schema_version": SCHEMA_VERSION, "episode_id": eid, "parent_episode_id": parent_id(r.node, view),
              "task_family": "P04", "track": "prediction", "information_regime": "closed",
              "context": public_context(r.context_key, mod), "interventions": [inter],
              "baseline_inputs": [{"handle": asset["handle"], "kind": "profile",
                                   "representation": "matched_control_pseudobulk_mean_log1p_tp10k",
                                   "effect_scale": "mean_log1p_tp10k", "gene_universe_sha256":
                                   asset["gene_universe_sha256"], "sha256": asset["sha256"],
                                   "n_cells": asset["n_cells"],
                                   "missingness": "genes outside the mapped HGNC universe are absent, not zero"}],
              "evidence": [gene_annotation_evidence([] if mod == "chemical" else inter["targets"], symbol_of)],
              "support_observations": [],
              "queries": [{"query_id": "q01", "condition_id": "i1", "readout": {"kind": "set", "id": "mapped_universe"},
                           "prediction_kind": "numeric_delta", "effect_scale": "mean_log1p_tp10k_delta",
                           "reference_frame": "matched_control"},
                          {"query_id": "q02", "condition_id": "i1", "readout": {"kind": "set", "id": "mapped_universe"},
                           "prediction_kind": "signed_rank", "effect_scale": "signed_rank",
                           "reference_frame": "matched_control"}],
              "output_contract": output_contract(), "prompt_version": PROMPT_VERSION, "question": P04_QUESTION}
        meta = {"family": "P04", "membership": member, "source_id": sid, "store": stem, "context_key": r.context_key,
                "condition_id": r.condition_id, "node": r.node, "view": view, "modality": mod,
                "cluster_id": "+".join(inter["targets"]), "asset": asset["handle"],
                "arm_kind": "combination" if is_combination(r.intervention_key) else "single",
                "target_ids": [] if mod == "chemical" else list(inter["targets"]),
                "readthrough_ids": readthrough_ids(getattr(r, "readthrough_constituents", ""), approved or {})}
        out.append(TaskRecord("P04", ep, None, meta))
    return out


def gold_p04_arrays(outcomes, condition_id: str, target_ids: list[str], policy: LabelPolicy,
                    c_ref: float = 3.0) -> dict[str, Any]:
    """Private vector gold for one condition from the stored outcomes (eligibility from the pooled control).
    ``target_ids``: the directly targeted genes AND their readthrough constituents (the P03 panel rule,
    data/labels.py), all excluded from the downstream metric."""
    import numpy as np

    i = outcomes.row[condition_id]
    delta = outcomes.delta[i].astype(np.float32)
    se = np.maximum(outcomes.se_raw[i], policy.variance_floor).astype(np.float32)
    elig = (outcomes.m0 >= policy.min_control_mean) & (outcomes.det0 >= policy.min_control_detection) & (outcomes.se_raw[i] > 0)
    tgt = np.isin(np.array(outcomes.hgnc_ids), target_ids)
    sign = np.zeros(len(delta), np.int8)
    sign[(delta - c_ref * se) > policy.equivalence_margin] = 1
    sign[(delta + c_ref * se) < -policy.equivalence_margin] = -1
    sign[~elig] = 0
    return {"genes": np.array(outcomes.hgnc_ids), "delta": delta, "se": se, "eligible": elig, "target": tgt,
            "affected_sign": sign}


P04_MIN_AFFECTED_FOR_RANK = 10  # q02 (signed ranking) needs at least this many affected eligible non-target genes


def p04_n_affected(arrays: dict[str, Any]) -> int:
    return int(((arrays["affected_sign"] != 0) & arrays["eligible"] & ~arrays["target"]).sum())


def gold_p04(rec: TaskRecord, arrays_sha256: str, policy: LabelPolicy, exposure: str, *,
             n_affected: int) -> dict[str, Any]:
    m = rec.meta
    prof, part = sorted(m["membership"].items())[0]
    q = {"eligible": True, "ineligibility_reason": None, "label_state": None,
         "categorical_label": f"vector_gold:{arrays_sha256}", "point_estimate": None, "interval": None,
         "accepted_alternatives": [], "cluster_id": m["cluster_id"], "experimental_units": [m["condition_id"]],
         "strata": {"source_id": m["source_id"], "context_key": m["context_key"], "modality": m["modality"],
                    "arm_kind": m.get("arm_kind", "single"), "exposure": exposure,
                    "membership": ";".join(f"{p}={v}" for p, v in sorted(m["membership"].items()))}}
    return {"schema_version": SCHEMA_VERSION, "episode_id": rec.episode_id, "truth_type": "measured_outcome",
            "inference_scope": policy.inference_scope, "label_policy_id": policy.name,
            "label_policy_sha256": policy.sha256(),
            "scorer": {"family": "P04", "version": SCORER_VERSION,
                       "config": {"gold_profile_sha256": arrays_sha256, "c_ref": 3.0, "n_affected": n_affected,
                                  "min_affected_for_rank": P04_MIN_AFFECTED_FOR_RANK}},
            "queries": [{**q, "query_id": "q01", "eligible_metrics": ["mae", "rmse", "pearson", "spearman"]},
                        {**q, "query_id": "q02",
                         "eligible_metrics": ["normalized_signed_precision_at_50", "signed_precision_at_k",
                                              "signed_recall_at_k"],
                         **({} if n_affected >= P04_MIN_AFFECTED_FOR_RANK else {
                             "eligible": False, "categorical_label": None,
                             "ineligibility_reason": f"fewer than {P04_MIN_AFFECTED_FOR_RANK} affected genes "
                                                     f"({n_affected}; |delta| beyond c_ref*se and the margin)"})}],
            "mechanism_reference": None,
            "provenance": {"source_ids": [m["source_id"]], "lineage_component_ids": [m["node"]],
                           "split_profile": prof, "partition": part,
                           "parent_episode_id": rec.episode["parent_episode_id"]}}


P05_QUESTION = ("For each queried gene program, predict how the program's activity changes under the intervention "
                "relative to the matched control cells of the same context. A cell's program activity is the mean, over "
                "the program's member genes listed in the evidence, of (log1p(counts per 10,000) minus the gene's "
                "control mean) divided by the gene's control standard deviation, where this standardizing mean and "
                "standard deviation are fixed per context from ALL of its control cells; the program effect is the "
                "treated cells' mean activity minus the matched control cells' mean activity (scale "
                "program_activation, control-SD units). Answer up (increase larger than the margin), down (decrease "
                "larger than the margin) or equivalent_mean (the true change lies within plus or minus the margin), "
                "with a probability for each class; you may add predicted_effect on the same scale. This measures "
                "program ACTIVATION (mean standardized expression), not pathway enrichment.")
PROGRAM_SOURCES = {"msigdb_hallmark": "MSigDB Hallmark v2025.1 (CC BY 4.0), locked GMT",
                   "reactome": "Reactome pathways GMT (locked), pinned leaf subset"}


def program_evidence(names: list[str], members: dict[str, list[str]], symbol_of: Callable[[str], str | None],
                     titles: dict[str, str | None]) -> list[dict[str, Any]]:
    out = []
    for k, n in enumerate(names):
        syms = sorted(symbol_of(h) or h for h in members[n])
        title = f" ({titles[n]})" if titles.get(n) else ""
        out.append({"evidence_id": f"prog{k + 1:02d}", "kind": "pathway_membership",
                    "source": "frozen external gene set; members restricted to the measured gene universe",
                    "text": f"Program {n}{title}: {len(syms)} measured member genes: " + ", ".join(syms) + "."})
    return out


# DR-045 (T-M04, spec §3.2 "further reduced if a model's native context budget requires it"): P05 shards hold at most
# 7 programs. Each queried program adds its membership evidence and a 60-member control row, up to 2,126 prompt tokens
# (Mistral tokenizer; 1,940 Qwen3). The worst case over every context (overhead + the 7 most expensive programs) plus
# the composite tool block (<= 1,310 tokens) fits the smallest text-system budget, Qwen3 thinking:
# 32,768 - 16,384 = 16,384 tokens. At 8 the bound is 16,529, which does not fit. The scheme tag is part of the episode
# id, so a re-sharded episode never reuses an id with different content.
P05_PROGRAMS_PER_SHARD = 7
P05_SHARD_SCHEME = f"k{P05_PROGRAMS_PER_SHARD}"


def public_p05(sid: str, stem: str, parents, assignments: dict[str, dict[str, str]],
               asset_of: Callable[[str, str], dict[str, Any]], prog_of: Callable[[str], dict[str, Any]],
               symbol_of: Callable[[str], str | None], partitions: Iterable[str] = ("dev", "test"),
               view: str = "baseline_profile") -> list[TaskRecord]:
    """One parent per measured condition (profile-independent, membership in meta like P04); every program of the
    context's frozen definition is queried, in balanced outcome-blind shards of <= ``P05_PROGRAMS_PER_SHARD``
    (DR-045). ``prog_of(context_key)`` is
    the PUBLIC control-only program asset record (members, eps_prog, handle)."""
    parts = set(partitions)
    out = []
    for r in parents.itertuples(index=False):
        member = {p: a[r.node] for p, a in sorted(assignments.items()) if a.get(r.node) in parts}
        if not member:
            continue
        mod = modality_of(r.intervention_key)
        asset = asset_of(r.context_key, r.control_group if isinstance(r.control_group, str) else "")
        pa = prog_of(r.context_key)
        inter = intervention_of(r, mod)
        names = sorted(pa["programs"])
        pid = parent_id(r.node, view)
        shards = balanced_shards(names, key=lambda x: x, salt=f"P05/{r.condition_id}", max_n=P05_PROGRAMS_PER_SHARD)
        for si, sn in enumerate(shards):
            eid = opaque("P05", r.condition_id, view, P05_SHARD_SCHEME, si)
            queries = [{"query_id": f"q{k + 1:02d}", "condition_id": "i1", "readout": {"kind": "program", "id": n},
                        "prediction_kind": "direction3", "classes": ["up", "down", "equivalent_mean"],
                        "effect_scale": "program_activation", "reference_frame": "matched_control",
                        "equivalence_margin": round(float(pa["eps"]["eps_prog"]), 6)} for k, n in enumerate(sn)]
            base = [{"handle": asset["handle"], "kind": "profile",
                     "representation": "matched_control_pseudobulk_mean_log1p_tp10k", "effect_scale": "mean_log1p_tp10k",
                     "gene_universe_sha256": asset["gene_universe_sha256"], "sha256": asset["sha256"],
                     "n_cells": asset["n_cells"],
                     "missingness": "genes outside the mapped HGNC universe are absent, not zero"}] \
                if view == "baseline_profile" else []
            base.append({"handle": pa["handle"], "kind": "program_definition",
                         "representation": "program_members_and_control_standardizer", "effect_scale":
                         "program_activation", "gene_universe_sha256": pa["gene_universe_sha256"],
                         "sha256": pa["sha256"], "n_cells": pa["n_control_cells"],
                         "missingness": "members outside the mapped universe are excluded from the program"})
            ev = [gene_annotation_evidence([] if mod == "chemical" else inter["targets"], symbol_of)]
            ev += program_evidence(list(sn), pa["members"], symbol_of,
                                   {n: pa["programs"][n].get("title") for n in sn})
            ep = {"schema_version": SCHEMA_VERSION, "episode_id": eid, "parent_episode_id": pid, "task_family": "P05",
                  "track": "prediction", "information_regime": "closed", "context": public_context(r.context_key, mod),
                  "interventions": [inter], "baseline_inputs": base, "evidence": ev, "support_observations": [],
                  "queries": queries, "output_contract": output_contract(), "prompt_version": PROMPT_VERSION,
                  "question": P05_QUESTION}
            meta = {"family": "P05", "membership": member, "source_id": sid, "store": stem,
                    "arm_kind": "combination" if is_combination(r.intervention_key) else "single",
                    "context_key": r.context_key, "condition_id": r.condition_id, "node": r.node, "view": view,
                    "shard": si, "n_shards": len(shards), "shard_scheme": P05_SHARD_SCHEME, "modality": mod,
                    "query_programs": {q["query_id"]: q["readout"]["id"] for q in queries},
                    "program_sources": {n: pa["programs"][n]["source"] for n in sn},
                    "program_sizes": {n: pa["programs"][n]["n_members"] for n in sn},
                    "cluster_id": "+".join(inter["targets"]), "asset": asset["handle"], "program_asset": pa["handle"]}
            out.append(TaskRecord("P05", ep, None, meta))
    return out


def gold_p05(rec: TaskRecord, labels_by_key: dict[tuple[str, str], dict[str, Any]], policy: LabelPolicy,
             exposure: str, label_col: str = "label_x100") -> dict[str, Any]:
    """Private gold from program labels {(condition_id, program): row}; margin multiplier columns x050/x100/x200."""
    m = rec.meta
    prof, part = sorted(m["membership"].items())[0]
    qs = []
    for qid, prog in m["query_programs"].items():
        row = labels_by_key[(m["condition_id"], prog)]
        lab = row[label_col] if row["eligible"] else "ineligible"
        determinate = lab in ("up", "down", "equivalent_mean")
        reason = None if determinate else ("unresolved_interval" if lab == "unresolved" else "zero_information")
        qs.append({"query_id": qid, "eligible": determinate, "ineligibility_reason": reason,
                   "label_state": lab if determinate else ("unresolved" if lab == "unresolved" else None),
                   "categorical_label": None, "point_estimate": float(row["delta"]),
                   "interval": (float(row["lower"]), float(row["upper"])) if row["eligible"] else None,
                   "eligible_metrics": ["direction3", "program_effect_abs_error"] if determinate else [],
                   "accepted_alternatives": [], "cluster_id": m["cluster_id"],
                   "experimental_units": [m["condition_id"]],
                   "strata": {"source_id": m["source_id"], "context_key": m["context_key"], "modality": m["modality"],
                              "program_source": m["program_sources"][prog],
                              "program_size": str(m["program_sizes"][prog]), "exposure": exposure,
                              "arm_kind": m.get("arm_kind", "single"),
                              "membership": ";".join(f"{p}={v}" for p, v in sorted(m["membership"].items()))}})
    return {"schema_version": SCHEMA_VERSION, "episode_id": rec.episode_id, "truth_type": "measured_outcome",
            "inference_scope": policy.inference_scope, "label_policy_id": policy.name,
            "label_policy_sha256": policy.sha256(),
            "scorer": {"family": "P05", "version": SCORER_VERSION, "config": {"label_column": label_col}},
            "queries": qs, "mechanism_reference": None,
            "provenance": {"source_ids": [m["source_id"]], "lineage_component_ids": [m["node"]],
                           "split_profile": prof, "partition": part,
                           "parent_episode_id": rec.episode["parent_episode_id"]}}
