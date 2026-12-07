"""I01 — legacy gene-set interpretation on D01 PerturbQA GSE groups @df2fe3a (spec §7 I01, §14.2; plan D2/D4).

Inventory (T-D01 extension): ``k562_pert-gse.json`` (64 groups, 52 annotated) and ``k562_gene-gse.json`` (38 groups,
25 annotated); upstream ``load_gse(skip_empty=True)`` keeps the 77 annotated groups. Both files are hash-checked
against ``locks/sources.lock.json`` and the annotated counts are asserted; any mismatch is a hard stop (exit 3).

Information boundary
* The GSE files live under a private root (they carry the annotations = gold). A PRIVATE step (``i01_index``) writes a
  label-free member index to ``derived/panels/<v>/I01/members.jsonl`` (group key, kind, members in source order, HGNC
  mapping). The PUBLIC builder reads only that index under the private-read guard.
* Public episode: the member genes (HGNC IDs where they map; unmapped symbols kept verbatim and counted) and the
  documented grouping basis of the two upstream files. The annotation never appears in public bytes.

Output contract: one ``free_explanation`` query. ``label`` = a short process/function summary (<= SUMMARY_MAX_WORDS),
``rationale`` = membership-grounded explanation (<= RATIONALE_MAX_WORDS, required), optional claims (<= 5).

Scoring (deterministic part only): the upstream compatibility metric ROUGE-1 recall of the summary against the
annotation (``scoring.metrics.rouge1_recall_perturbqa``; parity fixture vs torchmetrics). BERTScore (biobert) is not
computed in the verifier. The rubric (correct process, unsupported specificity, membership-grounded explanation) is
``pending_judge`` (DR-001); a missing/over-cap/unparseable explanation is a contract failure scored 0 and is never
sent to a judge. All groups are partition ``test`` of profile G00 and development-exposed (whole D01, plan D2); the
annotations are public since the PerturbQA release, so every system is at least ``exposure_possible``.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Callable

from ..schemas.base import SCHEMA_VERSION
from .common import PROMPT_VERSION, TaskRecord, gene_annotation_evidence, opaque, output_contract, parent_id
from ..scoring.episode_scorer import SCORER_VERSION

GSE_FILES = {"pert": "k562_pert-gse.json", "gene": "k562_gene-gse.json"}
EXPECTED_ANNOTATED = {"pert": 52, "gene": 25}
EXPECTED_TOTAL = {"pert": 64, "gene": 38}
SUMMARY_MAX_WORDS = 32
RATIONALE_MAX_WORDS = 200
MAX_CLAIMS = 5
EXPOSURE = "development_exposed:source_aggregate"
SCORER_CONFIG = {
    "summary_max_words": SUMMARY_MAX_WORDS, "rationale_max_words": RATIONALE_MAX_WORDS,
    "compatibility_metric": "rouge1_recall_perturbqa@df2fe3a (torchmetrics ROUGEScore defaults, float32)",
    "bert_score": "not_computed_in_verifier: needs dmis-lab/biobert-base-cased-v1.2 weights",
    "rubric": "pending_judge (correct_process, unsupported_specificity, membership_grounding; DR-001)",
}
BASIS = {
    "pert": ("CRISPRi knockdown of each listed gene in K562 cells (genome-wide Perturb-seq) produced similar "
             "transcriptional responses, so the PerturbQA authors grouped these perturbations into one cluster."),
    "gene": ("the listed genes responded similarly across the genome-wide CRISPRi knockdowns in K562 cells "
             "(Perturb-seq), so the PerturbQA authors grouped these downstream genes into one cluster."),
}


class InventoryMismatch(RuntimeError):
    """Hard stop: the pinned GSE inventory or its locked checksum does not match."""


def _sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def load_groups(datasets_dir: Path, locked_sha256: dict[str, str]) -> dict[str, list[dict[str, Any]]]:
    """Verify both GSE files against the lock and the annotated inventory; return the raw groups per kind."""
    out = {}
    problems = []
    for kind, fname in GSE_FILES.items():
        p = datasets_dir / fname
        got = _sha256(p)
        if got != locked_sha256.get(fname):
            problems.append(f"{fname}: sha256 {got} != locked {locked_sha256.get(fname)}")
        groups = json.loads(p.read_text())
        n_ann = sum(1 for g in groups if g.get("label"))
        if len(groups) != EXPECTED_TOTAL[kind] or n_ann != EXPECTED_ANNOTATED[kind]:
            problems.append(f"{fname}: {len(groups)} groups / {n_ann} annotated, expected "
                            f"{EXPECTED_TOTAL[kind]} / {EXPECTED_ANNOTATED[kind]}")
        for g in groups:
            if set(g) != {"genes", "label"} or not isinstance(g["genes"], list) or not g["genes"]:
                problems.append(f"{fname}: unexpected group record keys {sorted(g)}")
                break
        out[kind] = groups
    if problems:
        raise InventoryMismatch("; ".join(problems))
    return out


def group_key(kind: str, file_index: int) -> str:
    return f"{kind}:{file_index:03d}"


def member_index(groups: dict[str, list[dict[str, Any]]], resolve: Callable[[str], str | None]) -> list[dict]:
    """Label-free index rows (annotated groups only, as upstream ``skip_empty=True``)."""
    rows = []
    for kind in ("pert", "gene"):
        for i, g in enumerate(groups[kind]):
            if not g.get("label"):
                continue
            syms = [str(s) for s in g["genes"]]
            rows.append({"group_key": group_key(kind, i), "kind": kind, "file_index": i, "members": syms,
                         "members_hgnc": [resolve(s) for s in syms], "n_members": len(syms),
                         "n_unmapped": sum(1 for s in syms if resolve(s) is None),
                         "n_duplicate_members": len(syms) - len(set(syms))})
    return rows


def labels_by_key(groups: dict[str, list[dict[str, Any]]]) -> dict[str, str]:
    return {group_key(k, i): str(g["label"]) for k in ("pert", "gene") for i, g in enumerate(groups[k]) if g.get("label")}


def public_i01(row: dict[str, Any], symbol_of: Callable[[str], str | None]) -> TaskRecord:
    kind, key = row["kind"], row["group_key"]
    digest = hashlib.sha256(json.dumps(row["members"]).encode()).hexdigest()[:16]
    eid = opaque("I01", key, digest)
    ids = [h for h in row["members_hgnc"] if h]
    members = "; ".join(f"{s} [{h}]" if h else f"{s} [no HGNC match; symbol as published]"
                        for s, h in zip(row["members"], row["members_hgnc"]))
    ev = [gene_annotation_evidence(ids, symbol_of),
          {"evidence_id": "members", "kind": "measured_support",
           "source": "PerturbQA k562 GSE groups @df2fe3a (member lists only)",
           "text": f"Gene set S1 ({row['n_members']} genes, in published order): {members}."}]
    question = (f"Gene set S1 lists genes for which {BASIS[kind]} What biological process, pathway, molecular "
                f"complex or function best summarizes S1? Put a concise summary of at most {SUMMARY_MAX_WORDS} words "
                f"in the answer's \"label\" and explain, in at most {RATIONALE_MAX_WORDS} words in \"rationale\", "
                f"which specific members support it; say so when members do not fit.")
    ep = {"schema_version": SCHEMA_VERSION, "episode_id": eid, "parent_episode_id": parent_id(f"I01|{key}", "members"),
          "task_family": "I01", "track": "interpretation", "information_regime": "closed",
          "context": {"species": "human", "cell_line": "K562",
                      "protocol": "CRISPR interference (dCas9-KRAB) genome-wide Perturb-seq; groups as published"},
          "interventions": [], "baseline_inputs": [], "evidence": ev, "support_observations": [],
          "queries": [{"query_id": "q01", "condition_id": "baseline", "readout": {"kind": "set", "id": "S1"},
                       "prediction_kind": "free_explanation", "effect_scale": "categorical",
                       "reference_frame": "not_applicable"}],
          "output_contract": output_contract(max_claims=MAX_CLAIMS, claims_required=False,
                                             rationale_max_words=RATIONALE_MAX_WORDS),
          "prompt_version": PROMPT_VERSION, "question": question}
    meta = {"family": "I01", "profile": "G00", "partition": "test", "view": "members", "group_key": key,
            "kind": kind, "n_members": row["n_members"], "n_unmapped": row["n_unmapped"],
            "cluster_id": f"I01:{key}", "exposure": EXPOSURE}
    return TaskRecord("I01", ep, None, meta)


def gold_i01(rec: TaskRecord, annotation: str) -> dict[str, Any]:
    m = rec.meta
    q = {"query_id": "q01", "eligible": True, "ineligibility_reason": None, "label_state": None,
         "categorical_label": annotation, "point_estimate": None, "interval": None,
         "eligible_metrics": ["rouge1_recall_perturbqa", "llm_rubric_pending"], "accepted_alternatives": [],
         "cluster_id": m["cluster_id"], "experimental_units": [m["group_key"]],
         "strata": {"kind": m["kind"], "partition": m["partition"], "n_members": str(m["n_members"]),
                    "n_unmapped": str(m["n_unmapped"]), "exposure": m["exposure"],
                    "public_release_exposure": "exposure_possible:perturbqa_public_release"}}
    return {"schema_version": SCHEMA_VERSION, "episode_id": rec.episode_id, "truth_type": "curated_annotation",
            "inference_scope": "conditional_screen", "label_policy_id": "perturbqa_gse_df2fe3a",
            "label_policy_sha256": hashlib.sha256(b"perturbqa@df2fe3a:gse:skip_empty=True").hexdigest(),
            "scorer": {"family": "I01", "version": SCORER_VERSION, "config": dict(SCORER_CONFIG)},
            "queries": [q], "mechanism_reference": None,
            "provenance": {"source_ids": ["D01"], "lineage_component_ids": [f"D01:gse:{m['group_key']}"],
                           "split_profile": "G00", "partition": "test",
                           "parent_episode_id": rec.episode["parent_episode_id"]}}
