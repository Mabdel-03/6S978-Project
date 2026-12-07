"""Legacy PerturbQA families P01 (DE) and P02 (direction, conditional on DE) on D01 @df2fe3a (spec §5.3, §7;
plan B1-B7, profile G00).

* Test episodes are the official test rows, sharded per (subset, kind, perturbation) into <= 32 queries
  (``importers.perturbqa.shard_plan``): 4,467 DE + 1,496 direction shards (T-D01). Within a perturbation the rows are
  first put in a salted-hash order of their legacy row ID (``query_order``; DR-029): upstream source order carries
  label signal (DE prevalence 0.184 in the first 8 positions of a shard vs 0.144 in the middle), so a model's
  position bias would otherwise read on the label. Shard counts and episode IDs do not depend on the order.
* A legacy DEV set is carved from TRAIN (B3): 10% of each subset's training perturbations by salted hash, grouped by
  perturbation; their training rows form dev episodes. These perturbations must then be excluded from any
  retrieval/fit support when evaluating on dev (``dev_perts``).
* Views: ``metadata_only`` (the legacy prompt: cell line, perturbation, readout) and ``baseline_profile`` (adds the
  matched-control pseudobulk of the B7-verified source screen; K562 and K562-Set join GWPS).
* Readouts: gene rows resolve to HGNC IDs when possible (else ``symbol:<SYM>``); K562-Set readouts are the legacy
  cluster names (``kind: set``). Cluster membership and GSE files are NOT supplied (D4: lineage-derived).
* Gold labels: DE 1 -> de, 0 -> not_de; direction 1 -> up, 0 -> down (B7-verified encoding).
* Exposure: the whole legacy test set is development-exposed (T-L10); per-target levels come from the inventory.
"""

from __future__ import annotations

import hashlib
from typing import Any, Callable

from ..schemas.base import SCHEMA_VERSION
from .common import PROMPT_VERSION, TaskRecord, gene_annotation_evidence, opaque, output_contract, parent_id
from ..scoring.episode_scorer import SCORER_VERSION

LEGACY_STORE = {"k562": ("D02", "K562_gwps_raw_singlecell_01"), "k562_set": ("D02", "K562_gwps_raw_singlecell_01"),
                "rpe1": ("D02", "rpe1_raw_singlecell_01"), "hepg2": ("D03", "GSE264667_hepg2_raw_singlecell_01"),
                "jurkat": ("D03", "GSE264667_jurkat_raw_singlecell_01")}
CELL_LINE = {"k562": "K562", "k562_set": "K562", "rpe1": "RPE1", "hepg2": "HepG2", "jurkat": "Jurkat"}
DEV_SALT = "perturb-eval/v0.1.0/G00/legacy-dev"
ORDER_SALT = "perturb-eval/v0.1.0/G00/legacy-query-order"
DEV_FRACTION = 0.10
LEGACY_Q = {
    "de": ("Knockdown of {p} by CRISPR interference in {c} cells: for each query readout, is it differentially "
           "expressed relative to non-targeting control cells (de) or not (not_de)? Give a probability for each class."),
    "dir": ("Knockdown of {p} by CRISPR interference in {c} cells: each query readout is differentially expressed. "
            "Does its expression go up or down relative to non-targeting control cells? Give a probability for each "
            "class."),
}


def query_order(rows) -> list:
    """Outcome-blind query order: salted hash of each row's legacy ID (subset, kind, source line), never its label."""
    return sorted(rows, key=lambda r: hashlib.sha256(f"{ORDER_SALT}\x1f{r.legacy_id}".encode()).hexdigest())


def dev_perts(rows, subset: str) -> set[str]:
    """B3: 10% of the subset's TRAIN perturbations by salted hash (frozen; grouped by perturbation)."""
    tr = sorted({r.pert for r in rows if r.split == "train"})
    keyed = sorted(tr, key=lambda p: hashlib.sha256(f"{DEV_SALT}\x1f{subset}\x1f{p}".encode()).hexdigest())
    return set(keyed[:max(1, round(DEV_FRACTION * len(tr)))])


def dev_union_by_cell(rows_by_subset_kind: dict[tuple[str, str], list]) -> dict[str, set[str]]:
    """Cell line -> perturbation symbols carved to dev in ANY (subset, kind) file of that cell line.

    The carve is per file (B3): ``dev_perts`` ranks one file's training perturbations, so P01 (de) and P02 (dir) dev
    sets differ, and K562 / K562-Set differ too. A perturbation that is P01-dev but P02-train has direction rows that
    mark DE-positive genes of a P01 dev item. Every legacy fit, retrieval index or calibration must therefore drop the
    training rows of this union from EVERY file of the cell line (``legacy_fit_rows``); ``training.select`` applies
    the same union to the adapted-C2S G00 data. Episodes keep their per-file carve (frozen G6 pilot plans)."""
    out: dict[str, set[str]] = {}
    for (subset, _kind), rs in sorted(rows_by_subset_kind.items()):
        out.setdefault(CELL_LINE[subset], set()).update(dev_perts(rs, subset))
    return out


def legacy_fit_rows(rows_by_subset_kind: dict[tuple[str, str], list]) -> dict[tuple[str, str], list]:
    """TRAIN rows usable by any legacy fit: train split, minus every dev-union perturbation of the cell line."""
    excl = dev_union_by_cell(rows_by_subset_kind)
    return {k: [r for r in rs if r.split == "train" and r.pert not in excl[CELL_LINE[k[0]]]]
            for k, rs in rows_by_subset_kind.items()}


def dev_shard_plan(rows, subset: str, max_n: int = 32) -> list[dict[str, Any]]:
    from collections import defaultdict

    dp = dev_perts(rows, subset)
    by: dict[str, list] = defaultdict(list)
    for r in rows:
        if r.split == "train" and r.pert in dp:
            by[r.pert].append(r)
    out = []
    for pert in sorted(by):
        rs = by[pert]
        n = -(-len(rs) // max_n)
        for k in range(n):
            part = rs[k * max_n:(k + 1) * max_n]
            out.append({"subset": subset, "kind": rs[0].kind, "pert": pert, "shard_index": k, "n_shards": n,
                        "legacy_ids": [x.legacy_id for x in part]})
    return out


CALIB_SALT = "pe-legacy-calibration-v1"
CALIB_PERTS_PER_CELL = 48
CALIB_TASK_SUFFIX = "-calib"


def calib_perts(rows_by_subset_kind: dict[tuple[str, str], list], n: int = CALIB_PERTS_PER_CELL) -> dict[str, set[str]]:
    """Cell line -> the TRAIN perturbations used to fit profile-model calibrators (plan B5): drawn only from
    ``legacy_fit_rows`` (train split minus the cell line's dev union), never a test target in any file of the cell
    line (B1), ``n`` per cell line by salted hash of the
    perturbation symbol. Keyed by CELL LINE, not file, so the P01 (de) and P02 (dir) files and K562 / K562-Set share
    perturbations and one native profile serves all of them. Outcome-blind: labels are never read."""
    fit = legacy_fit_rows(rows_by_subset_kind)
    # B1: K562 and K562-Set split inconsistently, so a perturbation can be TRAIN in one file and a TEST target in the
    # other. A calibration perturbation must be train in EVERY file of its cell line.
    test_any: dict[str, set[str]] = {}
    for (subset, _kind), rs in rows_by_subset_kind.items():
        test_any.setdefault(CELL_LINE[subset], set()).update(r.pert for r in rs if r.split == "test")
    by_cell: dict[str, set[str]] = {}
    for (subset, _kind), rs in fit.items():
        by_cell.setdefault(CELL_LINE[subset], set()).update(r.pert for r in rs
                                                             if r.pert not in test_any.get(CELL_LINE[subset], set()))
    out = {}
    for cell, perts in sorted(by_cell.items()):
        keyed = sorted(perts, key=lambda p_: hashlib.sha256(f"{CALIB_SALT}\x1f{cell}\x1f{p_}".encode()).hexdigest())
        out[cell] = set(keyed[:n])
    return out


def calib_shard_plan(rows, subset: str, chosen: set[str], max_n: int = 32) -> list[dict[str, Any]]:
    """Shards (<= max_n queries, the frozen order of ``rows``) of the chosen TRAIN perturbations of one file."""
    from collections import defaultdict

    by: dict[str, list] = defaultdict(list)
    for r in rows:
        if r.split == "train" and r.pert in chosen:
            by[r.pert].append(r)
    out = []
    for pert in sorted(by):
        rs = by[pert]
        n = -(-len(rs) // max_n)
        for k in range(n):
            part = rs[k * max_n:(k + 1) * max_n]
            out.append({"subset": subset, "kind": rs[0].kind, "pert": pert, "shard_index": k, "n_shards": n,
                        "legacy_ids": [x.legacy_id for x in part]})
    return out


def _readout(subset: str, gene: str, resolve: Callable[[str], str | None]) -> dict[str, str]:
    if subset == "k562_set":
        return {"kind": "set", "id": gene}
    h = resolve(gene)
    return {"kind": "gene", "id": h if h else f"symbol:{gene}"}


def legacy_episode(shard: dict[str, Any], rows_by_id: dict[str, Any], partition: str, view: str,
                   resolve: Callable[[str], str | None], symbol_of: Callable[[str], str | None],
                   asset: dict[str, Any] | None) -> TaskRecord:
    sub, kind, pert = shard["subset"], shard["kind"], shard["pert"]
    fam = "P01" if kind == "de" else "P02"
    rows = [rows_by_id[i] for i in shard["legacy_ids"]]
    ph = resolve(pert)
    target = ph if ph else f"symbol:{pert}"
    queries = []
    for k, r in enumerate(rows):
        q = {"query_id": f"q{k + 1:02d}", "condition_id": "i1", "readout": _readout(sub, r.gene, resolve),
             "reference_frame": "matched_control"}
        if kind == "de":
            q.update(prediction_kind="binary_de", classes=["de", "not_de"], effect_scale="legacy_perturbqa_de")
        else:
            q.update(prediction_kind="binary_direction", classes=["up", "down"],
                     effect_scale="legacy_perturbqa_direction")
        queries.append(q)
    ids = [target] + [q["readout"]["id"] for q in queries if q["readout"]["kind"] == "gene"]
    eid = opaque(fam, sub, pert, partition, view, shard["shard_index"])
    ep = {"schema_version": SCHEMA_VERSION, "episode_id": eid,
          "parent_episode_id": parent_id(f"{fam}|{sub}|{pert}|{partition}", view), "task_family": fam,
          "track": "prediction", "information_regime": "closed",
          "context": {"species": "human", "cell_line": CELL_LINE[sub],
                      "protocol": "CRISPR interference (dCas9-KRAB) single-cell Perturb-seq"},
          "interventions": [{"intervention_id": "i1", "kind": "crispri", "targets": [target]}],
          "baseline_inputs": [] if view == "metadata_only" or asset is None else [
              {"handle": asset["handle"], "kind": "profile",
               "representation": "matched_control_pseudobulk_mean_log1p_tp10k", "effect_scale": "mean_log1p_tp10k",
               "gene_universe_sha256": asset["gene_universe_sha256"], "sha256": asset["sha256"],
               "n_cells": asset["n_cells"], "missingness": "genes outside the mapped HGNC universe are absent, not zero"}],
          "evidence": [gene_annotation_evidence([i for i in ids if i.startswith("HGNC:")], symbol_of)],
          "support_observations": [], "queries": queries, "output_contract": output_contract(),
          "prompt_version": PROMPT_VERSION,
          "question": LEGACY_Q[kind].format(p=symbol_of(ph) if ph else pert, c=CELL_LINE[sub])}
    meta = {"family": fam, "profile": "G00", "partition": partition, "view": view, "subset": sub, "kind": kind,
            "pert": pert, "pert_hgnc": ph, "legacy_ids": shard["legacy_ids"], "shard": shard["shard_index"],
            "n_shards": shard["n_shards"], "cluster_id": f"{sub}:{pert}",
            "query_rows": {q["query_id"]: lid for q, lid in zip(queries, shard["legacy_ids"])}}
    return TaskRecord(fam, ep, None, meta)


def gold_legacy(rec: TaskRecord, rows_by_id: dict[str, Any], exposure: str) -> dict[str, Any]:
    m = rec.meta
    qs = []
    for qid, lid in m["query_rows"].items():
        r = rows_by_id[lid]
        lab = ({"1": "de", "0": "not_de"} if m["kind"] == "de" else {"1": "up", "0": "down"})[r.label]
        qs.append({"query_id": qid, "eligible": True, "ineligibility_reason": None, "label_state": None,
                   "categorical_label": lab, "point_estimate": None, "interval": None,
                   "eligible_metrics": ["auc_per_gene", "accuracy"], "accepted_alternatives": [],
                   "cluster_id": m["cluster_id"], "experimental_units": [lid],
                   "strata": {"subset": m["subset"], "kind": m["kind"], "partition": m["partition"],
                              "view": m["view"], "gene": r.gene, "pert": m["pert"], "exposure": exposure}})
    return {"schema_version": SCHEMA_VERSION, "episode_id": rec.episode_id, "truth_type": "measured_outcome",
            "inference_scope": "conditional_screen", "label_policy_id": "perturbqa_df2fe3a",
            "label_policy_sha256": hashlib.sha256(b"perturbqa@df2fe3a:de=1->de;dir=1->up").hexdigest(),
            "scorer": {"family": m["family"], "version": SCORER_VERSION,
                       "config": {"missing_probability_fill": 0.5, "auc": "auc_per_gene_midranks"}},
            "queries": qs, "mechanism_reference": None,
            "provenance": {"source_ids": ["D01"], "lineage_component_ids": [f"D01:{m['subset']}:{m['pert']}"],
                           "split_profile": "G00", "partition": m["partition"],
                           "parent_episode_id": rec.episode["parent_episode_id"]}}
