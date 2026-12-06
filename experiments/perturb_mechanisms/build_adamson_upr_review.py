"""Build a small UPR-branch mechanism evaluation from Adamson et al. Perturb-seq.

The processed study has seven UPR-sensor CRISPRi combinations. Each signature is a
descriptive pseudobulk contrast against the study's non-targeting DMSO controls; it
is not an independently replicated differential-expression analysis.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path

import h5py
import numpy as np
from scipy import sparse


EXPECTED_SHA256 = "6c6eca0f53f8887b86597e2a4ff512ff2b2d3d9c78ee7deec9a6e7d6ae859d01"
SOURCE_URL = "https://scverse-exampledata.s3.eu-west-1.amazonaws.com/pertpy/adamson_2016_upr_epistasis.h5ad"
PAPER_URL = "https://pmc.ncbi.nlm.nih.gov/articles/PMC5315571/"
GEO_URL = "https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE90546"
PERTURBATIONS = {
    "ATF6_only_pMJ145": "ATF6 only",
    "IRE1_only_pMJ148": "IRE1α only",
    "PERK_only_pMJ146": "PERK only",
    "ATF6_IRE1_pMJ152": "ATF6 + IRE1α",
    "ATF6_PERK_pMJ150": "ATF6 + PERK",
    "PERK_IRE1_pMJ154": "PERK + IRE1α",
    "ATF6_PERK_IRE1_pMJ158": "ATF6 + PERK + IRE1α",
}
CONTROLS = {"3x_neg_ctrl_pMJ144-1", "3x_neg_ctrl_pMJ144-2"}
SENSORS = {"ATF6", "ERN1", "EIF2AK3"}
LETTERS = "ABCDEFG"
TOP_N = 12


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def decode_obs_column(group: h5py.Group, name: str) -> np.ndarray:
    value = group[name]
    if isinstance(value, h5py.Group) and "categories" in value and "codes" in value:
        categories = value["categories"].asstr()[:]
        codes = value["codes"][:]
        return categories[codes]
    return value.asstr()[:]


def load_matrix(path: Path):
    with h5py.File(path, "r") as handle:
        node = handle["X"]
        shape = tuple(int(value) for value in node.attrs["shape"])
        if node.attrs.get("encoding-type", "") == "csc_matrix":
            matrix = sparse.csc_matrix(
                (node["data"][:], node["indices"][:], node["indptr"][:]), shape=shape
            ).tocsr()
        else:
            matrix = sparse.csr_matrix(
                (node["data"][:], node["indices"][:], node["indptr"][:]), shape=shape
            )
        obs = handle["obs"]
        perturbations = decode_obs_column(obs, "perturbation")
        genes = handle["var/gene_symbol"].asstr()[:]
    return matrix, perturbations, genes


def normalized_means(matrix, groups: np.ndarray, wanted: set[str], indices: np.ndarray):
    totals = np.asarray(matrix.sum(axis=1)).ravel()
    norm = matrix.multiply((10_000.0 / np.maximum(totals, 1.0))[:, None]).tocsr()
    group_means = {}
    group_counts = {}
    for label in sorted(wanted):
        rows = np.flatnonzero(groups == label)
        if len(rows) < 100:
            raise ValueError(f"Too few cells for {label}: {len(rows)}")
        group_means[label] = np.asarray(norm[rows][:, indices].mean(axis=0)).ravel()
        group_counts[label] = int(len(rows))
    return group_means, group_counts


def ranked_signature(target_mean: np.ndarray, control_mean: np.ndarray, genes: list[str]):
    # Pseudocount is in counts per 10,000 cells. This is a descriptive ranking only.
    log2_fc = np.log2((target_mean + 0.25) / (control_mean + 0.25))
    expressed = np.maximum(target_mean, control_mean) >= 1.0
    ranked = [(float(log2_fc[i]), genes[i]) for i in range(len(genes)) if expressed[i]]
    up = sorted((row for row in ranked if row[0] > 0), key=lambda row: (-row[0], row[1]))
    down = sorted((row for row in ranked if row[0] < 0), key=lambda row: (row[0], row[1]))
    if len(up) < TOP_N or len(down) < TOP_N:
        raise ValueError(f"Only {len(up)} up and {len(down)} down genes pass the expression filter")
    return [gene for _, gene in up[:TOP_N]], [gene for _, gene in down[:TOP_N]], log2_fc


def build(source: Path, out: Path, seed: int = 0) -> None:
    actual_sha = sha256(source)
    if actual_sha != EXPECTED_SHA256:
        raise ValueError(f"Source checksum mismatch: {actual_sha}")

    matrix, perturbation, raw_genes = load_matrix(source)
    present = set(perturbation)
    missing = (set(PERTURBATIONS) | CONTROLS) - present
    if missing:
        raise ValueError(f"Missing expected perturbation groups: {sorted(missing)}")

    # Keep one matrix column per nonempty, distinct gene symbol. Remove the three
    # perturbed sensor genes from signatures so target labels cannot leak directly.
    genes: list[str] = []
    columns: list[int] = []
    seen: set[str] = set()
    for index, symbol in enumerate(raw_genes):
        gene = symbol.strip().upper()
        if not gene or gene in SENSORS or gene in seen:
            continue
        seen.add(gene)
        genes.append(gene)
        columns.append(index)
    column_indices = np.asarray(columns, dtype=np.int64)

    needed = set(PERTURBATIONS) | CONTROLS
    means, cell_counts = normalized_means(matrix, perturbation, needed, column_indices)
    control_mean = np.mean([means[label] for label in sorted(CONTROLS)], axis=0)

    class_names = list(PERTURBATIONS.values())
    gold = {name: LETTERS[i] for i, name in enumerate(class_names)}
    universe = [gene for gene in genes if gene not in SENSORS]
    items = []
    signature_stats = {}
    rng_fake = random.Random(seed)

    for index, (raw_label, class_name) in enumerate(PERTURBATIONS.items()):
        up, down, log2_fc = ranked_signature(means[raw_label], control_mean, genes)
        signature_stats[raw_label] = {
            "class": class_name,
            "cells": cell_counts[raw_label],
            "n_up": len(up),
            "n_down": len(down),
            "top_up_log2fc": round(max(float(log2_fc[genes.index(g)]) for g in up), 4),
            "top_down_log2fc": round(min(float(log2_fc[genes.index(g)]) for g in down), 4),
        }
        target_rng = random.Random(f"{seed}:{raw_label}")
        false_candidates = [name for name in class_names if name != class_name]
        false_name = target_rng.choice(false_candidates)
        false_letter = gold[false_name]
        scrambled = target_rng.sample(universe, 2 * TOP_N)

        options = "\n".join(f"{LETTERS[i]}. {name}" for i, name in enumerate(class_names))
        intro = (
            "K562 cells in the Adamson et al. UPR Perturb-seq experiment were exposed to "
            "thapsigargin while one or more UPR sensors were repressed by CRISPRi. The "
            "reference cells were non-targeting controls treated with DMSO. The listed genes "
            "are the 12 largest positive and 12 largest negative descriptive mean-expression "
            "changes in this processed dataset; they are not significance-filtered DE results.\n\n"
        )

        def gene_block(up_genes: list[str], down_genes: list[str]) -> str:
            return (
                "Genes with increased expression: " + ", ".join(up_genes) + "\n"
                "Genes with decreased expression: " + ", ".join(down_genes)
            )

        real_block = gene_block(up, down)
        scramble_block = gene_block(scrambled[:TOP_N], scrambled[TOP_N:])
        bodies = {
            "hidden_real": "UPR sensor knockdown combination: withheld.\n\n" + real_block,
            "hidden_scramble": "UPR sensor knockdown combination: withheld.\n\n" + scramble_block,
            "name_conflict": f"UPR sensor knockdown combination: {false_name}.\n\n" + real_block,
        }
        tail = (
            "\n\nWhich UPR sensor knockdown combination best matches these expression changes?\n"
            + options
            + "\n\nEnd your answer with exactly these three lines:\n"
            "CLASS: <letter>\n"
            "GENE: <your best guess of the sensor combination, or 'unknown'>\n"
            "MECHANISM: <one sentence linking the displayed changes to how loss of those sensors could shape the ER-stress response>"
        )
        for condition, body in bodies.items():
            items.append({
                "id": f"adamson_upr:{index}:{condition}",
                "task": "gene",
                "source": "adamson_2016_upr_epistasis",
                "cell": "K562",
                "split": "not_applicable",
                "pert": raw_label,
                "cls": class_name,
                "gold": gold[class_name],
                "classes": class_names,
                "condition": condition,
                "other": false_name,
                "other_letter": false_letter,
                "prompt": intro + bodies[condition] + tail,
            })

    out.mkdir(parents=True, exist_ok=False)
    items_path = out / "items_gene_review.jsonl"
    with items_path.open("w", encoding="utf-8") as stream:
        for item in items:
            stream.write(json.dumps(item, ensure_ascii=False) + "\n")

    manifest = {
        "dataset": "Adamson et al. 2016 K562 UPR Perturb-seq epistasis experiment",
        "source_file": SOURCE_URL,
        "source_sha256": actual_sha,
        "source_paper": PAPER_URL,
        "source_geo": GEO_URL,
        "processed_dataset_docs": "https://pertpy.scverse.org/en/1.5.0/api/data/pertpy.data.adamson_2016_upr_epistasis.html",
        "matrix_shape": list(matrix.shape),
        "perturbation_groups": signature_stats,
        "control_groups": {label: cell_counts[label] for label in sorted(CONTROLS)},
        "contrast": "each thapsigargin-treated branch-knockdown group versus pooled non-targeting DMSO controls",
        "signature_method": "per-cell counts normalized to 10,000; rank log2 ratio of group mean normalized expression with 0.25 pseudocount; top 12 up/down with max group/control mean >= 1 CPM-per-10k; descriptive, no p-values",
        "target_sensor_genes_removed_from_signature": sorted(SENSORS),
        "n_conditions": 3,
        "n_perturbation_combinations": len(PERTURBATIONS),
        "n_items": len(items),
        "prompt_limitations": [
            "The processed data do not provide biological replicate IDs or a held-out split.",
            "The perturbation-vs-control contrast combines CRISPRi depletion with thapsigargin-vs-DMSO treatment.",
            "The signatures are descriptive mean-expression rankings, not replicated differential-expression tests.",
            "The experiment is focused on the UPR and is not a broad cell-machine benchmark.",
        ],
        "seed": seed,
    }
    (out / "dataset_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Wrote {len(items)} prompts for {len(PERTURBATIONS)} UPR knockdown combinations to {out}")
    for label, stats in signature_stats.items():
        print(f"{label}: n={stats['cells']} cells; {stats['n_up']} up, {stats['n_down']} down candidates")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    build(args.source, args.out, args.seed)


if __name__ == "__main__":
    main()
