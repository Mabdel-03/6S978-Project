"""Reproduce the mandatory counts, then split genomes without displaying examples.

The only label-fitting here is a reported text-majority diagnostic. No model is
loaded, executed, edited, or trained. Held-out rows are written but never printed.
"""
from __future__ import annotations

import collections
import hashlib
import json
from pathlib import Path
import random
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "vendor/bio-mirage"))
from input_use.modalities.dna.kegg_pairs import build_strata, example_id

EXPECTED = {
    "all_queries": 1449, "all_labels": 37,
    "all_original_splits": {"train": 1159, "test": 146, "val": 144},
    "subset_queries": 165, "subset_text_groups": 14, "subset_genomes": 63,
    "subset_labels": 12, "subset_genes": 6, "subset_prnp_queries": 98,
    "subset_original_splits": {"train": 126, "test": 19, "val": 20},
}


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")


def genome_key(row: dict) -> str:
    # Match bio-mirage/input_use/modalities/dna/prepare.py exactly.
    return hashlib.sha1((row["reference_sequence"] + "|" +
                         row["variant_sequence"]).encode()).hexdigest()[:16]


def read_rows() -> list[dict]:
    import pyarrow.parquet as parquet
    manifest = json.loads((ROOT / "data/raw/sources.json").read_text(encoding="utf-8"))
    for file in manifest["files"]:
        if hashlib.sha256((ROOT / file["path"]).read_bytes()).hexdigest() != file["sha256"]:
            raise RuntimeError(f"Source integrity failure: {file['path']}")
    rows = []
    for split in ("train", "test", "val"):
        source = parquet.read_table(ROOT / f"data/raw/{split}.parquet").to_pylist()
        for index, row in enumerate(source):
            match = re.search(r"effect of this (\S+) allele", row["question"])
            if match is None:
                raise RuntimeError(f"Cannot identify target gene in {example_id(split, index)}")
            row = {k: row[k] for k in ("question", "answer", "reference_sequence", "variant_sequence")}
            row.update(example_id=example_id(split, index), split=split, index=index,
                       gene=match.group(1), answer=row["answer"].strip())
            row["genome_id"] = genome_key(row)
            rows.append(row)
    return rows


def majority_metadata(rows: list[dict]) -> dict:
    counts = collections.defaultdict(collections.Counter)
    for row in rows:
        counts[row["question"]][row["answer"]] += 1
    for row in rows:
        count = counts[row["question"]]
        top = max(count.values())
        tied = sum(n == top for n in count.values()) > 1
        row["minority_label"] = count[row["answer"]] < top
        row["majority_tied"] = tied
    return counts


def paper_text_cv(rows: list[dict]) -> dict:
    """Match paper's 10 seeds x 5 genome folds, fitting only within each fold."""
    import numpy as np
    rows = sorted(rows, key=lambda row: row["example_id"])
    groups = np.array([row["genome_id"] for row in rows])
    scores = []
    for seed in range(10):
        unique = np.array(sorted(set(groups)))
        np.random.default_rng(seed).shuffle(unique)
        fold_of = {genome: index % 5 for index, genome in enumerate(unique)}
        fold = np.array([fold_of[genome] for genome in groups])
        correct = 0
        for held in range(5):
            train = [row for row, f in zip(rows, fold) if f != held]
            test = [row for row, f in zip(rows, fold) if f == held]
            fallback = collections.Counter(row["answer"] for row in train).most_common(1)[0][0]
            per_text = collections.defaultdict(collections.Counter)
            for row in train:
                per_text[row["question"]][row["answer"]] += 1
            predictions = {text: counts.most_common(1)[0][0] for text, counts in per_text.items()}
            correct += sum(predictions.get(row["question"], fallback) == row["answer"] for row in test)
        scores.append(correct / len(rows))
    return {"mean_accuracy": float(np.mean(scores)), "std_across_seeds": float(np.std(scores)),
            "seed_accuracies": scores, "folds": 5, "seeds": list(range(10)),
            "note": "Descriptive replication only; label-fitted text baseline, no neural weights modified."}


def split_genomes(subset: list[dict]) -> dict[str, str]:
    genes_by_genome = collections.defaultdict(set)
    for row in subset:
        genes_by_genome[row["genome_id"]].add(row["gene"])
    if any(len(genes) != 1 for genes in genes_by_genome.values()):
        raise RuntimeError("A genome maps to multiple genes; stop for a split-policy decision.")
    by_gene = collections.defaultdict(list)
    for genome, genes in genes_by_genome.items():
        by_gene[next(iter(genes))].append(genome)
    rng = random.Random(0)
    assignments = {}
    for gene in sorted(by_gene):
        genomes = sorted(by_gene[gene])
        if len(genomes) < 2:
            raise RuntimeError(f"Cannot place gene {gene} in both dev and held-out.")
        rng.shuffle(genomes)
        n_dev = max(1, min(len(genomes) - 1, round(0.6 * len(genomes))))
        for index, genome in enumerate(genomes):
            assignments[genome] = "dev" if index < n_dev else "held_out"
    return assignments


def main() -> int:
    rows = read_rows()
    strata = build_strata(rows)
    subset_ids = set(strata["sensitivity"]["rows"])
    subset = [row for row in rows if row["example_id"] in subset_ids]
    actual = {
        "all_queries": len(rows), "all_labels": len({row["answer"] for row in rows}),
        "all_original_splits": dict(collections.Counter(row["split"] for row in rows)),
        "subset_queries": len(subset), "subset_text_groups": len({row["question"] for row in subset}),
        "subset_genomes": len({row["genome_id"] for row in subset}),
        "subset_labels": len({row["answer"] for row in subset}),
        "subset_genes": len({row["gene"] for row in subset}),
        "subset_prnp_queries": sum(row["gene"] == "PRNP" for row in subset),
        "subset_original_splits": dict(collections.Counter(row["split"] for row in subset)),
    }
    report = {"expected": EXPECTED, "actual": actual,
              "counts_passed": actual == EXPECTED,
              "mismatches": {k: {"expected": v, "actual": actual[k]}
                             for k, v in EXPECTED.items() if actual[k] != v}}
    report["source_revisions"] = {
        repo: subprocess.check_output(["git", "-C", str(ROOT / "vendor" / repo), "rev-parse", "HEAD"],
                                      text=True).strip()
        for repo in ("bio-mirage", "bio-posttrain", "BioReason")
    }
    write_json(ROOT / "data/audit.json", report)
    print(json.dumps(report, indent=2))
    if not report["counts_passed"]:
        print("STOP: mandatory replication count mismatch; no split created.")
        return 2
    counts = majority_metadata(rows)
    report["subset_label_strata"] = {
        "strict_majority": sum(not r["minority_label"] and not r["majority_tied"] for r in subset),
        "minority": sum(r["minority_label"] for r in subset),
        "tied_group_queries": sum(r["majority_tied"] for r in subset),
    }
    report["text_majority_cv"] = paper_text_cv(subset)
    if round(report["text_majority_cv"]["mean_accuracy"], 3) != 0.708:
        write_json(ROOT / "data/audit.json", report)
        print("STOP: text-majority reference baseline did not replicate; no split created.")
        return 2
    report["text_majority_in_sample_ceiling"] = sum(
        max(counts[text].values()) for text in {row["question"] for row in subset}) / len(subset)
    assignments = split_genomes(subset)
    for row in rows:
        row["genome_dependent"] = row["example_id"] in subset_ids
        # Also quarantine genome-sharing rows outside the 165 from development.
        row["genome_partition"] = assignments.get(row["genome_id"], "background")
        row["guard_eligible"] = (not row["genome_dependent"] and
                                 row["genome_partition"] != "held_out")
    manifest = [{k: row[k] for k in ("example_id", "split", "gene", "genome_id",
                                    "genome_dependent", "genome_partition", "guard_eligible")}
                for row in rows]
    write_json(ROOT / "data/split_manifest.json", manifest)
    write_json(ROOT / "data/labels.json", sorted({row["answer"] for row in rows}))
    for name in ("dev", "held_out"):
        selected = [r for r in subset if r["genome_partition"] == name]
        report[name] = {
            "queries": len(selected), "genomes": len({r["genome_id"] for r in selected}),
            "genes": dict(collections.Counter(r["gene"] for r in selected)),
            "original_splits": dict(collections.Counter(r["split"] for r in selected)),
            "minority_queries": sum(r["minority_label"] for r in selected),
        }
    report["split_policy"] = "random.Random(0); sorted genes; sorted genome hashes; shuffle within gene; round(0.6*n), clamped to [1,n-1]"
    guard = [r for r in rows if r["guard_eligible"]]
    held_genomes = {g for g, part in assignments.items() if part == "held_out"}
    if any(r["genome_id"] in held_genomes or r["genome_dependent"] for r in guard):
        raise RuntimeError("Guard set leaks held-out genomes or subset queries.")
    report["guard"] = {
        "queries": len(guard), "genomes": len({r["genome_id"] for r in guard}),
        "excluded_outside_subset_queries_sharing_held_out_genomes":
            sum(not r["genome_dependent"] and r["genome_id"] in held_genomes for r in rows),
        "original_splits": dict(collections.Counter(r["split"] for r in guard)),
        "output_restriction": "Aggregate accuracy only during Phase 4",
    }
    report["split_manifest_sha256"] = hashlib.sha256((ROOT / "data/split_manifest.json").read_bytes()).hexdigest()
    write_json(ROOT / "data/private/rows.json", rows)
    write_json(ROOT / "data/audit.json", report)
    print(json.dumps({k: report[k] for k in ("subset_label_strata", "text_majority_cv", "text_majority_in_sample_ceiling", "dev", "held_out", "guard")}, indent=2))
    print("Only aggregate counts displayed. Held-out examples have not been inspected.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
