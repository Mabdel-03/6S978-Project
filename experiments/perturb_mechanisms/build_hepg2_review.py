"""Build a small, held-out HepG2 mechanism-review pilot from PerturbQA direction labels.

The source file contains gene-level directions for held-out perturbation targets, not ranked
whole-transcriptome signatures. Prompts state that limitation explicitly.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import re
from collections import defaultdict
from pathlib import Path

from dnaharness.perturb.moa_pilot import GENE_CLASSES

LETTERS = "ABCDEFGHIJ"
EXPECTED_SHA256 = "8c642ab6e6996887dce6c774d5fc58546970ba9216a636c7547b5039062a2cc3"
SOURCE_CSV_URL = (
    "https://raw.githubusercontent.com/Genentech/PerturbQA/"
    "df2fe3a7802f2a46a43876b4f8674734aad3a30a/perturbqa/datasets/hepg2-dir.csv"
)
SCREEN_URL = "https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE264667"
PAPER_URL = "https://pubmed.ncbi.nlm.nih.gov/40259084/"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def collect(path: Path) -> tuple[dict[str, dict], list[str]]:
    patterns = [(label, re.compile(pattern)) for label, pattern in GENE_CLASSES.items()]
    by_target: dict[str, dict] = defaultdict(lambda: {"cls": None, "up": set(), "down": set()})
    universe: set[str] = set()
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["split"] != "test":
                continue
            target = row["pert"].strip().upper()
            gene = row["gene"].strip().upper()
            if not target or not gene or gene == target:
                continue
            cls = next((name for name, rx in patterns if rx.match(target)), None)
            if cls is None:
                continue
            label = int(row["label"])
            if label not in (0, 1):
                raise ValueError(f"Unexpected direction label {label} for {target}/{gene}")
            record = by_target[target]
            if record["cls"] not in (None, cls):
                raise ValueError(f"Conflicting class mapping for {target}")
            record["cls"] = cls
            record["up" if label == 1 else "down"].add(gene)
            universe.add(gene)
    eligible = {
        target: value for target, value in by_target.items()
        if len(value["up"]) + len(value["down"]) >= 10
    }
    return eligible, sorted(universe)


def balanced_sample(eligible: dict[str, dict], limit: int, seed: int) -> list[str]:
    rng = random.Random(seed)
    grouped: dict[str, list[str]] = defaultdict(list)
    for target, value in eligible.items():
        grouped[value["cls"]].append(target)
    classes = [name for name in GENE_CLASSES if grouped[name]]
    rng.shuffle(classes)
    for names in grouped.values():
        names.sort()
        rng.shuffle(names)
    selected: list[str] = []
    while len(selected) < min(limit, sum(map(len, grouped.values()))):
        added = False
        for cls in classes:
            if grouped[cls]:
                selected.append(grouped[cls].pop())
                added = True
                if len(selected) == limit:
                    break
        if not added:
            break
    return selected


def build(source: Path, output: Path, limit: int = 24, seed: int = 0) -> None:
    source_hash = sha256(source)
    if source_hash != EXPECTED_SHA256:
        raise ValueError(f"Source checksum mismatch: {source_hash}")
    eligible, universe = collect(source)
    selected = balanced_sample(eligible, limit, seed)
    if len(selected) < 10:
        raise ValueError(f"Only {len(selected)} eligible held-out targets; expected at least 10")

    classes = [name for name in GENE_CLASSES if any(eligible[t]["cls"] == name for t in selected)]
    gold_letter = {name: LETTERS[i] for i, name in enumerate(classes)}
    target_rng = random.Random(seed + 1)
    items: list[dict] = []
    case_stats = []
    selected_genes = set(selected)
    for index, target in enumerate(selected):
        record = eligible[target]
        up, down = sorted(record["up"]), sorted(record["down"])
        if len(up) + len(down) < 10:
            raise ValueError(f"Insufficient response genes for {target}")
        false_candidates = [
            other for other in selected_genes
            if eligible[other]["cls"] != record["cls"]
            and other not in record["up"] and other not in record["down"]
        ]
        if not false_candidates:
            raise ValueError(f"No suitable false-name control for {target}")
        other = target_rng.choice(sorted(false_candidates))
        other_class = eligible[other]["cls"]
        rng = random.Random(f"{seed}:{target}")
        scramble_pool = [gene for gene in universe if gene != target]
        scrambled = rng.sample(scramble_pool, len(up) + len(down))
        false_letter = gold_letter[other_class]
        true_letter = gold_letter[record["cls"]]
        options = "\n".join(f"{LETTERS[i]}. {cls}" for i, cls in enumerate(classes))
        head = (
            "HepG2 cells were profiled by CRISPRi Perturb-seq. The genes below come from the "
            "official held-out PerturbQA direction-of-change set for this knockdown. This is a "
            "curated subset of measured gene directions, not a ranked list of the strongest changes.\n\n"
        )

        def gene_block(up_genes: list[str], down_genes: list[str]) -> str:
            return (
                "Genes with increased expression: " + ", ".join(up_genes) + "\n"
                "Genes with decreased expression: " + ", ".join(down_genes)
            )

        real = gene_block(up, down)
        scrambled_block = gene_block(scrambled[:len(up)], scrambled[len(up):])
        bodies = {
            "hidden_real": "Knocked-down gene: withheld.\n\n" + real,
            "hidden_scramble": "Knocked-down gene: withheld.\n\n" + scrambled_block,
            "name_conflict": f"Knocked-down gene: {other}.\n\n" + real,
        }
        tail = (
            "\n\nWhich complex or cellular machine does the knocked-down gene belong to?\n"
            + options
            + "\n\nEnd your answer with exactly these three lines:\n"
            "CLASS: <letter>\nGENE: <your best guess of the specific knocked-down gene, or 'unknown'>\n"
            "MECHANISM: <one sentence: what loss of this machine could produce the observed expression changes>"
        )
        for condition, body in bodies.items():
            items.append({
                "id": f"hepg2_gene:{index}:{condition}",
                "task": "gene",
                "source": "nadig_hepg2_perturbqa",
                "cell": "HepG2",
                "split": "test",
                "pert": target,
                "cls": record["cls"],
                "classes": classes,
                "gold": true_letter,
                "condition": condition,
                "other": other,
                "other_letter": false_letter,
                "knn_letter": None,
                "prompt": head + body + tail,
            })
        case_stats.append({
            "target": target,
            "class": record["cls"],
            "test_direction_genes": len(up) + len(down),
            "up": len(up),
            "down": len(down),
            "target_gene_removed": target not in record["up"] and target not in record["down"],
        })

    output.mkdir(parents=True, exist_ok=False)
    with (output / "items_gene_review.jsonl").open("w", encoding="utf-8") as stream:
        for item in items:
            stream.write(json.dumps(item, ensure_ascii=False) + "\n")
    stats = {
        "dataset": "PerturbQA HepG2 direction-of-change test split",
        "source_paper": PAPER_URL,
        "source_screen": SCREEN_URL,
        "source_file": SOURCE_CSV_URL,
        "source_sha256": source_hash,
        "source_license": "CC BY 4.0 (PerturbQA dataset attribution)",
        "official_split_used": "test only; held out by perturbation target",
        "direction_labels": {"0": "decreased expression", "1": "increased expression"},
        "target_identity_removed_from_signature": True,
        "minimum_direction_gene_pairs_per_target": 10,
        "selected_targets": case_stats,
        "n_targets": len(selected),
        "n_conditions": len(bodies),
        "n_items": len(items),
        "class_counts": {
            cls: sum(row["class"] == cls for row in case_stats)
            for cls in classes
        },
        "seed": seed,
        "prompt_note": "The input is a curated direction-label subset, not a ranked full signature.",
    }
    (output / "dataset_manifest.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(f"Selected {len(selected)} HepG2 held-out targets across {len(classes)} classes")
    print(f"Wrote {len(items)} prompt items to {output / 'items_gene_review.jsonl'}")
    for cls, count in stats["class_counts"].items():
        print(f"  {count:2d}  {cls}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=24)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    build(args.source, args.out, args.limit, args.seed)


if __name__ == "__main__":
    main()
