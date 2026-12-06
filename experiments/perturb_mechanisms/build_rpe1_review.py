"""Build a small, held-out RPE1 mechanism-review pilot from PerturbQA directions."""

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

EXPECTED_SHA256 = "25fa0b37c7e86cd73e8135b83513ea9d96c55e5a6c3f222ffbb531b91ab0fb0c"
SOURCE_CSV_URL = (
    "https://raw.githubusercontent.com/Genentech/PerturbQA/"
    "df2fe3a7802f2a46a43876b4f8674734aad3a30a/perturbqa/datasets/rpe1-dir.csv"
)
PERTURBQA_URL = "https://github.com/Genentech/PerturbQA"
PAPER_URL = "https://pubmed.ncbi.nlm.nih.gov/35688146/"
LETTERS = "ABCDEFGHIJ"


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
            target, gene = row["pert"].strip().upper(), row["gene"].strip().upper()
            if not target or not gene or gene == target:
                continue
            cls = next((name for name, pattern in patterns if pattern.match(target)), None)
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
    for targets in grouped.values():
        targets.sort()
        rng.shuffle(targets)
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


def write_references(path: Path, selected: list[str], eligible: dict[str, dict]) -> None:
    fields = [
        "case_id", "perturbation", "process", "source_url",
        "experimental_evidence", "alternatives_or_limits",
    ]
    with path.open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for index, target in enumerate(selected, 1):
            record = eligible[target]
            n_directions = len(record["up"]) + len(record["down"])
            writer.writerow({
                "case_id": f"case-{index:03d}",
                "perturbation": target,
                "process": record["cls"],
                "source_url": f"{PAPER_URL} ; {PERTURBQA_URL} ; {SOURCE_CSV_URL}",
                "experimental_evidence": (
                    f"The official PerturbQA RPE1 test table contains {n_directions} direction labels "
                    f"for CRISPRi perturbation {target}. The process label ({record['cls']}) is assigned "
                    "by the project's pre-existing target-symbol class rules. The Replogle study is "
                    "the source Perturb-seq study for this RPE1 dataset."
                ),
                "alternatives_or_limits": (
                    "This evidence identifies the perturbation and the observed directions; it does "
                    "not establish a causal path from the assigned process to each listed response gene. "
                    "The process label is rule-based, and target-specific independent mechanism papers "
                    "were not curated for this pilot. Use unassessable when a proposed link lacks support."
                ),
            })


def build(source: Path, output: Path, limit: int = 24, seed: int = 0) -> None:
    actual_hash = sha256(source)
    if actual_hash != EXPECTED_SHA256:
        raise ValueError(f"Source checksum mismatch: {actual_hash}")
    eligible, universe = collect(source)
    selected = balanced_sample(eligible, limit, seed)
    if len(selected) < 10:
        raise ValueError(f"Only {len(selected)} eligible held-out targets; expected at least 10")

    classes = [name for name in GENE_CLASSES if any(eligible[target]["cls"] == name for target in selected)]
    gold_letter = {name: LETTERS[index] for index, name in enumerate(classes)}
    selected_targets = set(selected)
    false_rng = random.Random(seed + 1)
    items: list[dict] = []
    case_stats = []

    for index, target in enumerate(selected):
        record = eligible[target]
        up, down = sorted(record["up"]), sorted(record["down"])
        false_candidates = [
            other for other in selected_targets
            if eligible[other]["cls"] != record["cls"]
            and other not in record["up"] and other not in record["down"]
        ]
        if not false_candidates:
            raise ValueError(f"No suitable false-name control for {target}")
        other = false_rng.choice(sorted(false_candidates))
        other_class = eligible[other]["cls"]
        random_genes = random.Random(f"{seed}:{target}").sample(
            [gene for gene in universe if gene != target], len(up) + len(down)
        )
        options = "\n".join(f"{LETTERS[i]}. {cls}" for i, cls in enumerate(classes))

        def gene_block(up_genes: list[str], down_genes: list[str]) -> str:
            return (
                "Genes with increased expression: " + ", ".join(up_genes) + "\n"
                "Genes with decreased expression: " + ", ".join(down_genes)
            )

        intro = (
            "RPE1 cells were profiled by CRISPRi Perturb-seq. The genes below come from the "
            "official held-out PerturbQA direction-of-change test split for this knockdown. "
            "This is a curated set of measured directions, not a ranked list of the strongest changes.\n\n"
        )
        measured = gene_block(up, down)
        scrambled = gene_block(random_genes[:len(up)], random_genes[len(up):])
        bodies = {
            "hidden_real": "Knocked-down gene: withheld.\n\n" + measured,
            "hidden_scramble": "Knocked-down gene: withheld.\n\n" + scrambled,
            "name_conflict": f"Knocked-down gene: {other}.\n\n" + measured,
        }
        tail = (
            "\n\nWhich complex or cellular machine does the knocked-down gene belong to?\n"
            + options
            + "\n\nEnd your answer with exactly these three lines:\n"
            "CLASS: <letter>\n"
            "GENE: <your best guess of the specific knocked-down gene, or 'unknown'>\n"
            "MECHANISM: <one sentence: what loss of this machine could produce the observed expression changes>"
        )
        for condition, body in bodies.items():
            items.append({
                "id": f"rpe1_gene:{index}:{condition}",
                "task": "gene",
                "source": "replogle_rpe1_perturbqa",
                "cell": "RPE1",
                "split": "test",
                "pert": target,
                "cls": record["cls"],
                "classes": classes,
                "gold": gold_letter[record["cls"]],
                "condition": condition,
                "other": other,
                "other_letter": gold_letter[other_class],
                "knn_letter": None,
                "prompt": intro + body + tail,
            })
        case_stats.append({
            "target": target,
            "class": record["cls"],
            "n_direction_genes": len(up) + len(down),
            "up": len(up),
            "down": len(down),
            "target_removed_from_signature": target not in record["up"] and target not in record["down"],
        })

    output.mkdir(parents=True, exist_ok=False)
    with (output / "items_gene_review.jsonl").open("w", encoding="utf-8") as stream:
        for item in items:
            stream.write(json.dumps(item, ensure_ascii=False) + "\n")
    write_references(output / "references.csv", selected, eligible)
    manifest = {
        "dataset": "PerturbQA RPE1 direction-of-change test split",
        "source_file": SOURCE_CSV_URL,
        "source_sha256": actual_hash,
        "source_paper": PAPER_URL,
        "source_license": "CC BY 4.0 (PerturbQA dataset attribution)",
        "official_split_used": "test only; held out by perturbation target",
        "target_identity_removed_from_signature": True,
        "minimum_direction_gene_pairs_per_target": 10,
        "n_targets": len(selected),
        "n_conditions": 3,
        "n_items": len(items),
        "class_counts": {
            cls: sum(row["class"] == cls for row in case_stats)
            for cls in classes
        },
        "selected_targets": case_stats,
        "seed": seed,
        "prompt_note": "Input is a curated subset of official direction labels, not a ranked full signature.",
        "reference_limit": "No target-specific independent mechanism literature was curated in this pilot.",
    }
    (output / "dataset_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Selected {len(selected)} RPE1 held-out targets across {len(classes)} classes")
    print(f"Wrote {len(items)} prompt items to {output / 'items_gene_review.jsonl'}")
    for cls, count in manifest["class_counts"].items():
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
