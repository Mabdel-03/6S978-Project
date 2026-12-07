"""Re-score the first five native-DNA edits and reconstruct identical-text swaps."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from eval import CONDITIONS, bioposttrain_correct, bootstrap_intervals, correct_vector, metrics
from qwen_followup.benchmark import Dataset


PRIMARY_ARMS = {
    "Original": "baseline_dev/predictions.jsonl",
    "Centering": "attempt1/predictions.jsonl",
    "Centering control": "attempt1/random_predictions.jsonl",
    "Gene-token ablation": "attempt2/predictions.jsonl",
    "Gene-token control": "attempt2/random_predictions.jsonl",
    "Contrast amplification": "attempt3/predictions.jsonl",
    "Contrast control": "attempt3/random_predictions.jsonl",
}
ATTENTION_ARMS = {
    "Original": "original",
    "DNA-head gain": "dna_head_gain_edit",
    "DNA-head control": "dna_head_gain_control",
    "Gene-head ablation": "gene_head_ablation_edit",
    "Gene-head control": "gene_head_ablation_control",
}
ALL_CONDITIONS = (*CONDITIONS, "conflict")


def load_archive(paths, expected_ids):
    raw = {condition: {} for condition in ALL_CONDITIONS}
    intact = {}
    sources = {}
    for path in paths:
        contents = path.read_bytes()
        sources[path.name] = hashlib.sha256(contents).hexdigest()
        records = json.loads(contents) if path.suffix == ".json" else [
            json.loads(line) for line in contents.splitlines()
        ]
        for record in records:
            example, condition = record["example_id"], record["condition"]
            if example in raw[condition]:
                raise ValueError(f"Duplicate outcome in {path.name}.")
            raw[condition][example] = record["raw"]
            if condition == "intact":
                intact[example] = record
    if any(set(predictions) != expected_ids for predictions in raw.values()):
        raise ValueError("Archive does not cover exactly the matched development queries.")
    return raw, intact, sources


def swap_metrics(pairs, records, correct, labels):
    successes, donor_correct, follows_old = [], 0, 0
    for recipient, donor in pairs:
        left, right = recipient["example_id"], donor["example_id"]
        if records[left]["text_token_sha256"] != records[right]["text_token_sha256"]:
            raise ValueError("A proposed swap changes native prompt text.")
        if records[left]["dna_sequence_sha256"] == records[right]["dna_sequence_sha256"]:
            raise ValueError("A proposed swap reuses the same native DNA.")
        donor_correct += correct[right]
        follows_old += bioposttrain_correct(records[right]["raw"], recipient["answer"], labels)
        successes.append(correct[left] and correct[right])
    return np.asarray(successes), int(donor_correct), int(follows_old)


def swap_change_interval(pairs, changes, draws=5000):
    """Resample source genomes and preserve both weights for each directed pair."""
    clusters = sorted({row["genome_id"] for pair in pairs for row in pair})
    indices = {genome: index for index, genome in enumerate(clusters)}
    recipients, donors = np.array([
        [indices[row["genome_id"]] for row in pair] for pair in pairs
    ]).T
    weights = np.random.default_rng(0).multinomial(
        len(clusters), np.ones(len(clusters)) / len(clusters), size=draws
    )
    pair_weights = weights[:, recipients] * weights[:, donors]
    denominator = pair_weights.sum(axis=1)
    keep = denominator > 0
    return np.percentile((pair_weights[keep] @ changes) / denominator[keep], [2.5, 97.5]).tolist()


def score_block(arms, dataset, rows, pairs):
    labels = dataset.labels
    aliases = {row["example_id"]: row for row in rows}
    base = base_swaps = None
    result = {}
    for name, paths in arms.items():
        predictions, intact, sources = load_archive(paths, set(aliases))
        hits = correct_vector(rows, predictions["intact"], labels)
        correct = {row["example_id"]: int(hit) for row, hit in zip(rows, hits, strict=True)}
        swaps, donor_correct, follows_old = swap_metrics(pairs, intact, correct, labels)
        if name == "Original":
            base, base_swaps = predictions, swaps
        overall = metrics(rows, predictions, labels)
        result[name] = {
            **overall,
            "intact_correct": int(hits.sum()),
            "minority_correct": sum(correct[key] for key, row in aliases.items() if row["minority_label"]),
            "prnp_correct": sum(correct[key] for key, row in aliases.items() if row["gene"] == "PRNP"),
            "non_prnp_correct": sum(correct[key] for key, row in aliases.items() if row["gene"] != "PRNP"),
            "hit_token_limit": sum(
                record.get("hit_token_limit", record["generated_tokens"] >= 2048)
                for record in intact.values()
            ),
            "swap_correct_on_both": int(swaps.sum()),
            "swap_donor_correct": donor_correct,
            "swap_keeps_recipient_label": follows_old,
            "swap_change_95": swap_change_interval(pairs, swaps.astype(int) - base_swaps.astype(int)),
            "bootstrap_95": bootstrap_intervals(rows, predictions, labels, base),
            "sha256": sources,
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--attention", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    dataset = Dataset()
    rows = dataset.populations["dev"]
    pairs = list(dataset.swaps(rows))
    if len(rows) != 96 or len(pairs) != 79:
        raise ValueError("Unexpected frozen development or swap coverage.")
    primary = ROOT / "runs/recovered_primary_study_20261113/runs"
    result = {
        "cohort": {"queries": len(rows), "minority": sum(row["minority_label"] for row in rows),
                   "prnp": sum(row["gene"] == "PRNP" for row in rows), "directed_swaps": len(pairs)},
        "primary": score_block(
            {name: [primary / path] for name, path in PRIMARY_ARMS.items()}, dataset, rows, pairs
        ),
        "attention": score_block(
            {name: [args.attention / folder / f"{condition}.json" for condition in ALL_CONDITIONS]
             for name, folder in ATTENTION_ARMS.items()}, dataset, rows, pairs
        ),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
