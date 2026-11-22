"""Genome-grouped text-majority control; no neural forward or weight fitting.

The classifier is fitted within each population's five genome-disjoint folds,
like the diagnostic probes. It is not a dev-trained held-out deployment model.
The separate ten-seed, 165-query paper replication remains in data/audit.json.
"""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
from eval import CONDITIONS, load_rows, populations, read_predictions, summarize


def control_predictions(rows, by_id, donors):
    unique = np.array(sorted({row["genome_id"] for row in rows}))
    if len(unique) < 5:
        raise RuntimeError("Five-fold genome-grouped control requires five genomes.")
    np.random.default_rng(0).shuffle(unique)
    fold_of = {genome: index % 5 for index, genome in enumerate(unique)}
    folds = [fold_of[row["genome_id"]] for row in rows]
    predictions = {condition: {} for condition in (*CONDITIONS, "conflict")}
    for held in range(5):
        train = [row for row, fold in zip(rows, folds) if fold != held]
        fallback = Counter(row["answer"] for row in train).most_common(1)[0][0]
        counts = defaultdict(Counter)
        for row in train:
            counts[row["question"]][row["answer"]] += 1
        majority = {question: count.most_common(1)[0][0] for question, count in counts.items()}
        for row, fold in zip(rows, folds):
            if fold != held:
                continue
            eid = row["example_id"]
            label = majority.get(row["question"], fallback)
            for condition in CONDITIONS:
                predictions[condition][eid] = "Answer: " + label
            text_donor = by_id[donors[eid]]
            predictions["conflict"][eid] = "Answer: " + majority.get(text_donor["question"], fallback)
    return predictions


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline-predictions", default="runs/baseline/predictions.jsonl")
    parser.add_argument("--output", default="runs/baseline/text_majority_control.json")
    args = parser.parse_args()
    all_rows = load_rows()
    by_id = {row["example_id"]: row for row in all_rows}
    donors = {}
    with (ROOT / args.baseline_predictions).open() as stream:
        for line in stream:
            item = json.loads(line)
            if item["condition"] == "conflict":
                donors[item["example_id"]] = item["text_donor_id"]
    if set(donors) != set(by_id):
        raise RuntimeError("Complete baseline conflict-donor metadata is required.")
    labels = json.loads((ROOT / "data/labels.json").read_text())
    baseline = read_predictions(ROOT / args.baseline_predictions)
    report = {"label_fitted_diagnostic_only": True,
              "config": {"folds": 5, "seed": 0, "group": "genome",
                         "fit_scope": "Separately within each population's training folds.",
                         "unseen_question_fallback": "Training-fold global label majority.",
                         "ties": "First occurrence in sorted example-ID training order.",
                         "dna_use": "None; shuffled predictions equal intact predictions.",
                         "conflict": "Same text donors as the neural baseline; follows the donor text lookup.",
                         "bootstrap_note": "Intervals condition on the fixed out-of-fold predictions."},
              "populations": {}}
    pools = populations(all_rows)
    pools["subset_165"] = [row for row in all_rows if row["genome_dependent"]]
    for name in ("dev", "held_out", "all", "subset_165"):
        rows = sorted(pools[name], key=lambda row: row["example_id"])
        predictions = control_predictions(rows, by_id, donors)
        report["populations"][name] = summarize(rows, predictions, labels, baseline)
        print(json.dumps({"population": name, **report["populations"][name]["overall"]}))
    (ROOT / args.output).write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
