"""Frozen scoring and statistical evaluation for BioReason WSP predictions.

Generation is greedy in scripts/run_inference.py. Model calls are logged before
execution. This module does not load models or fit edited neural weights.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "vendor/bio-mirage"))
from input_use.metrics.dna import bioposttrain_correct, label_of, normalize_label_text, canonical_gold

CONDITIONS = ("intact", "shuffle_0", "shuffle_1", "shuffle_2")


def load_rows():
    return json.loads((ROOT / "data/private/rows.json").read_text(encoding="utf-8"))


def populations(rows):
    return {"dev": [r for r in rows if r["genome_dependent"] and r["genome_partition"] == "dev"],
            "held_out": [r for r in rows if r["genome_dependent"] and r["genome_partition"] == "held_out"],
            "all": rows, "guard": [r for r in rows if r["guard_eligible"]]}


def read_predictions(path):
    result = defaultdict(dict)
    with Path(path).open(encoding="utf-8") as stream:
        for line in stream:
            record = json.loads(line)
            eid, condition = record["example_id"], record["condition"]
            if eid in result[condition]:
                raise ValueError(f"Duplicate prediction: {eid}/{condition}")
            result[condition][eid] = record["raw"]
    return result


def correct_vector(rows, predictions, labels):
    missing = [r["example_id"] for r in rows if r["example_id"] not in predictions]
    if missing:
        raise ValueError(f"Missing {len(missing)} predictions; do not silently drop rows.")
    return np.array([bioposttrain_correct(predictions[r["example_id"]], r["answer"], labels) for r in rows], dtype=float)


def accuracy(rows, predictions, labels):
    return float(correct_vector(rows, predictions, labels).mean()) if rows else None


def metrics(rows, predictions, labels):
    intact = correct_vector(rows, predictions["intact"], labels)
    shuffled = np.stack([correct_vector(rows, predictions[c], labels) for c in CONDITIONS[1:]])
    minority = np.array([r["minority_label"] for r in rows], dtype=bool)
    out = {"n": len(rows), "intact_accuracy": float(intact.mean()),
           "shuffle_seed_accuracies": shuffled.mean(axis=1).tolist(),
           "shuffled_accuracy_mean": float(shuffled.mean()),
           "intact_minus_shuffled": float(intact.mean() - shuffled.mean()),
           "minority_n": int(minority.sum()),
           "minority_accuracy": float(intact[minority].mean()) if minority.any() else None,
           "minority_shuffled_accuracy": float(shuffled[:, minority].mean()) if minority.any() else None,
           "unmapped_intact_n": sum(label_of(predictions["intact"][r["example_id"]], labels) is None for r in rows)}
    if "conflict" in predictions:
        missing = [r for r in rows if r["example_id"] not in predictions["conflict"]]
        if missing:
            raise ValueError("Missing conflict predictions.")
        out["evidence_conflict_follow_dna"] = accuracy(rows, predictions["conflict"], labels)
    return out


def bootstrap_intervals(rows, predictions, labels, baseline=None, draws=5000):
    """Percentile intervals, resampling genomes and preserving paired conditions."""
    groups = defaultdict(list)
    for i, row in enumerate(rows):
        groups[row["genome_id"]].append(i)
    intact = correct_vector(rows, predictions["intact"], labels)
    shuf = np.stack([correct_vector(rows, predictions[c], labels) for c in CONDITIONS[1:]]).mean(axis=0)
    minority = np.array([r["minority_label"] for r in rows], dtype=float)
    vectors = {"intact_accuracy": intact, "shuffled_accuracy_mean": shuf,
               "intact_minus_shuffled": intact - shuf, "minority_accuracy": intact * minority,
               "minority_shuffled_accuracy": shuf * minority}
    if "conflict" in predictions:
        vectors["evidence_conflict_follow_dna"] = correct_vector(rows, predictions["conflict"], labels)
    if baseline:
        old = correct_vector(rows, baseline["intact"], labels)
        old_shuf = np.stack([correct_vector(rows, baseline[c], labels) for c in CONDITIONS[1:]]).mean(axis=0)
        vectors["intact_accuracy_change_vs_baseline"] = intact - old
        vectors["minority_accuracy_change_vs_baseline"] = (intact - old) * minority
        vectors["intact_minus_shuffled_change_vs_baseline"] = (intact - shuf) - (old - old_shuf)
    rng = np.random.default_rng(0)
    indices = rng.integers(0, len(groups), size=(draws, len(groups)))
    lengths = np.array([len(ix) for ix in groups.values()])
    minority_lengths = np.array([minority[ix].sum() for ix in groups.values()])
    output = {"unit": "genome", "n_clusters": len(groups), "draws": draws, "seed": 0}
    for name, vector in vectors.items():
        sums = np.array([vector[ix].sum() for ix in groups.values()])
        denominator = (minority_lengths if name.startswith("minority_") else lengths)[indices].sum(axis=1)
        values = sums[indices].sum(axis=1)[denominator > 0] / denominator[denominator > 0]
        output[name] = np.percentile(values, [2.5, 97.5]).tolist() if len(values) else None
    return output


def mcnemar(rows, predictions, baseline, labels):
    from scipy.stats import binomtest
    old = correct_vector(rows, baseline["intact"], labels).astype(bool)
    new = correct_vector(rows, predictions["intact"], labels).astype(bool)
    gained, lost = int((~old & new).sum()), int((old & ~new).sum())
    return {"gained": gained, "lost": lost, "discordant": gained + lost,
            "exact_two_sided_p": float(binomtest(gained, gained + lost, 0.5).pvalue) if gained + lost else 1.0,
            "limitation": "Query-level McNemar assumes independent pairs; queries share genomes. Interpret alongside genome-cluster bootstrap."}


def summarize(rows, predictions, labels, baseline=None):
    result = {"overall": metrics(rows, predictions, labels),
              "bootstrap_95": bootstrap_intervals(rows, predictions, labels, baseline)}
    if baseline:
        result["mcnemar"] = mcnemar(rows, predictions, baseline, labels)
        minority_rows = [row for row in rows if row["minority_label"]]
        result["minority_mcnemar"] = mcnemar(minority_rows, predictions, baseline, labels) if minority_rows else None
    for name, chosen in (("PRNP", [r for r in rows if r["gene"] == "PRNP"]),
                         ("non_PRNP", [r for r in rows if r["gene"] != "PRNP"]),
                         ("original_train", [r for r in rows if r["split"] == "train"]),
                         ("original_test_val", [r for r in rows if r["split"] != "train"])):
        if chosen:
            result[name] = {"metrics": metrics(chosen, predictions, labels),
                            "bootstrap_95": bootstrap_intervals(chosen, predictions, labels, baseline)}
            if baseline:
                result[name]["mcnemar"] = mcnemar(chosen, predictions, baseline, labels)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions", required=True)
    parser.add_argument("--baseline")
    parser.add_argument("--population", choices=("dev", "held_out", "all", "guard"), required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--final", action="store_true")
    args = parser.parse_args()
    rows = populations(load_rows())[args.population]
    predictions = read_predictions(args.predictions)
    labels = json.loads((ROOT / "data/labels.json").read_text())
    baseline = read_predictions(args.baseline) if args.baseline else None
    if args.population == "guard":
        result = {"n": len(rows), "aggregate_accuracy": accuracy(rows, predictions["intact"], labels)}
    else:
        result = summarize(rows, predictions, labels, baseline)
    if args.population in ("all", "held_out") and baseline and not args.final:
        raise ValueError("Edited-model held-out/all scoring requires the frozen final phase.")
    if args.population == "all" and baseline:
        drop = accuracy(rows, baseline["intact"], labels) - result["overall"]["intact_accuracy"]
        result["full_dataset_gate"] = {"accuracy_drop": drop, "passes": drop <= 0.01}
    result["scorer_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    Path(args.output).write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
