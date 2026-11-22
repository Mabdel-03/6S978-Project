"""Aggregate an intact-only baseline snapshot; never invent shuffled results."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
from eval import correct_vector, load_rows, populations, read_predictions


def summarize(rows, predictions, labels):
    hits = correct_vector(rows, predictions, labels)
    minority = np.array([row["minority_label"] for row in rows], dtype=bool)
    groups = defaultdict(list)
    for index, row in enumerate(rows):
        groups[row["genome_id"]].append(index)
    totals = np.array([[hits[ix].sum(), len(ix), hits[ix][minority[ix]].sum(), minority[ix].sum()]
                       for ix in groups.values()])
    sample = np.random.default_rng(0).integers(0, len(totals), size=(5000, len(totals)))
    boot = totals[sample].sum(axis=1)
    valid = boot[:, 3] > 0
    return {"n": len(rows), "genomes": len(groups), "intact_accuracy": float(hits.mean()),
            "correct": int(hits.sum()), "minority_n": int(minority.sum()),
            "minority_correct": int(hits[minority].sum()),
            "minority_accuracy": float(hits[minority].mean()) if minority.any() else None,
            "bootstrap_95": np.percentile(boot[:, 0] / boot[:, 1], [2.5, 97.5]).tolist(),
            "minority_bootstrap_95": np.percentile(boot[valid, 2] / boot[valid, 3], [2.5, 97.5]).tolist() if valid.any() else None,
            "bootstrap_unit": "genome", "bootstrap_draws": 5000, "seed": 0}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    predictions = read_predictions(args.predictions)["intact"]
    labels = json.loads((ROOT / "data/labels.json").read_text())
    pools = populations(load_rows())
    report = {"scope": "Unedited intact-only snapshot; shuffled and conflict results are not inferred.",
              "populations": {name: summarize(pools[name], predictions, labels) for name in ("dev", "held_out", "all")}}
    Path(args.output).write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
