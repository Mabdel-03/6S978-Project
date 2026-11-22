"""Fixed label-fitted diagnostic probes; coefficients never enter neural weights."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys
import warnings

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from eval import load_rows, populations


def one_fold(features, labels, folds, held):
    train, test = np.flatnonzero(folds != held), np.flatnonzero(folds == held)
    scale = StandardScaler().fit(features[train])
    with warnings.catch_warnings(record=True) as caught, threadpool_limits(limits=1):
        if len(set(labels[train])) == 1:
            predictions = np.repeat(labels[train][0], len(test))
        else:
            classifier = LogisticRegression(C=0.1, max_iter=5000, solver="lbfgs")
            classifier.fit(scale.transform(features[train]), labels[train])
            predictions = classifier.predict(scale.transform(features[test]))
    return test, (predictions == labels[test]).astype(float), [str(w.message) for w in caught]


def run_probe(features, labels, genomes, minority):
    unique = np.array(sorted(set(genomes)))
    if len(unique) < 5:
        raise RuntimeError("Fewer than five genomes; requested CV is not defined.")
    np.random.default_rng(0).shuffle(unique)
    fold_of = {genome: index % 5 for index, genome in enumerate(unique)}
    folds = np.array([fold_of[genome] for genome in genomes])
    result = Parallel(n_jobs=4)(delayed(one_fold)(features, labels, folds, held) for held in range(5))
    correct, messages = np.empty(len(labels)), []
    for index, hit, notes in result:
        correct[index] = hit
        messages.extend(notes)
    by_genome = defaultdict(list)
    for index, genome in enumerate(genomes):
        by_genome[genome].append(index)
    totals = np.array([[correct[ix].sum(), len(ix), (correct[ix] * minority[ix]).sum(), minority[ix].sum()]
                       for ix in by_genome.values()])
    sample = np.random.default_rng(0).integers(0, len(totals), size=(5000, len(totals)))
    sums = totals[sample].sum(axis=1)
    minority_draws = sums[:, 3] > 0
    return {"accuracy": float(correct.mean()), "minority_accuracy": float(correct[minority].mean()) if minority.any() else None,
            "bootstrap_95": np.percentile(sums[:, 0] / sums[:, 1], [2.5, 97.5]).tolist(),
            "minority_bootstrap_95": np.percentile(sums[minority_draws, 2] / sums[minority_draws, 3], [2.5, 97.5]).tolist() if minority_draws.any() else None,
            "warnings": sorted(set(messages)), "n": len(labels), "genomes": len(unique)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--features", required=True)
    parser.add_argument("--population", choices=("dev", "held_out", "all"), required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    saved = np.load(args.features)
    rows = populations(load_rows())[args.population]
    lookup = {str(eid): index for index, eid in enumerate(saved["ids"])}
    rows.sort(key=lambda row: row["example_id"])
    indices = [lookup[row["example_id"]] for row in rows]
    labels = np.array([row["answer"] for row in rows])
    genomes = np.array([row["genome_id"] for row in rows])
    minority = np.array([row["minority_label"] for row in rows], dtype=bool)
    report = {"population": args.population, "label_fitted_diagnostic_only": True,
              "config": {"classifier": "standardized multinomial logistic regression", "C": 0.1,
                         "folds": 5, "seed": 0, "group": "genome", "class_weight": None,
                         "bootstrap_note": "Intervals condition on the fitted out-of-fold predictions."}, "probes": {}}
    families = [("projected_dna_ref_var_concatenated", saved["projected"][indices])]
    residual = saved["residual"][indices]
    families += [(f"residual_after_block_{layer}", residual[:, layer]) for layer in range(residual.shape[1])]
    for name, features in families:
        report["probes"][name] = run_probe(features, labels, genomes, minority)
        Path(args.output).write_text(json.dumps(report, indent=2))
        print(json.dumps({"probe": name, **report["probes"][name]}), flush=True)


if __name__ == "__main__":
    main()
