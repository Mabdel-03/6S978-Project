"""Apply the existing scorer and compare paired benchmark conditions."""
import argparse
from collections import defaultdict
import json

import numpy as np

from eval import accuracy, correct_vector, read_predictions, summarize
from .benchmark import ALL_CONDITIONS, MODELS, Dataset, sha_file, sha_text
from .run import ROOT, RUN_ROOT, VARIANTS, atomic_json, utc


def directory(model, variant, population):
    return RUN_ROOT / model / variant / population


def swap_results(dataset, rows, intact):
    recipients = list(dataset.swaps(rows))
    eligible = len(recipients)
    own_correct = donor_correct = both_correct = 0
    distinct_pairs = set()
    for row, donor in recipients:
        distinct_pairs.add(tuple(sorted((row["example_id"], donor["example_id"]))))
        # The donor's intact completion uses exactly the prompt built for the swap.
        keep = accuracy([row], intact, dataset.labels) == 1
        switch = accuracy([donor], intact, dataset.labels) == 1
        own_correct += keep
        donor_correct += switch
        both_correct += keep and switch
    return {"eligible_recipients": eligible, "unordered_pairs": len(distinct_pairs),
            "recipient_intact_correct": own_correct, "donor_correct_after_swap": donor_correct,
            "correct_on_both": both_correct, "donor_accuracy": donor_correct / eligible if eligible else None,
            "paired_success": both_correct / eligible if eligible else None,
            "switch_given_intact_correct": both_correct / own_correct if own_correct else None}


def paired_interval(rows, vector):
    groups = defaultdict(list)
    for index, row in enumerate(rows):
        groups[row["genome_id"]].append(index)
    sizes = np.array([len(indices) for indices in groups.values()])
    totals = np.array([vector[indices].sum() for indices in groups.values()])
    resampled = np.random.default_rng(0).integers(0, len(groups), size=(5000, len(groups)))
    return np.percentile(totals[resampled].sum(axis=1) / sizes[resampled].sum(axis=1), [2.5, 97.5]).tolist()


def score(dataset, model, variant, population, baseline=None, input_population=None):
    run = directory(model, variant, input_population or population)
    path = run / "predictions.jsonl"
    predictions = read_predictions(path)
    rows = dataset.populations["dev" if population == "smoke" else population]
    if population == "smoke":
        rows = rows[:8]
    rows_by_id = {row["example_id"]: row for row in rows}
    ids = set(rows_by_id)
    conditions = ("intact",) if population == "guard" else ALL_CONDITIONS
    if set(predictions) != set(conditions) or any(not ids <= set(predictions[c]) for c in conditions):
        raise RuntimeError("Incomplete or inconsistent prediction condition coverage.")
    for line in path.read_text(encoding="utf-8").splitlines():
        saved = json.loads(line)
        row = rows_by_id.get(saved["example_id"])
        if row is not None:
            expected = dataset.prompt(row, saved["condition"]).text
            if saved["prompt_sha256"] != sha_text(expected):
                raise RuntimeError("Saved prompt hash differs from the frozen benchmark input.")
    if population == "guard":
        return {"n": len(rows), "accuracy": accuracy(rows, predictions["intact"], dataset.labels)}
    result = summarize(rows, predictions, dataset.labels, baseline)
    minority = [r for r in rows if r["minority_label"]]
    extras = {"question_only_accuracy": accuracy(rows, predictions["question_only"], dataset.labels),
              "question_only_minority_accuracy": accuracy(minority, predictions["question_only"], dataset.labels),
              "same_question_swaps": swap_results(dataset, rows, predictions["intact"])}
    up = correct_vector(rows, predictions["intact"], dataset.labels)
    down = correct_vector(rows, predictions["question_only"], dataset.labels)
    extras["intact_minus_question_only"] = float((up - down).mean())
    extras["intact_minus_question_only_ci95"] = paired_interval(rows, up - down)
    result["overall"].update(extras)
    result["prediction_sha256"] = sha_file(path)
    return result


def freeze(dataset, defer_scale_run=False):
    destination = RUN_ROOT / "frozen_final.json"
    if destination.exists():
        print(f"Already frozen: {destination}")
        return
    baseline_names = [name for name in MODELS if not (defer_scale_run and name == "base4")]
    baselines = {name: score(dataset, name, "unedited", "dev") for name in baseline_names}
    original = baselines["base17"]["overall"]
    edited = score(dataset, "base17", "gene_ablation", "dev")
    control = score(dataset, "base17", "random_sign", "dev")
    candidate = edited["overall"]
    passes_dev = (candidate["minority_accuracy"] > original["minority_accuracy"] and
                  candidate["intact_minus_shuffled"] > original["intact_minus_shuffled"])
    result = {"utc": utc(), "protocol_sha256": sha_file(ROOT / "qwen_followup/protocol.md"),
              "dev_prediction_sha256": {f"{name}:unedited": data["prediction_sha256"] for name, data in baselines.items()},
              "planned_sources": {name: json.loads((ROOT / "checkpoints/qwen_followup" / name / "source.json").read_text(encoding="utf-8"))
                                  for name in MODELS},
              "dev_pending_at_freeze": [name for name in MODELS if name not in baselines],
              "held_out": [f"{name}:unedited" for name in MODELS], "all": [], "passes_dev": passes_dev,
              "guard_drop": None, "retained_edit": False}
    for variant, data in (("gene_ablation", edited), ("random_sign", control)):
        result["dev_prediction_sha256"][f"base17:{variant}"] = data["prediction_sha256"]
    if passes_dev:
        if defer_scale_run:
            raise RuntimeError("Run the regression guard before freezing a dev-qualified edit.")
        old = score(dataset, "base17", "unedited", "guard")
        new = score(dataset, "base17", "gene_ablation", "guard")
        result["guard_drop"] = old["accuracy"] - new["accuracy"]
        if result["guard_drop"] <= .01:
            result["retained_edit"] = True
            result["held_out"].remove("base17:unedited")
            result["all"] = [f"base17:{variant}" for variant in VARIANTS]
    atomic_json(destination, result)
    print(json.dumps(result, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", nargs="?", choices=tuple(MODELS))
    parser.add_argument("--variant", choices=VARIANTS, default="unedited")
    parser.add_argument("--population", choices=("smoke", "dev", "guard", "held_out", "all"), default="dev")
    parser.add_argument("--freeze", action="store_true")
    args = parser.parse_args()
    dataset = Dataset()
    if args.freeze:
        freeze(dataset)
        return
    if not args.model:
        parser.error("Supply a model to score, or --freeze.")
    original = None
    if args.variant != "unedited" and args.population not in ("guard", "smoke"):
        original = read_predictions(directory(args.model, "unedited", args.population) / "predictions.jsonl")
    result = score(dataset, args.model, args.variant, args.population, baseline=original)
    if args.population == "all" and original is not None:
        base_accuracy = accuracy(dataset.populations["all"], original["intact"], dataset.labels)
        drop = base_accuracy - result["overall"]["intact_accuracy"]
        result["full_dataset_gate"] = {"accuracy_drop": drop, "passes": drop <= .01}
    atomic_json(directory(args.model, args.variant, args.population) / "metrics.json", result)
    print(json.dumps(result.get("overall", result), indent=2))


if __name__ == "__main__":
    main()
