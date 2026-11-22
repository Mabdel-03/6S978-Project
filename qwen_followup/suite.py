"""Run and score the planned checkpoint comparisons and one WSP attempt."""
import argparse
import json
import subprocess
import sys
import time

from .analyze import directory, freeze, score
from .benchmark import MODELS, Dataset
from .run import ROOT, RUN_ROOT, VARIANTS, atomic_json, event


def command(module, *arguments):
    argv = [sys.executable, "-u", "-m", "qwen_followup.cuda_entry", module, *arguments]
    subprocess.run(argv, cwd=ROOT, check=True)


def inference(model, population, variant="unedited", score_outputs=True):
    placement = "auto" if model == "base4" else "cuda"
    print(f"Running {model} {variant} on {population} ({placement})", flush=True)
    args = [model, "--population", population, "--variant", variant]
    command("run", *args, "--placement", placement)
    if score_outputs:
        command("analyze", *args)


def evaluate_edit():
    if not (RUN_ROOT / "base17/weight_edit/equivalence.json").exists():
        command("run", "base17", "--prepare-edit")
    for variant in VARIANTS[1:]:
        inference("base17", "dev", variant)
        command("render")


def finalize(dataset, model_filter=None):
    registry = json.loads((RUN_ROOT / "frozen_final.json").read_text(encoding="utf-8"))
    for arm in registry["held_out"]:
        model, variant = arm.split(":")
        if model_filter is not None and model not in model_filter:
            continue
        source = ROOT / "checkpoints/qwen_followup" / model / "source.json"
        if json.loads(source.read_text(encoding="utf-8")) != registry["planned_sources"][model]:
            raise RuntimeError(f"Checkpoint revision changed after freeze: {model}")
        inference(model, "held_out", variant)
        command("render")
    for arm in registry["all"]:
        model, variant = arm.split(":")
        inference(model, "all", variant)
        if variant != "unedited":
            from eval import read_predictions
            original = read_predictions(directory(model, "unedited", "all") / "predictions.jsonl")
        else:
            original = None
        result = score(dataset, model, variant, "held_out", baseline=original, input_population="all")
        directory(model, variant, "held_out").mkdir(parents=True, exist_ok=True)
        atomic_json(directory(model, variant, "held_out") / "metrics.json", result)


def wait_for_baselines():
    """Keep the continuation separate from an already running baseline suite."""
    log = RUN_ROOT / "suite_log.jsonl"
    announced = False
    while True:
        if log.exists():
            lines = log.read_text(encoding="utf-8").splitlines()
            complete = any(json.loads(line).get("completed_stage") == "baselines" for line in lines)
            if complete and all((directory(key, "unedited", "dev") / "metrics.json").is_file() for key in MODELS):
                return
        if not announced:
            print("Waiting for the current baseline suite to finish before starting edits.", flush=True)
            announced = True
        time.sleep(20)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("baselines", "dev", "prepare", "edit", "final", "finish", "complete"))
    parser.add_argument("--models", nargs="+", choices=tuple(MODELS))
    args = parser.parse_args()
    RUN_ROOT.mkdir(parents=True, exist_ok=True)
    if args.stage == "baselines":
        for model in args.models or MODELS:
            inference(model, "dev")
            command("render")
    elif args.stage == "dev":
        for model in ("base17", "qwen17", "bio17", "base06"):
            inference(model, "dev")
            command("render")
        # Evaluate the primary model's edit before the memory-heavy 4B run.
        evaluate_edit()
        inference("base4", "dev")
        command("render")
        event(RUN_ROOT / "suite_log.jsonl", completed_stage="baselines", models=list(MODELS))
    elif args.stage == "prepare":
        if not (RUN_ROOT / "base17/weight_edit/equivalence.json").exists():
            command("run", "base17", "--prepare-edit")
    elif args.stage == "edit":
        dataset = Dataset()
        original = score(dataset, "base17", "unedited", "dev")["overall"]
        evaluate_edit()
        edit = score(dataset, "base17", "gene_ablation", "dev")["overall"]
        if (edit["minority_accuracy"] > original["minority_accuracy"] and
            edit["intact_minus_shuffled"] > original["intact_minus_shuffled"]):
            for variant in ("unedited", "gene_ablation"):
                inference("base17", "guard", variant)
        command("analyze", "--freeze")
    elif args.stage == "final":
        finalize(Dataset())
    elif args.stage == "complete":
        dataset = Dataset()
        freeze(dataset, defer_scale_run=True)
        primary_models = tuple(key for key in MODELS if key != "base4")
        finalize(dataset, primary_models)
        for model in primary_models:
            command("likelihood", model)
            command("render")
        inference("base4", "dev")
        command("render")
        finalize(dataset, ("base4",))
        command("likelihood", "base4")
        command("render")
    else:
        wait_for_baselines()
        command("suite", "edit")
        command("render")
        command("suite", "final")
        command("render")
        for model in MODELS:
            command("likelihood", model)
        command("render")
    event(RUN_ROOT / "suite_log.jsonl", completed_stage=args.stage, models=args.models)


if __name__ == "__main__":
    main()
