"""Score the frozen targeted edit and two controls against the paired comparison."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

from eval_control import build_examples, evaluate_condition
from eval_tradeoff import digest, paired_genome_interval


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", type=Path, required=True)
    parser.add_argument("--control", type=Path, required=True)
    parser.add_argument("--tradeoff", type=Path, required=True)
    parser.add_argument("--adapters", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--arm", choices=("target", "uniform", "random"), required=True)
    args = parser.parse_args()
    sys.path[:0] = [str(args.stage), str(args.stage / "scripts")]
    from astra_native_eval import generate
    from eval import correct_vector, label_of
    from qwen_followup.benchmark import Dataset
    from qwen_followup.analyze import swap_results
    from qwen_followup.run import atomic_json
    from wsp.model_inputs import InputBuilder
    from wsp.runtime import ForwardLog

    comparison = json.loads((args.tradeoff / "summary.json").read_text())
    manifest = json.loads((args.tradeoff / "manifest.json").read_text())
    source_adapter = args.control / "sft-control-adapter/adapter_model.safetensors"
    checkpoint = args.stage / "checkpoints/runtime"
    expected = {
        "base_sha256": checkpoint / "model.safetensors",
        "adapter_sha256": source_adapter,
        "projection_sha256": checkpoint / "dna_projection.pt",
        "split_sha256": args.stage / "data/split_manifest.json",
    }
    if any(digest(path) != manifest[key] for key, path in expected.items()):
        raise ValueError("Candidates must use the original comparison's exact assets.")
    if not comparison["advance_to_diagnosis"]:
        raise ValueError("The original adapter did not establish a repair target.")
    settings = manifest["native"]
    dataset = Dataset()
    rows = dataset.populations["dev"]
    labels = dataset.labels
    if len(rows) != 96 or manifest["queries"] != len(rows) or settings["condition"] != "intact":
        raise ValueError("Expected the 96-query development split.")

    args.out.mkdir(parents=True, exist_ok=False)
    path = args.adapters / args.arm
    weights = path / "adapter_model.safetensors"
    atomic_json(args.out / "manifest.json", {
        "arm": args.arm, "recipe_sha256": digest(args.adapters / "recipe.json"),
        "runner_sha256": digest(Path(__file__)), "weights_sha256": digest(weights),
        "config_sha256": digest(path / "adapter_config.json"),
        "tradeoff_manifest_sha256": digest(args.tradeoff / "manifest.json"),
        "native": settings, "harness": manifest["harness"], "gpu": torch.cuda.get_device_name(),
    })
    torch.manual_seed(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    builder = InputBuilder(checkpoint=checkpoint)
    model = AutoModelForCausalLM.from_pretrained(
        checkpoint, dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True
    ).to("cuda")
    model.generation_config = GenerationConfig(bos_token_id=151643)
    model = PeftModel.from_pretrained(model, path, is_trainable=False, local_files_only=True).eval()
    model.requires_grad_(False)
    tokenizer = AutoTokenizer.from_pretrained(args.control / "ckpts/qwen3-1.7b", local_files_only=True)
    log = ForwardLog(args.out)

    task_count = manifest["harness_tasks"]
    examples = build_examples(task_count // 2)
    with log.run(phase="edit", population="dev", condition="harness", n_queries=len(examples),
                 candidate=args.arm, purpose="Frozen candidate synthetic harness evaluation"):
        harness = evaluate_condition(model, tokenizer, examples, args.arm,
                                     args.out / "harness.jsonl", next(model.parameters()).device)
    harness_correct, harness_valid = sum(row["correct"] for row in harness), sum(row["valid"] for row in harness)
    atomic_json(args.out / "harness_summary.json", {"n": len(harness), "correct": harness_correct,
                                                  "valid": harness_valid})

    records = []
    batch_size = settings["batch_size"]
    with log.run(phase="edit", population="dev", condition="intact", n_queries=len(rows),
                 candidate=args.arm, purpose="Frozen candidate native disease evaluation"):
        for start in range(0, len(rows), batch_size):
            records.extend(generate(model, builder, rows[start:start + batch_size],
                                    "intact", {}, settings["max_new_tokens"]))
            atomic_json(args.out / "native.json", records)
            if len(records) % 16 == 0 or len(records) == len(rows):
                print(f"{args.arm} native: {len(records)}/{len(rows)}", flush=True)
    predictions = {record["example_id"]: record["raw"] for record in records}
    hits = correct_vector(rows, predictions, labels)
    minority = np.asarray([row["minority_label"] for row in rows], dtype=bool)
    old_predictions = {
        record["example_id"]: record["raw"]
        for record in json.loads((args.tradeoff / "native_adapter.json").read_text())
    }
    old = correct_vector(rows, old_predictions, labels)
    native_correct = int(hits.sum())
    base_native = comparison["native"]["base"]["correct"]
    full_native = comparison["native"]["adapter"]["correct"]
    native_fraction = (native_correct - full_native) / (base_native - full_native)
    harness_counts = comparison["harness"]["conditions"]
    base_harness = sum(skill["correct"] for skill in harness_counts["base"].values())
    full_harness = sum(skill["correct"] for skill in harness_counts["adapter"].values())
    harness_fraction = (harness_correct - base_harness) / (full_harness - base_harness)
    summary = {
        "arm": args.arm,
        "native": {"n": len(rows), "correct": native_correct, "minority_n": int(minority.sum()),
                   "minority_correct": int(hits[minority].sum()),
                   "mapped": sum(label_of(value, labels) is not None for value in predictions.values()),
                   "hit_token_limit": sum(record["hit_token_limit"] for record in records),
                   "intact_gain_vs_full_95": paired_genome_interval(rows, old, hits),
                   "same_text_diagnostic": swap_results(dataset, rows, predictions)},
        "harness": {"n": len(harness), "correct": harness_correct, "valid": harness_valid},
        "native_loss_recovered": native_fraction, "harness_gain_retained": harness_fraction,
        "practical_thresholds_met": native_fraction >= 0.5 and harness_fraction >= 0.8,
    }
    atomic_json(args.out / "summary.json", summary)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
