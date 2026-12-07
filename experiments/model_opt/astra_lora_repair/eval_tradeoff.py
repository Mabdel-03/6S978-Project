"""Measure synthetic harness skill and native BioReason accuracy before repair."""
from __future__ import annotations

import argparse
from collections import defaultdict
from contextlib import nullcontext
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch
import transformers
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

from eval_control import build_examples, evaluate_condition, summarize as summarize_harness


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def paired_genome_interval(rows, base, adapter, draws=5000):
    clusters = defaultdict(list)
    for row, before, after in zip(rows, base, adapter, strict=True):
        clusters[row["genome_id"]].append(float(after) - float(before))
    values = [np.asarray(group) for group in clusters.values()]
    sampled = np.random.default_rng(0).integers(len(values), size=(draws, len(values)))
    sums = np.asarray([group.sum() for group in values])
    sizes = np.asarray([len(group) for group in values])
    return np.percentile(sums[sampled].sum(axis=1) / sizes[sampled].sum(axis=1), [2.5, 97.5]).tolist()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", type=Path, required=True)
    parser.add_argument("--control", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    sys.path[:0] = [str(args.stage), str(args.stage / "scripts")]
    from astra_native_eval import generate
    from eval import correct_vector, label_of, load_rows, populations
    from qwen_followup.run import atomic_json
    from wsp.model_inputs import InputBuilder

    args.out.mkdir(parents=True, exist_ok=False)
    checkpoint = args.stage / "checkpoints/runtime"
    source = args.stage / "checkpoints/qwen_followup/bio17"
    revision = json.loads((source / "source.json").read_text())
    proposal = json.loads((args.stage / "attempts/astra_attention/proposal.json").read_text())
    weight_hash = digest(checkpoint / "model.safetensors")
    cache_identity = json.loads((args.stage / "cache/evo2_raw/identity.json").read_text())
    expected_identity = json.loads((args.stage / "data/evo2_cache_identity.json").read_text())
    adapter_path = args.control / "sft-control-adapter"
    if revision != proposal["base"] or weight_hash != proposal["source_sha256"]:
        raise RuntimeError("BioReason does not match the pinned native evaluation checkpoint.")
    if cache_identity != expected_identity:
        raise RuntimeError("Evo2 cache identity differs from the frozen reference.")
    if not (checkpoint / "model.safetensors").samefile(
        args.control / "ckpts/bioreason-1.7b/model.safetensors"
    ):
        raise RuntimeError("The adapter's training base differs from the evaluation base.")

    rows = populations(load_rows())["dev"]
    if len(rows) != 96:
        raise RuntimeError("Expected 96 development queries.")
    n_per_skill, batch_size, token_limit = (1, 4, 8) if args.smoke else (64, 4, 2048)
    if args.smoke:
        rows = rows[:2]
    labels = json.loads((args.stage / "data/labels.json").read_text())
    examples = build_examples(n_per_skill)
    atomic_json(args.out / "manifest.json", {
        "base": revision, "base_sha256": weight_hash,
        "adapter_sha256": digest(adapter_path / "adapter_model.safetensors"),
        "adapter_config_sha256": digest(adapter_path / "adapter_config.json"),
        "projection_sha256": digest(checkpoint / "dna_projection.pt"),
        "split_sha256": digest(args.stage / "data/split_manifest.json"),
        "runner_sha256": digest(Path(__file__)),
        "harness_runner_sha256": digest(Path(__file__).with_name("eval_control.py")),
        "scorer_sha256": digest(args.stage / "eval.py"),
        "cache_identity": cache_identity, "queries": len(rows), "harness_tasks": len(examples),
        "native": {"population": "dev", "condition": "intact", "do_sample": False,
                   "batch_size": batch_size, "max_new_tokens": token_limit},
        "harness": {"do_sample": False, "max_new_tokens": 320, "attention_mask": True,
                    "seed_pattern": "heldout-eval-20261129|{task_type}"},
        "torch": torch.__version__, "transformers": transformers.__version__,
        "gpu": torch.cuda.get_device_name(), "dtype": "bfloat16",
    })
    torch.manual_seed(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    builder = InputBuilder(checkpoint=checkpoint)
    tokenizer = AutoTokenizer.from_pretrained(
        args.control / "ckpts/qwen3-1.7b", local_files_only=True
    )
    model = AutoModelForCausalLM.from_pretrained(
        checkpoint, dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True
    ).to("cuda")
    model.generation_config = GenerationConfig(bos_token_id=151643)
    model = PeftModel.from_pretrained(model, adapter_path, is_trainable=False, local_files_only=True).eval()
    model.requires_grad_(False)
    device = next(model.parameters()).device

    harness_rows = []
    for name, context in (("base", model.disable_adapter), ("adapter", nullcontext)):
        with context():
            harness_rows.extend(evaluate_condition(
                model, tokenizer, examples, name, args.out / "harness_predictions.jsonl", device
            ))
    harness = summarize_harness(harness_rows)
    atomic_json(args.out / "harness_summary.json", harness)

    scores = {}
    native = {}
    for name, context in (("base", model.disable_adapter), ("adapter", nullcontext)):
        records = []
        with context():
            for start in range(0, len(rows), batch_size):
                records.extend(generate(model, builder, rows[start:start + batch_size],
                                        "intact", {}, token_limit))
                atomic_json(args.out / f"native_{name}.json", records)
                if len(records) % 16 == 0 or len(records) == len(rows):
                    print(f"{name} native: {len(records)}/{len(rows)}", flush=True)
        predictions = {record["example_id"]: record["raw"] for record in records}
        scores[name] = correct_vector(rows, predictions, labels)
        minority = np.asarray([row["minority_label"] for row in rows], dtype=bool)
        native[name] = {
            "n": len(rows), "correct": int(scores[name].sum()),
            "accuracy": float(scores[name].mean()),
            "minority_n": int(minority.sum()), "minority_correct": int(scores[name][minority].sum()),
            "mapped": sum(label_of(value, labels) is not None for value in predictions.values()),
            "hit_token_limit": sum(record["hit_token_limit"] for record in records),
        }
    base, adapter = scores["base"], scores["adapter"]
    interval = paired_genome_interval(rows, base, adapter)
    harness_gain = sum(counts["correct"] for counts in harness["conditions"]["adapter"].values()) - sum(
        counts["correct"] for counts in harness["conditions"]["base"].values()
    )
    result = {
        "harness": harness, "native": native,
        "adapter_minus_base": {
            "harness_gain_correct": harness_gain,
            "intact_accuracy": float((adapter - base).mean()), "intact_accuracy_95": interval,
            "native_adapter_only": int(((adapter == 1) & (base == 0)).sum()),
            "native_base_only": int(((base == 1) & (adapter == 0)).sum()),
        },
        "advance_to_diagnosis": not args.smoke and harness_gain > 0 and interval[1] < 0,
    }
    atomic_json(args.out / "summary.json", result)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
