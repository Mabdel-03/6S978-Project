"""Measure DNA-shuffle sensitivity for the frozen repair and matched controls."""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, GenerationConfig


ARMS = ("base", "adapter", "target", "uniform", "random")
SHUFFLES = ("shuffle_0", "shuffle_1", "shuffle_2")


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def cluster_interval(rows, values, draws=5000):
    clusters = defaultdict(list)
    for row, value in zip(rows, values, strict=True):
        clusters[row["genome_id"]].append(float(value))
    groups = [np.asarray(group, dtype=np.float64) for group in clusters.values()]
    sampled = np.random.default_rng(0).integers(len(groups), size=(draws, len(groups)))
    sums = np.asarray([group.sum() for group in groups])
    sizes = np.asarray([len(group) for group in groups])
    estimates = sums[sampled].sum(axis=1) / sizes[sampled].sum(axis=1)
    return np.percentile(estimates, [2.5, 97.5]).tolist()


def load_records(path: Path, expected_ids: set[str]):
    records = json.loads(path.read_text(encoding="utf-8"))
    if len(records) != len(expected_ids):
        raise ValueError(f"Expected {len(expected_ids)} saved rows in {path}.")
    by_id = {record["example_id"]: record for record in records}
    if set(by_id) != expected_ids:
        raise ValueError(f"Saved row identifiers differ in {path}.")
    return by_id


def load_partial(path: Path, expected_ids_in_order: list[str]):
    records = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(records, list) or len(records) > len(expected_ids_in_order):
        raise ValueError(f"Invalid partial prediction file: {path}")
    actual = [record.get("example_id") for record in records]
    if actual != expected_ids_in_order[:len(records)]:
        raise ValueError(f"Saved rows are not a prefix of the scheduled order: {path}")
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", type=Path, required=True)
    parser.add_argument("--control", type=Path, required=True)
    parser.add_argument("--tradeoff", type=Path, required=True)
    parser.add_argument("--adapters", type=Path, required=True)
    parser.add_argument("--candidate-results", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=list(ARMS))
    parser.add_argument("--resume", action="store_true",
                        help="Resume only after validating the existing manifest and row order.")
    args = parser.parse_args()
    selected_arms = tuple(dict.fromkeys(args.arms))
    if "adapter" not in selected_arms:
        parser.error("Include adapter as the matched full-LoRA reference.")

    sys.path[:0] = [str(args.stage), str(args.stage / "scripts")]
    from astra_native_eval import generate
    from eval import correct_vector, label_of, populations
    from qwen_followup.benchmark import Dataset
    from qwen_followup.run import atomic_json
    from wsp.model_inputs import InputBuilder
    from wsp.runtime import ForwardLog

    comparison = json.loads((args.tradeoff / "summary.json").read_text())
    comparison_manifest = json.loads((args.tradeoff / "manifest.json").read_text())
    recipe_path = args.adapters / "recipe.json"
    recipe_hash = digest(recipe_path)
    recipe = json.loads(recipe_path.read_text())
    if recipe.get("provenance", {}).get("recipe_frozen_before_candidate_scoring") is not True:
        raise ValueError("The candidate recipe is not frozen before scoring.")
    if not comparison.get("advance_to_diagnosis"):
        raise ValueError("The matched comparison did not establish a repair target.")

    checkpoint = args.stage / "checkpoints/runtime"
    control_adapter = args.control / "sft-control-adapter"
    expected_assets = {
        "base_sha256": checkpoint / "model.safetensors",
        "adapter_sha256": control_adapter / "adapter_model.safetensors",
        "projection_sha256": checkpoint / "dna_projection.pt",
        "split_sha256": args.stage / "data/split_manifest.json",
    }
    for key, path in expected_assets.items():
        if digest(path) != comparison_manifest[key]:
            raise ValueError(f"The original comparison asset differs: {key}")

    settings = comparison_manifest["native"]
    if settings.get("condition") != "intact" or settings.get("do_sample") is not False:
        raise ValueError("Unexpected paired-comparison decoding settings.")
    dataset = Dataset()
    rows = dataset.populations["dev"]
    if len(rows) != 96 or comparison_manifest["queries"] != len(rows):
        raise ValueError("Expected the exact 96-query development split.")
    ids_in_order = [row["example_id"] for row in rows]
    ids = set(ids_in_order)
    labels = json.loads((args.stage / "data/labels.json").read_text())
    if labels != dataset.labels:
        raise ValueError("Scorer labels differ from the frozen Dataset labels.")

    baseline_paths = {
        "base": args.tradeoff / "native_base.json",
        "adapter": args.tradeoff / "native_adapter.json",
    }
    candidate_paths = {}
    for arm in ("target", "uniform", "random"):
        manifest_path = args.candidate_results / arm / "manifest.json"
        manifest = json.loads(manifest_path.read_text())
        adapter_path = args.adapters / arm
        if manifest["recipe_sha256"] != recipe_hash:
            raise ValueError(f"{arm}: recipe hash changed.")
        if manifest["weights_sha256"] != recipe["file_hashes"][arm]["adapter_model.safetensors"]:
            raise ValueError(f"{arm}: candidate weights differ from the frozen recipe.")
        if manifest["tradeoff_manifest_sha256"] != digest(args.tradeoff / "manifest.json"):
            raise ValueError(f"{arm}: baseline comparison manifest changed.")
        if manifest["native"] != settings:
            raise ValueError(f"{arm}: native evaluation settings changed.")
        candidate_paths[arm] = adapter_path
    paths = {**baseline_paths, **{
        arm: args.candidate_results / arm / "native.json"
        for arm in ("target", "uniform", "random")
    }}
    intact_records = {
        arm: load_records(path, ids) for arm, path in paths.items()
    }
    intact_hits = {
        arm: correct_vector(
            rows, {key: record["raw"] for key, record in record_map.items()}, labels
        ).astype(np.float64)
        for arm, record_map in intact_records.items()
    }

    new_manifest = {
        "arms": list(selected_arms), "shuffles": list(SHUFFLES),
        "recipe_sha256": recipe_hash,
        "runner_sha256": digest(Path(__file__)),
        "tradeoff_manifest_sha256": digest(args.tradeoff / "manifest.json"),
        "candidate_manifests": {
            arm: digest(args.candidate_results / arm / "manifest.json")
            for arm in ("target", "uniform", "random")
        },
        "baseline_native_settings": settings,
        "shuffle_batch_size": settings["batch_size"],
        "max_new_tokens": settings["max_new_tokens"],
        "queries": len(rows), "dtype": "bfloat16", "gpu": torch.cuda.get_device_name(),
        "no_dna_condition": "Not included; the native protocol's frozen conditions are intact and three matched shuffles.",
    }
    manifest_path = args.out / "manifest.json"
    if args.out.exists():
        if not args.resume or not manifest_path.is_file():
            raise FileExistsError(f"Output directory exists without explicit verified resume: {args.out}")
        old_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        for key, value in new_manifest.items():
            if key != "runner_sha256" and old_manifest.get(key) != value:
                raise ValueError(f"Resume manifest differs for {key}.")
        history = old_manifest.get("resume_runners_sha256", [])
        old_hashes = [old_manifest.get("runner_sha256"), *history]
        old_manifest["resume_runners_sha256"] = sorted(
            {item for item in (*old_hashes, new_manifest["runner_sha256"]) if item}
        )
        atomic_json(manifest_path, old_manifest)
    else:
        args.out.mkdir(parents=True, exist_ok=False)
        atomic_json(manifest_path, new_manifest)

    torch.manual_seed(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    results = {}
    for arm in selected_arms:
        condition_paths = {condition: args.out / f"{arm}_{condition}.json"
                           for condition in SHUFFLES}
        existing = {
            condition: load_partial(path, ids_in_order) if path.is_file() else []
            for condition, path in condition_paths.items()
        }
        needs_generation = any(len(records) < len(rows) for records in existing.values())
        if needs_generation:
            print(f"Loading {arm} for the remaining DNA shuffles.", flush=True)
            model = AutoModelForCausalLM.from_pretrained(
                checkpoint, dtype=torch.bfloat16, attn_implementation="sdpa",
                local_files_only=True,
            ).to("cuda").eval()
            model.generation_config = GenerationConfig(bos_token_id=151643)
            if arm != "base":
                adapter_path = control_adapter if arm == "adapter" else candidate_paths[arm]
                model = PeftModel.from_pretrained(
                    model, adapter_path, is_trainable=False, local_files_only=True
                ).eval()
            model.requires_grad_(False)
            builder = InputBuilder(checkpoint=checkpoint)
            log = ForwardLog(args.out)
        shuffle_hits = {}
        shuffle_summaries = {}
        for condition in SHUFFLES:
            path = condition_paths[condition]
            records = existing[condition]
            if len(records) < len(rows):
                with log.run(
                    phase="edit", population="dev", condition=condition,
                    n_queries=len(rows), candidate=arm,
                    purpose="Frozen paired DNA-shuffle specificity evaluation",
                ):
                    for start in range(len(records), len(rows), settings["batch_size"]):
                        records.extend(generate(
                            model, builder, rows[start:start + settings["batch_size"]],
                            condition, {}, settings["max_new_tokens"],
                        ))
                        atomic_json(path, records)
                        if len(records) % 16 == 0 or len(records) == len(rows):
                            print(f"{arm} {condition}: {len(records)}/{len(rows)}", flush=True)
            elif args.resume:
                print(f"Reusing verified {arm} {condition}: {len(records)}/{len(rows)}", flush=True)
            by_id = load_records(path, ids)
            hits = correct_vector(
                rows, {key: record["raw"] for key, record in by_id.items()}, labels
            ).astype(np.float64)
            shuffle_hits[condition] = hits
            minority = np.asarray([row["minority_label"] for row in rows], dtype=bool)
            shuffle_summaries[condition] = {
                "n": len(rows), "correct": int(hits.sum()),
                "minority_n": int(minority.sum()),
                "minority_correct": int(hits[minority].sum()),
                "mapped": sum(label_of(value, labels) is not None
                              for value in (record["raw"] for record in by_id.values())),
                "hit_token_limit": sum(record["hit_token_limit"] for record in by_id.values()),
                "sha256": digest(path),
            }

        mean_shuffle = np.mean(np.stack(list(shuffle_hits.values())), axis=0)
        gap = intact_hits[arm] - mean_shuffle
        intact_minority = np.asarray([row["minority_label"] for row in rows], dtype=bool)
        results[arm] = {
            "intact": {
                "n": len(rows), "correct": int(intact_hits[arm].sum()),
                "minority_correct": int(intact_hits[arm][intact_minority].sum()),
                "sha256": digest(paths[arm]),
            },
            "shuffles": shuffle_summaries,
            "mean_shuffled_correct_per_96": float(mean_shuffle.sum()),
            "mean_shuffled_accuracy": float(mean_shuffle.mean()),
            "intact_minus_mean_shuffled_accuracy": float(gap.mean()),
            "intact_minus_mean_shuffled_accuracy_95": cluster_interval(rows, gap),
        }
        if needs_generation:
            del builder, model, log
            torch.cuda.empty_cache()

    gap_arrays = {}
    for arm in selected_arms:
        per_condition = []
        for condition in SHUFFLES:
            records = json.loads((args.out / f"{arm}_{condition}.json").read_text())
            by_id = {record["example_id"]: record["raw"] for record in records}
            per_condition.append(correct_vector(rows, by_id, labels).astype(np.float64))
        gap_arrays[arm] = intact_hits[arm] - np.mean(np.stack(per_condition), axis=0)
    gap_changes = {}
    for arm in (item for item in selected_arms if item != "adapter"):
        change = gap_arrays[arm] - gap_arrays["adapter"]
        gap_changes[arm] = {
            "versus_full_adapter": float(change.mean()),
            "versus_full_adapter_95": cluster_interval(rows, change),
        }

    result = {
        "results": results,
        "gap_change_vs_full_adapter": gap_changes,
        "interpretation_limit": (
            "Development-set evidence only. Shuffles assess robustness to the three frozen DNA permutations. "
            "They do not establish generalization or clinical utility. No no-DNA native condition was run."
        ),
    }
    atomic_json(args.out / "summary.json", result)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
