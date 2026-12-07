"""Score the frozen arms after replacing Evo2 vectors with DNA-pad embeddings."""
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


class NoDNAInputBuilder:
    """Keep the native prompt and lengths, but use learned DNA-pad embeddings."""

    def __init__(self, builder):
        self.builder = builder
        self.tokenizer = builder.tokenizer

    def build(self, row, condition="no_dna", text_row=None):
        if condition != "no_dna":
            raise ValueError(f"Unexpected no-DNA condition: {condition}")
        ids, embedded, mask, projected, metadata = self.builder.build(
            row, "intact", text_row
        )
        if not bool(mask.any().item()):
            raise ValueError("Native prompt has no DNA-pad positions to ablate.")
        if ids[mask].unique().numel() != 1:
            raise ValueError("DNA placeholder positions use multiple token IDs.")
        neutral = self.builder.embedding(ids)[mask].contiguous()
        embedded = embedded.clone()
        embedded[mask] = neutral
        metadata = dict(metadata)
        metadata["dna_tensor_sha256"] = hashlib.sha256(
            neutral.view(torch.uint16).cpu().numpy().tobytes()
        ).hexdigest()
        metadata["dna_input_ablation"] = (
            "Evo2 projected vectors replaced by learned <|dna_pad|> token embeddings; "
            "native placeholder positions and lengths retained."
        )
        return ids, embedded, mask, projected, metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", type=Path, required=True)
    parser.add_argument("--control", type=Path, required=True)
    parser.add_argument("--tradeoff", type=Path, required=True)
    parser.add_argument("--adapters", type=Path, required=True)
    parser.add_argument("--candidate-results", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--arms", nargs="+", choices=ARMS,
                        default=["adapter", "uniform"])
    args = parser.parse_args()
    selected_arms = tuple(dict.fromkeys(args.arms))
    if not {"adapter", "uniform"}.issubset(selected_arms):
        parser.error("Include both adapter and uniform for the matched no-DNA comparison.")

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
    ids = {row["example_id"] for row in rows}
    labels = json.loads((args.stage / "data/labels.json").read_text())
    if labels != dataset.labels:
        raise ValueError("Scorer labels differ from the frozen Dataset labels.")

    baseline_paths = {
        "base": args.tradeoff / "native_base.json",
        "adapter": args.tradeoff / "native_adapter.json",
    }
    candidate_paths = {}
    for arm in ("target", "uniform", "random"):
        manifest = json.loads((args.candidate_results / arm / "manifest.json").read_text())
        adapter_path = args.adapters / arm
        if manifest["recipe_sha256"] != recipe_hash:
            raise ValueError(f"{arm}: recipe hash changed.")
        if manifest["weights_sha256"] != recipe["file_hashes"][arm]["adapter_model.safetensors"]:
            raise ValueError(f"{arm}: candidate weights differ from the frozen recipe.")
        if manifest["tradeoff_manifest_sha256"] != digest(args.tradeoff / "manifest.json"):
            raise ValueError(f"{arm}: comparison manifest changed.")
        if manifest["native"] != settings:
            raise ValueError(f"{arm}: native evaluation settings changed.")
        candidate_paths[arm] = adapter_path
    intact_paths = {**baseline_paths, **{
        arm: args.candidate_results / arm / "native.json"
        for arm in ("target", "uniform", "random")
    }}
    intact_records = {arm: load_records(path, ids) for arm, path in intact_paths.items()}
    intact_predictions = {
        arm: {key: record["raw"] for key, record in mapping.items()}
        for arm, mapping in intact_records.items()
    }
    intact_hits = {
        arm: correct_vector(rows, predictions, labels).astype(np.float64)
        for arm, predictions in intact_predictions.items()
    }

    args.out.mkdir(parents=True, exist_ok=False)
    atomic_json(args.out / "manifest.json", {
        "arms": list(selected_arms), "condition": "no_dna",
        "recipe_sha256": recipe_hash,
        "runner_sha256": digest(Path(__file__)),
        "tradeoff_manifest_sha256": digest(args.tradeoff / "manifest.json"),
        "candidate_manifests": {
            arm: digest(args.candidate_results / arm / "manifest.json")
            for arm in ("target", "uniform", "random")
        },
        "baseline_native_settings": settings,
        "batch_size": settings["batch_size"], "max_new_tokens": settings["max_new_tokens"],
        "queries": len(rows), "dtype": "bfloat16", "gpu": torch.cuda.get_device_name(),
        "definition": (
            "Preserve the native prompt, special DNA-pad positions, and position lengths; "
            "replace every projected Evo2 vector with the frozen decoder's learned embedding "
            "for that <|dna_pad|> token. This removes sequence content but retains length cues."
        ),
        "out_of_distribution_risk": (
            "Repeated learned placeholder embeddings are not a natural DNA representation. "
            "Interpret this as a controlled no-sequence-content ablation."
        ),
    })

    torch.manual_seed(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    results = {}
    gap_arrays = {}
    for arm in selected_arms:
        print(f"Loading {arm} for the no-DNA ablation.", flush=True)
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
        builder = NoDNAInputBuilder(InputBuilder(checkpoint=checkpoint))
        output_path = args.out / f"{arm}_no_dna.json"
        records = []
        log = ForwardLog(args.out)
        with log.run(
            phase="edit", population="dev", condition="no_dna",
            n_queries=len(rows), candidate=arm,
            purpose="Frozen native-prompt DNA-content ablation",
        ):
            for start in range(0, len(rows), settings["batch_size"]):
                records.extend(generate(
                    model, builder, rows[start:start + settings["batch_size"]],
                    "no_dna", {}, settings["max_new_tokens"],
                ))
                atomic_json(output_path, records)
                if len(records) % 16 == 0 or len(records) == len(rows):
                    print(f"{arm} no_dna: {len(records)}/{len(rows)}", flush=True)

        by_id = load_records(output_path, ids)
        predictions = {key: record["raw"] for key, record in by_id.items()}
        no_dna_hits = correct_vector(rows, predictions, labels).astype(np.float64)
        minority = np.asarray([row["minority_label"] for row in rows], dtype=bool)
        gap = intact_hits[arm] - no_dna_hits
        gap_arrays[arm] = gap
        results[arm] = {
            "intact": {
                "n": len(rows), "correct": int(intact_hits[arm].sum()),
                "minority_correct": int(intact_hits[arm][minority].sum()),
                "sha256": digest(intact_paths[arm]),
            },
            "no_dna": {
                "n": len(rows), "correct": int(no_dna_hits.sum()),
                "minority_correct": int(no_dna_hits[minority].sum()),
                "mapped": sum(label_of(value, labels) is not None for value in predictions.values()),
                "hit_token_limit": sum(record["hit_token_limit"] for record in by_id.values()),
                "sha256": digest(output_path),
            },
            "intact_minus_no_dna_accuracy": float(gap.mean()),
            "intact_minus_no_dna_accuracy_95": cluster_interval(rows, gap),
        }
        del builder, model, log
        torch.cuda.empty_cache()

    gap_change = {}
    for arm in (item for item in selected_arms if item != "adapter"):
        difference = gap_arrays[arm] - gap_arrays["adapter"]
        gap_change[arm] = {
            "versus_full_adapter": float(difference.mean()),
            "versus_full_adapter_95": cluster_interval(rows, difference),
        }
    result = {
        "results": results,
        "intact_minus_no_dna_change_vs_full_adapter": gap_change,
        "interpretation_limit": (
            "Development-set evidence only. The neutral <|dna_pad|> embedding removes sequence content "
            "while retaining native positions and lengths. It is an artificial ablation, not a substitute "
            "for a fresh genome-disjoint confirmation set."
        ),
    }
    atomic_json(args.out / "summary.json", result)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
