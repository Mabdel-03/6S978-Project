"""Decode native same-text swaps and compare them with the donor's intact run."""
from __future__ import annotations

import argparse
from contextlib import nullcontext
import json
from pathlib import Path
import sys

import numpy as np
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, GenerationConfig

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", type=Path, required=True)
    parser.add_argument("--control", type=Path, required=True)
    parser.add_argument("--intact", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    sys.path[:0] = [str(args.stage), str(args.stage / "scripts")]
    from astra_native_eval import generate
    from eval import bioposttrain_correct, label_of
    from qwen_followup.benchmark import Dataset, sha_file
    from qwen_followup.run import atomic_json
    from wsp.model_inputs import InputBuilder
    from wsp.runtime import ForwardLog

    manifest = json.loads((args.intact / "manifest.json").read_text())
    checkpoint = args.stage / "checkpoints/runtime"
    adapter_path = args.control / "sft-control-adapter"
    expected_hashes = {
        "base_sha256": checkpoint / "model.safetensors",
        "adapter_sha256": adapter_path / "adapter_model.safetensors",
        "adapter_config_sha256": adapter_path / "adapter_config.json",
        "projection_sha256": checkpoint / "dna_projection.pt",
        "split_sha256": args.stage / "data/split_manifest.json",
    }
    if any(sha_file(path) != manifest[name] for name, path in expected_hashes.items()):
        raise ValueError("The swap run differs from the intact run's model or split.")
    settings = manifest["native"]
    if manifest["queries"] != 96 or settings != {
        "population": "dev", "condition": "intact", "do_sample": False,
        "batch_size": 4, "max_new_tokens": 2048,
    }:
        raise ValueError("Expected the full paired intact run settings.")

    args.out.mkdir(parents=True, exist_ok=False)
    dataset = Dataset()
    pairs = list(dataset.swaps(dataset.populations["dev"]))
    if len(pairs) != 79:
        raise ValueError("Expected 79 directed same-text pairs.")
    donor_rows = [{**donor, "question": recipient["question"]} for recipient, donor in pairs]
    labels = dataset.labels
    torch.manual_seed(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    builder = InputBuilder(checkpoint=checkpoint)
    model = AutoModelForCausalLM.from_pretrained(
        checkpoint, dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True
    ).to("cuda")
    model.generation_config = GenerationConfig(bos_token_id=151643)
    model = PeftModel.from_pretrained(model, adapter_path, is_trainable=False, local_files_only=True).eval()
    model.requires_grad_(False)
    log = ForwardLog(args.out)
    results = {}
    for name, context in (("base", model.disable_adapter), ("adapter", nullcontext)):
        intact_path = args.intact / f"native_{name}.json"
        intact = {row["example_id"]: row for row in json.loads(intact_path.read_text())}
        records = []
        with context(), log.run(
            phase="diagnosis", population="dev", condition="same_text_swap", n_queries=len(pairs),
            candidate=name, purpose="Re-decode the donor's DNA under the recipient's identical text",
        ):
            for start in range(0, len(pairs), settings["batch_size"]):
                patch = donor_rows[start:start + settings["batch_size"]]
                outputs = generate(model, builder, patch, "intact", {}, settings["max_new_tokens"])
                for position, output in enumerate(outputs, start):
                    recipient, donor = pairs[position]
                    prior = intact[donor["example_id"]]
                    for key in ("text_token_sha256", "dna_sequence_sha256", "dna_tensor_sha256", "n_prompt_tokens"):
                        if output[key] != prior[key]:
                            raise ValueError(f"Swap and intact donor input differ for {key}.")
                    generated = output["raw"]
                    own_correct = bioposttrain_correct(intact[recipient["example_id"]]["raw"],
                                                       recipient["answer"], labels)
                    donor_correct = bioposttrain_correct(generated, donor["answer"], labels)
                    records.append({
                        "recipient": recipient["example_id"], "donor": donor["example_id"],
                        "intact_correct": own_correct, "donor_correct": donor_correct,
                        "both": own_correct and donor_correct,
                        "keeps_recipient_label": bioposttrain_correct(generated, recipient["answer"], labels),
                        "matches_prior_donor_label": label_of(generated, labels) == label_of(prior["raw"], labels),
                        "matches_prior_donor_text": generated == prior["raw"],
                        "hit_token_limit": output["hit_token_limit"],
                    })
                atomic_json(args.out / f"{name}.json", records)
                if len(records) % 16 == 0 or len(records) == len(pairs):
                    print(f"{name} swaps: {len(records)}/{len(pairs)}", flush=True)
        results[name] = {"pairs": len(records), **{
            key: sum(row[key] for row in records) for key in records[0] if key not in {"recipient", "donor"}
        }}
        results[name]["intact_predictions_sha256"] = sha_file(intact_path)

    # Both endpoint genomes enter the same paired resample.
    from audit_native_edits import swap_change_interval

    def successes(name):
        return np.asarray([row["both"] for row in json.loads((args.out / f"{name}.json").read_text())], dtype=int)

    difference = successes("adapter") - successes("base")
    results["adapter_minus_base"] = {"both_sides_accuracy": float(difference.mean()),
                                     "both_sides_accuracy_95": swap_change_interval(pairs, difference)}
    atomic_json(args.out / "summary.json", results)
    print(json.dumps(results, indent=2), flush=True)


if __name__ == "__main__":
    main()
