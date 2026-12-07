"""Evaluate the original, two frozen edits and their controls on native development inputs."""
import argparse
import hashlib
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from astra_local_eval import ARMS, install_arm, predictions_for
from astra_attention_edits import OUTPUT, SOURCE, SPECS, read_json
from eval import CONDITIONS, bootstrap_intervals, load_rows, metrics, populations
from qwen_followup.run import atomic_json
from scripts.run_hf_inference import conflict_donors
from wsp.model_inputs import InputBuilder
from wsp.runtime import ForwardLog

import torch
import transformers
from transformers import AutoModelForCausalLM, GenerationConfig


def generate(model, builder, rows, condition, donors, token_limit):
    inputs = [builder.build(row, condition, donors.get(row["example_id"])) for row in rows]
    width = max(len(ids) for ids, *_ in inputs)
    device = model.device
    ids = torch.full((len(rows), width), 151643, device=device, dtype=torch.long)
    attention_mask = torch.zeros_like(ids)
    embeddings = torch.zeros((len(rows), width, model.config.hidden_size), device=device, dtype=model.dtype)
    for index, (tokens, vectors, *_rest) in enumerate(inputs):
        ids[index, -len(tokens):] = tokens
        attention_mask[index, -len(tokens):] = 1
        embeddings[index, -len(tokens):] = vectors
    config = GenerationConfig(do_sample=False, max_new_tokens=token_limit, pad_token_id=151643,
                              eos_token_id=[151643, 151645], use_cache=True)
    with torch.inference_mode():
        outputs = model.generate(input_ids=ids, inputs_embeds=embeddings, attention_mask=attention_mask,
                                 generation_config=config)
    records = []
    for row, tokens, (_, _, _, _, meta) in zip(rows, outputs[:, width:].tolist(), inputs, strict=True):
        end = next((index for index, token in enumerate(tokens) if token in (151643, 151645)), len(tokens))
        records.append({"example_id": row["example_id"], "condition": condition, **meta,
                        "raw": builder.tokenizer.decode(tokens[:end], skip_special_tokens=True),
                        "generated_tokens": end, "hit_token_limit": end == token_limit})
    return records


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "checkpoints/runtime")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--batch-size", type=int, default=4)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive.")
    torch.manual_seed(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    all_rows = load_rows()
    rows = populations(all_rows)["dev"]
    if len(rows) != 96:
        raise RuntimeError("Expected the frozen 96-query development split.")
    if args.smoke:
        rows = rows[:2]
    conditions = ("intact",) if args.smoke else (*CONDITIONS, "conflict")
    assignments = conflict_donors(all_rows) if not args.smoke else {}
    labels = read_json(ROOT / "data/labels.json")
    destination = ROOT / "runs/astra_attention" / ("native_smoke" if args.smoke else "native_dev")
    destination.mkdir(parents=True, exist_ok=True)
    token_limit = 8 if args.smoke else 2048
    proposal = read_json(OUTPUT / "proposal.json")
    weights = args.checkpoint / "model.safetensors"
    source_weights = SOURCE / weights.name
    if not weights.samefile(source_weights) or sha(source_weights) != proposal["source_sha256"]:
        raise RuntimeError("Base weights differ from the frozen edit source.")
    expected = read_json(ROOT / "data/evo2_cache_identity.json")
    cache_identity = read_json(ROOT / "cache/evo2_raw/identity.json")
    if cache_identity != expected:
        raise RuntimeError("Evo2 cache identity differs from the original study.")
    manifest = {
        "interface": "Native cached Evo2 embeddings", "queries": len(rows), "conditions": list(conditions),
        "batch_size": args.batch_size, "token_limit": token_limit, "dtype": "bfloat16",
        "backend": "Transformers SDPA", "torch": torch.__version__, "transformers": transformers.__version__,
        "gpu": torch.cuda.get_device_name(), "proposal_sha256": sha(OUTPUT / "proposal.json"),
        "runner_sha256": sha(Path(__file__)), "scorer_sha256": sha(ROOT / "eval.py"),
        "split_sha256": sha(ROOT / "data/split_manifest.json"), "cache_identity": cache_identity,
        "delta_sha256": {name: sha(OUTPUT / arm[0] / f"{arm[1]}.pt") for name, arm in ARMS.items() if arm},
    }
    run_path = destination / "run.json"
    if run_path.exists() and read_json(run_path) != manifest:
        raise RuntimeError("The saved run uses different settings.")
    atomic_json(run_path, manifest)
    builder = InputBuilder(checkpoint=args.checkpoint)
    model = AutoModelForCausalLM.from_pretrained(args.checkpoint, dtype=torch.bfloat16,
                                                attn_implementation="sdpa", local_files_only=True).to("cuda").eval()
    # Transformers 5 merges unset options from the model's generation config.
    # Use library defaults instead of inheriting the checkpoint's sampling settings.
    model.generation_config = GenerationConfig(bos_token_id=151643)
    model.requires_grad_(False)
    expected_ids = {row["example_id"] for row in rows}
    baseline = None
    results = {}
    for name, arm in ARMS.items():
        print(f"{name}: starting", flush=True)
        folder = destination / name
        folder.mkdir(exist_ok=True)
        records = []
        with install_arm(model, arm):
            for condition in conditions:
                path = folder / f"{condition}.json"
                condition_rows = read_json(path) if path.exists() else []
                count = len(condition_rows)
                if [record["example_id"] for record in condition_rows] != [row["example_id"] for row in rows[:count]] or (
                    count != len(rows) and count % args.batch_size
                ):
                    raise RuntimeError("Saved native rows differ from the scheduled query order.")
                if count < len(rows):
                    donors = assignments if condition == "conflict" else {}
                    phase = "baseline" if arm is None else "edit"
                    attempt = None if arm is None else tuple(SPECS).index(arm[0]) + 1
                    with ForwardLog(destination).run(
                        phase=phase, population="dev", condition=condition, n_queries=len(rows) - count,
                        candidate=name, attempt=attempt, purpose="Astra native evaluation",
                    ):
                        for start in range(count, len(rows), args.batch_size):
                            condition_rows.extend(generate(
                                model, builder, rows[start:start + args.batch_size], condition, donors, token_limit,
                            ))
                            atomic_json(path, condition_rows)
                            if len(condition_rows) % 16 == 0 or len(condition_rows) == len(rows):
                                print(f"{name} {condition}: {len(condition_rows)}/{len(rows)}", flush=True)
                records.extend(condition_rows)
        predictions = predictions_for(records, conditions, expected_ids)
        results[name] = {"queries": len(rows)}
        if not args.smoke:
            if arm is None:
                baseline = predictions
            results[name].update({
                "overall": metrics(rows, predictions, labels),
                "bootstrap_95": bootstrap_intervals(rows, predictions, labels, None if arm is None else baseline),
            })
        atomic_json(folder / "metrics.json", results[name])
    atomic_json(destination / "summary.json", results)


if __name__ == "__main__":
    main()
