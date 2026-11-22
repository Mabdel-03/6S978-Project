"""Budgeted greedy BioReason generation; never displays individual generations."""
import os
os.environ["BIOREASON_USE_VORTEX_PYTORCH_LINEAR"] = "1"
os.environ["TORCHDYNAMO_DISABLE"] = "1"
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import argparse
import hashlib
import json
import random
import time
import torch
import numpy as np
from transformers import AutoModelForCausalLM, GenerationConfig
from wsp.model_inputs import InputBuilder
from wsp.runtime import ForwardLog
from eval import load_rows, populations, accuracy


def conflict_donors(all_rows):
    pools = populations(all_rows)
    pools["background"] = [r for r in all_rows if not r["genome_dependent"] and r["genome_partition"] != "held_out"]
    rng = random.Random(20260812)
    donors = {}
    for row in sorted(all_rows, key=lambda r: r["example_id"]):
        pool = pools[row["genome_partition"]] if row["genome_dependent"] else pools["background"]
        choices = [r for r in pool if r["answer"] != row["answer"] and r["question"] != row["question"]]
        if not choices:
            raise RuntimeError("No valid conflicting-text donor in the permitted partition.")
        donors[row["example_id"]] = rng.choice(choices)
    return donors


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--population", choices=("dev", "held_out", "all", "guard"), required=True)
    parser.add_argument("--phase", choices=("baseline", "diagnosis", "edit", "final"), required=True)
    parser.add_argument("--conditions", default="intact,shuffle_0,shuffle_1,shuffle_2,conflict")
    parser.add_argument("--candidate", default="original")
    parser.add_argument("--attempt", type=int)
    parser.add_argument("--projection")
    parser.add_argument("--checkpoint")
    parser.add_argument("--output", required=True)
    parser.add_argument("--chunk-size", type=int, default=12)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    conditions = args.conditions.split(",")
    if not set(conditions) <= {"intact", "shuffle_0", "shuffle_1", "shuffle_2", "conflict"}:
        raise ValueError("Unknown condition.")
    if args.candidate != "original" and args.attempt is None:
        raise ValueError("Edited candidates require an attempt number.")
    if args.candidate != "original" and args.phase != "final" and args.population not in ("dev", "guard"):
        raise ValueError("Development cannot access held-out or full data.")
    if args.population == "guard" and conditions != ["intact"]:
        raise ValueError("Guard may expose only intact aggregate accuracy.")
    if args.limit and (args.population != "dev" or args.phase == "final"):
        raise ValueError("Small setup probes are restricted to dev.")
    output = Path(args.output)
    if output.exists():
        raise ValueError("Output already exists; inspect the log rather than silently rerunning.")
    all_rows = load_rows()
    rows = populations(all_rows)[args.population]
    if args.limit:
        rows = rows[:args.limit]
    donors = conflict_donors(all_rows) if "conflict" in conditions else None
    labels = json.loads((ROOT / "data/labels.json").read_text())
    builder = InputBuilder(checkpoint=args.checkpoint, projection=args.projection)
    torch.manual_seed(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    model = AutoModelForCausalLM.from_pretrained(builder.checkpoint, dtype=torch.bfloat16,
                                                attn_implementation="sdpa").to("cuda").eval()
    model.requires_grad_(False)
    generation = GenerationConfig(do_sample=False, num_beams=1, max_new_tokens=2048,
                                  pad_token_id=151643, eos_token_id=[151645, 151643], use_cache=True)
    captured = {}
    def save_layer(layer_index):
        def hook(module, inputs, value):
            hidden = value[0] if isinstance(value, tuple) else value
            if hidden.shape[1] > 1 and layer_index not in captured:
                captured[layer_index] = hidden[:, -1].detach().float().cpu().numpy()
        return hook
    collect_features = args.population != "guard"
    handles = [layer.register_forward_hook(save_layer(index + 1))
               for index, layer in enumerate(model.model.layers)] if collect_features else []
    output.parent.mkdir(parents=True, exist_ok=True)
    logger = ForwardLog(ROOT)
    baseline_scores = {}
    for condition in conditions:
        predictions = {}
        all_features, feature_ids, pooled_dna = [], [], []
        with logger.run(phase=args.phase, population=args.population, condition=condition,
                        n_queries=len(rows), attempt=args.attempt, candidate=args.candidate,
                        purpose="Greedy disease prediction") as run_id:
            for start in range(0, len(rows), args.chunk_size):
                chunk = rows[start:start + args.chunk_size]
                embeddings, token_ids, metadata, pooled = [], [], [], []
                for row in chunk:
                    text_row = donors[row["example_id"]] if condition == "conflict" else None
                    ids, embeds, _, projected, meta = builder.build(row, condition, text_row)
                    embeddings.append(embeds)
                    token_ids.append(ids)
                    pooled.append(torch.cat([x.float().mean(0) for x in projected]).cpu().numpy())
                    metadata.append(meta)
                width = max(len(ids) for ids in token_ids)
                ids_batch = torch.full((len(chunk), width), 151643, dtype=torch.long, device="cuda")
                embeds_batch = torch.zeros((len(chunk), width, model.config.hidden_size), dtype=torch.bfloat16, device="cuda")
                attention = torch.zeros_like(ids_batch)
                for index, (ids, embeds) in enumerate(zip(token_ids, embeddings)):
                    ids_batch[index, -len(ids):] = ids
                    embeds_batch[index, -len(ids):] = embeds
                    attention[index, -len(ids):] = 1
                captured.clear()
                if collect_features:
                    captured[0] = embeds_batch[:, -1].float().cpu().numpy()
                with torch.inference_mode():
                    generated_ids = model.generate(input_ids=ids_batch, inputs_embeds=embeds_batch,
                                                   attention_mask=attention, generation_config=generation,
                                                   use_model_defaults=False, do_sample=False,
                                                   temperature=1.0, top_p=1.0, top_k=0)
                generated_ids = generated_ids[:, width:]
                if collect_features and len(captured) != len(model.model.layers) + 1:
                    raise RuntimeError("Missing prompt-layer features from the generation prefill.")
                if collect_features:
                    all_features.append(np.stack([captured[i] for i in range(len(captured))], axis=1))
                    pooled_dna.extend(pooled)
                    feature_ids.extend(row["example_id"] for row in chunk)
                with output.open("a") as stream:
                    for row, tokens, meta in zip(chunk, generated_ids, metadata):
                        token_list = tokens.tolist()
                        end = next((i for i, token in enumerate(token_list) if token in (151645, 151643)), len(token_list))
                        raw = builder.tokenizer.decode(token_list[:end], skip_special_tokens=True)
                        predictions[row["example_id"]] = raw
                        record = {"example_id": row["example_id"], "condition": condition, "raw": raw,
                                  "candidate": args.candidate, "run_id": run_id, **meta,
                                  "generated_tokens": end, "finish_reason": "eos" if end < len(token_list) else "length"}
                        if condition == "conflict":
                            record["text_donor_id"] = donors[row["example_id"]]["example_id"]
                        stream.write(json.dumps(record) + "\n")
                embeddings.clear()
                del generated_ids, embeds_batch, ids_batch, attention
                print(f"{condition}: {min(start + len(chunk), len(rows))}/{len(rows)} queries completed", flush=True)
        if collect_features:
            feature_path = output.with_name(output.stem + f".{condition}.features.npz")
            np.savez_compressed(feature_path, ids=np.array(feature_ids),
                                residual=np.concatenate(all_features), projected=np.array(pooled_dna))
        score = accuracy(rows, predictions, labels)
        print(json.dumps({"population": args.population, "condition": condition,
                          "n": len(rows), "aggregate_accuracy": score}), flush=True)
        if args.phase == "baseline" and args.population == "all" and not args.limit:
            baseline_scores[condition] = score
            reason = None
            if condition == "intact" and abs(score - 0.823) > 0.01:
                reason = f"Intact baseline {score:.6f} differs from 0.823 by more than 0.01."
            shuffle_keys = [f"shuffle_{i}" for i in range(3)]
            if all(key in baseline_scores for key in shuffle_keys):
                mean = sum(baseline_scores[key] for key in shuffle_keys) / 3
                if abs(mean - 0.814) > 0.01:
                    reason = f"Mean shuffled baseline {mean:.6f} differs from 0.814 by more than 0.01."
            if reason:
                output.with_suffix(".gate_failed.json").write_text(json.dumps({"reason": reason, "scores": baseline_scores}, indent=2))
                raise RuntimeError("STOP AND DEBUG: " + reason)
    for handle in handles:
        handle.remove()
    config = vars(args) | {"decoding": {"do_sample": False, "max_tokens": 2048, "seed": 0},
                           "backend": "transformers-4.57.3-sdpa; prompt features captured during the same generation prefill",
                           "runner_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    output.with_suffix(".config.json").write_text(json.dumps(config, indent=2))


if __name__ == "__main__":
    main()
