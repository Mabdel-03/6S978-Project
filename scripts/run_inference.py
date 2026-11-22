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
from vllm import LLM, SamplingParams
from wsp.model_inputs import InputBuilder
from wsp.runtime import ForwardLog
from wsp.feature_io import decode_prompt_features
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
    collect_features = args.population != "guard"
    llm = LLM(model=str(builder.checkpoint), dtype="bfloat16", enable_prompt_embeds=True,
              gpu_memory_utilization=0.65, max_model_len=8192, max_num_seqs=24,
              max_num_batched_tokens=65536, enable_chunked_prefill=False,
              enable_prefix_caching=False, seed=0, generation_config="vllm",
              compilation_config={"level": 0, "cudagraph_mode": "FULL_DECODE_ONLY"},
              worker_extension_cls="wsp.vllm_features.FeatureWorker")
    if collect_features:
        llm.collective_rpc("install_feature_capture")
    sampling = SamplingParams(temperature=0.0, top_p=1.0, max_tokens=2048,
                              stop=["<|im_end|>"], stop_token_ids=[151643], seed=0)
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
                embeddings, metadata, pooled, expected_last_embeddings = [], [], [], []
                for row in chunk:
                    text_row = donors[row["example_id"]] if condition == "conflict" else None
                    _, embeds, _, projected, meta = builder.build(row, condition, text_row)
                    embeddings.append({"prompt_embeds": embeds})
                    expected_last_embeddings.append(embeds[-1].float().cpu().numpy())
                    pooled.append(torch.cat([value.float().mean(0) for value in projected]).cpu().numpy())
                    metadata.append(meta)
                outputs = llm.generate(embeddings, sampling_params=sampling, use_tqdm=False)
                if collect_features:
                    returned = llm.collective_rpc("pop_prompt_features")[0]
                    features = decode_prompt_features(returned)
                    if set(features) != {generated.request_id for generated in outputs}:
                        raise RuntimeError("Prompt feature IDs do not match generation requests.")
                    vectors = np.stack([features[generated.request_id] for generated in outputs])
                    if not np.array_equal(vectors[:, 0], np.stack(expected_last_embeddings)):
                        raise RuntimeError("Prefill feature capture does not match the input embedding.")
                    all_features.append(vectors)
                    pooled_dna.extend(pooled)
                    feature_ids.extend(row["example_id"] for row in chunk)
                with output.open("a") as stream:
                    for row, generated, meta in zip(chunk, outputs, metadata):
                        raw = generated.outputs[0].text
                        predictions[row["example_id"]] = raw
                        record = {"example_id": row["example_id"], "condition": condition, "raw": raw,
                                  "candidate": args.candidate, "run_id": run_id, **meta,
                                  "generated_tokens": len(generated.outputs[0].token_ids),
                                  "finish_reason": generated.outputs[0].finish_reason}
                        if condition == "conflict":
                            record["text_donor_id"] = donors[row["example_id"]]["example_id"]
                        stream.write(json.dumps(record) + "\n")
                embeddings.clear()
                del outputs
                print(f"{condition}: {min(start + len(chunk), len(rows))}/{len(rows)} queries completed", flush=True)
        if collect_features:
            np.savez_compressed(output.with_name(output.stem + f".{condition}.features.npz"),
                                ids=np.array(feature_ids), residual=np.concatenate(all_features), projected=np.array(pooled_dna))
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
    config = vars(args) | {"decoding": {"temperature": 0, "top_p": 1, "max_tokens": 2048, "seed": 0, "stop_token_ids": [151643]},
                           "backend": "vllm-0.11.0; decode CUDA graphs; prompt residuals captured during uncompiled prefill",
                           "runner_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    output.with_suffix(".config.json").write_text(json.dumps(config, indent=2))


if __name__ == "__main__":
    main()
