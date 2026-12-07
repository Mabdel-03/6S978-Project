"""Run one frozen Qwen raw-text inference arm on the benchmark."""
import argparse
from collections import defaultdict
from contextlib import nullcontext
from datetime import datetime, timezone
import json
from pathlib import Path
import time

from .benchmark import ALL_CONDITIONS, BATCH_SIZE, MAX_NEW_TOKENS, MODELS, ROOT, Dataset, sha_file, sha_text


RUN_ROOT = ROOT / "runs/qwen_followup"
VARIANTS = ("unedited", "gene_ablation", "random_sign")


def utc():
    return datetime.now(timezone.utc).isoformat()


def atomic_json(path, value):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2), encoding="utf-8")
    temp.replace(path)


def event(path, **fields):
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps({"utc": utc(), **fields}) + "\n")


def input_device(model):
    """The decoder's input device also holds token IDs and attention masks."""
    return model.model.layers[0].input_layernorm.weight.device


def move_input_lookup_to_cpu(model):
    import torch

    embed = model.get_input_embeddings()
    head = model.get_output_embeddings()
    if embed.weight.untyped_storage().data_ptr() == head.weight.untyped_storage().data_ptr():
        raise RuntimeError("The input and output storage must be independent for CPU lookup.")
    target = input_device(model)
    embed.to("cpu")
    embed.register_forward_pre_hook(lambda _, args: (args[0].cpu(),))
    embed.register_forward_hook(lambda _, args, output: output.to(target))
    model.hf_device_map = {"model.embed_tokens": "cpu", "decoder_and_output": str(target)}
    torch.cuda.empty_cache()


def load_model(name, placement):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    directory = ROOT / "checkpoints/qwen_followup" / name
    if not (directory / "download_complete").exists():
        raise RuntimeError(f"Checkpoint is not ready: {name}")
    source = json.loads((directory / "source.json").read_text(encoding="utf-8"))
    if not torch.cuda.is_available():
        raise RuntimeError("The study CUDA runtime is unavailable.")
    # The BioReason release stores its extra token names as a list. Transformers
    # 4.57 expects a mapping here. tokenizer.json already carries the token IDs.
    tokenizer_options = {"extra_special_tokens": {}} if name == "bio17" else {}
    tokenizer = AutoTokenizer.from_pretrained(directory, local_files_only=True, padding_side="left", **tokenizer_options)
    if [tokenizer.convert_ids_to_tokens(k) for k in (151643, 151645)] != ["<|endoftext|>", "<|im_end|>"]:
        raise RuntimeError("Unexpected Qwen stop token mapping.")
    tokenizer.pad_token = "<|endoftext|>"
    kwargs = {"device_map": {"": 0}} if placement == "cuda" else {
        "device_map": "auto", "max_memory": {0: "3GiB", "cpu": "10GiB"}}
    print(f"Loading {source['model']} at {source['revision']}", flush=True)
    model = AutoModelForCausalLM.from_pretrained(directory, dtype=torch.bfloat16, attn_implementation="sdpa",
                                                 local_files_only=True, use_safetensors=True, **kwargs).eval()
    if name == "bio17":
        move_input_lookup_to_cpu(model)
    return model, tokenizer, source


def input_groups(dataset, rows, condition):
    groups = defaultdict(list)
    for row in rows:
        prompt = dataset.prompt(row, condition)
        groups[prompt.text].append(prompt.example_id)
    return list(groups.items())


def generate(model, tokenizer, texts):
    import torch
    from transformers import GenerationConfig

    encoded = tokenizer(texts, add_special_tokens=False, padding=True, return_tensors="pt")
    masks = encoded.attention_mask.bool()
    input_hashes = [sha_text(json.dumps(ids[mask].tolist())) for ids, mask in zip(encoded.input_ids, masks)]
    if encoded.input_ids.shape[1] + MAX_NEW_TOKENS > model.config.max_position_embeddings:
        raise RuntimeError("Unexpected input length. Prompts are never silently truncated.")
    device = input_device(model)
    inputs = {key: val.to(device) for key, val in encoded.items()}
    config = GenerationConfig(max_new_tokens=MAX_NEW_TOKENS, do_sample=False, use_cache=True,
                              eos_token_id=[151643, 151645], pad_token_id=151643, bos_token_id=151643)
    with torch.inference_mode():
        outputs = model.generate(**inputs, generation_config=config, use_model_defaults=False)
    results = []
    for index, row in enumerate(outputs[:, encoded.input_ids.shape[1]:].tolist()):
        stop = next((i for i, token in enumerate(row) if token in (151643, 151645)), len(row))
        generated = row[:stop]
        results.append({"raw": "Answer: " + tokenizer.decode(generated, skip_special_tokens=True),
                        "input_token_sha256": input_hashes[index], "output_token_sha256": sha_text(json.dumps(generated)),
                        "prompt_token_count": int(masks[index].sum()), "generated_token_count": len(generated),
                        "hit_token_limit": len(generated) == MAX_NEW_TOKENS})
    return results


def verify_cpu_edit_lookup(model, tokenizer, dataset, proposal, proposal_path):
    """Check the CPU copy's unchanged outputs before using it for the edits."""
    from .weight_edit import install_variant

    destination = proposal_path / "cpu_lookup_equivalence.json"
    if destination.exists():
        return json.loads(destination.read_text(encoding="utf-8"))["matches_saved_base_reference"]
    vanilla = RUN_ROOT / "base17/unedited/dev/intact.json"
    saved = {item["example_id"]: item for item in json.loads(vanilla.read_text(encoding="utf-8"))}
    samples = [dataset.prompt(row, "intact") for row in dataset.populations["dev"][:8]]
    placement = model.hf_device_map
    matching = 0
    with install_variant(model, proposal, "original") as audit:
        move_input_lookup_to_cpu(model)
        for start in range(0, len(samples), BATCH_SIZE):
            batch = samples[start:start+BATCH_SIZE]
            outputs = generate(model, tokenizer, [sample.text for sample in batch])
            for sample, prediction in zip(batch, outputs, strict=True):
                matching += all(saved[sample.example_id][key] == value for key, value in prediction.items())
    model.hf_device_map = placement
    matches = matching == len(samples)
    atomic_json(destination, {"matches_saved_base_reference": matches, "exact_rows": matching,
                             "tested_rows": len(samples), "copy_audit": audit.report})
    print(f"CPU input-copy equivalence: {matching}/{len(samples)} exact output matches.", flush=True)
    return matches


def run_condition(model, tokenizer, dataset, rows, condition, destination, *, batch_size=BATCH_SIZE):
    groups = input_groups(dataset, rows, condition)
    checkpoint = destination / f"{condition}.json"
    records = json.loads(checkpoint.read_text(encoding="utf-8")) if checkpoint.exists() else []
    completed = len({item["prompt_sha256"] for item in records})
    expected = [example_id for _, ids in groups[:completed] for example_id in ids]
    if [item["example_id"] for item in records] != expected or (completed % batch_size and completed != len(groups)):
        raise RuntimeError("Resume checkpoint does not match the frozen batches.")
    if completed == len(groups):
        return records
    started = time.monotonic()
    event(destination / "forward_log.jsonl", status="start", condition=condition, resumed_at_prompt=completed,
          queries=len(rows), unique_prompts=len(groups))
    try:
        for start in range(completed, len(groups), batch_size):
            batch = groups[start:start + batch_size]
            predictions = generate(model, tokenizer, [prompt for prompt, _ in batch])
            for (prompt, ids), prediction in zip(batch, predictions, strict=True):
                for example_id in ids:
                    records.append({"example_id": example_id, "condition": condition,
                                    "prompt_sha256": sha_text(prompt), **prediction})
            atomic_json(checkpoint, records)
            current = start + len(batch)
            if current % 16 == 0 or current == len(groups):
                print(f"{condition}: {current}/{len(groups)} prompts", flush=True)
    except BaseException:
        event(destination / "forward_log.jsonl", status="interrupted", condition=condition, saved_queries=len(records))
        raise
    event(destination / "forward_log.jsonl", status="complete", condition=condition, queries=len(records),
          seconds=round(time.monotonic() - started, 3))
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=tuple(MODELS))
    parser.add_argument("--population", choices=("smoke", "dev", "guard", "held_out", "all"), default="dev")
    parser.add_argument("--variant", choices=VARIANTS, default="unedited")
    parser.add_argument("--placement", choices=("cuda", "auto"), default="cuda")
    parser.add_argument("--prepare-edit", action="store_true", help="Prepare and verify the frozen edit without applying it.")
    args = parser.parse_args()
    import torch
    import transformers

    if (args.variant != "unedited" or args.prepare_edit) and args.model != "base17":
        raise RuntimeError("The experiment's weight edit is specific to 1.7B-Base.")
    if args.population in ("held_out", "all"):
        registry = json.loads((RUN_ROOT / "frozen_final.json").read_text(encoding="utf-8"))
        arm = f"{args.model}:{args.variant}"
        if registry["protocol_sha256"] != sha_file(ROOT / "qwen_followup/protocol.md") or arm not in registry[args.population]:
            raise RuntimeError("The requested final arm is absent from the frozen plan.")
    dataset = Dataset()
    rows = dataset.populations["dev" if args.population == "smoke" else args.population]
    if args.population == "smoke":
        rows = rows[:8]
    destination = RUN_ROOT / args.model / args.variant / args.population
    if (destination / "predictions.jsonl").exists() and not args.prepare_edit:
        print(f"Complete: {destination.relative_to(ROOT)}", flush=True)
        return
    model, tokenizer, source = load_model(args.model, args.placement)
    proposal_path = RUN_ROOT / "base17/weight_edit"
    if args.prepare_edit:
        from .weight_edit import install_variant, prepare_proposal, save_proposal

        dev_path = RUN_ROOT / "base17/unedited/dev/predictions.jsonl"
        if not dev_path.exists():
            raise RuntimeError("Finish the matched dev baseline before preparing the edit.")
        proposal = prepare_proposal(model, tokenizer, [row["question"] for row in dataset.populations["dev"]])
        examples = [dataset.prompt(row, "intact") for row in dataset.populations["dev"][:8]]
        texts = [example.text for example in examples]
        plain = [generate(model, tokenizer, texts[i:i+BATCH_SIZE]) for i in range(0, len(texts), BATCH_SIZE)]
        reference = {}
        for line in dev_path.read_text(encoding="utf-8").splitlines():
            prediction = json.loads(line)
            if prediction["condition"] == "intact":
                reference[prediction["example_id"]] = prediction
        for example, generated in zip(examples, (item for batch in plain for item in batch), strict=True):
            saved = reference[example.example_id]
            if any(generated[key] != saved[key] for key in generated):
                raise RuntimeError("The corrected greedy configuration changed the saved Base reference.")
        with install_variant(model, proposal, "original") as audit:
            copied = [generate(model, tokenizer, texts[i:i+BATCH_SIZE]) for i in range(0, len(texts), BATCH_SIZE)]
        if plain != copied:
            raise RuntimeError("The unedited independent input embedding changed generation.")
        save_proposal(proposal, proposal_path)
        atomic_json(proposal_path / "equivalence.json", {"exact_output_token_matches": len(texts),
                    "matches_saved_base_reference": True, "checkpoint": source, "copy_audit": audit.report})
        print(f"Saved the frozen edit proposal with {len(texts)} exact baseline-copy matches.", flush=True)
        return
    if args.variant == "unedited":
        install = nullcontext()
        edit_lookup_cpu = False
    else:
        from .weight_edit import install_variant, load_proposal

        if not (proposal_path / "equivalence.json").is_file():
            raise RuntimeError("The independent-embedding equivalence check is required.")
        proposal = load_proposal(proposal_path)
        edit_lookup_cpu = verify_cpu_edit_lookup(model, tokenizer, dataset, proposal, proposal_path)
        install = install_variant(model, proposal, args.variant)

    destination.mkdir(parents=True, exist_ok=True)
    manifest = {**source, "selection_population": args.population, "variant": args.variant, "queries": len(rows),
                "protocol_sha256": sha_file(ROOT / "qwen_followup/protocol.md"),
                "runner_sha256": sha_file(Path(__file__)), "inputs_sha256": sha_file(ROOT / "qwen_followup/benchmark.py"),
                "split_sha256": sha_file(ROOT / "data/split_manifest.json"), "scorer_sha256": sha_file(ROOT / "eval.py"),
                "sequence_manifest_sha256": sha_file(ROOT / "data/private/cache_manifest.json"),
                "torch": torch.__version__, "transformers": transformers.__version__, "gpu": torch.cuda.get_device_name(),
                "dtype": "bfloat16", "max_new_tokens": MAX_NEW_TOKENS, "batch_size": BATCH_SIZE,
                "placement": {key: str(value) for key, value in model.hf_device_map.items()}}
    if edit_lookup_cpu:
        manifest["placement"] = {"model.embed_tokens": "cpu", "decoder_and_output": str(input_device(model))}
    metadata = destination / "run.json"
    if metadata.exists() and json.loads(metadata.read_text(encoding="utf-8")) != manifest:
        raise RuntimeError("A saved run has incompatible parameters. Preserve it before rerunning.")
    atomic_json(metadata, manifest)
    conditions = ("intact",) if args.population == "guard" else ALL_CONDITIONS
    with install as audit:
        if edit_lookup_cpu:
            move_input_lookup_to_cpu(model)
        results = [record for condition in conditions
                   for record in run_condition(model, tokenizer, dataset, rows, condition, destination)]
    if audit is not None:
        atomic_json(destination / "edit_audit.json", audit.report)
    temporary = destination / "predictions.jsonl.tmp"
    with temporary.open("w", encoding="utf-8") as stream:
        for item in results:
            stream.write(json.dumps(item) + "\n")
    temporary.replace(destination / "predictions.jsonl")
    print(f"Saved {len(results)} predictions in {destination.relative_to(ROOT)}", flush=True)


if __name__ == "__main__":
    main()
