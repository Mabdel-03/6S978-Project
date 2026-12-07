"""Cache exact pre-projection Evo2 token tensors, once per unique sequence.

This is Phase 1 encoder work, separate from edited-Qwen development passes.
No labels enter Evo2 and no encoder weights change.
"""
import os
os.environ["BIOREASON_USE_VORTEX_PYTORCH_LINEAR"] = "1"
os.environ["TORCHDYNAMO_DISABLE"] = "1"
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "vendor/bio-posttrain/BioReason"))
from bioreason.utils.force_vortex_pytorch_linear import install_import_hook
install_import_hook()

import argparse
import hashlib
import json
import time
import torch
from huggingface_hub import HfApi
from bioreason.utils.evo2_compat import load_evo2
from bioreason.utils.evo2_inference import run_evo2_embeddings
from bioreason.models.evo2_tokenizer import Evo2Tokenizer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--population", choices=("smoke", "dev", "all"), default="all")
    parser.add_argument("--limit", type=int, default=0, help="Encode at most this many missing sequences.")
    parser.add_argument("--expected-revision", help="Require this encoder revision before loading weights.")
    args = parser.parse_args()
    if args.limit < 0:
        parser.error("--limit must be nonnegative")

    metadata = json.loads((ROOT / "checkpoints/original/dna_model_config.json").read_text())
    manifest_path = ROOT / "data/private/cache_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    output = ROOT / "cache/evo2_raw"
    output.mkdir(parents=True, exist_ok=True)
    log = ROOT / "runs/encoder_forward_log.jsonl"
    sequences = manifest["sequences"]
    if args.population != "all":
        split = json.loads((ROOT / "data/split_manifest.json").read_text())
        dev = [row for row in split if row["genome_dependent"] and row["genome_partition"] == "dev"]
        if args.population == "smoke":
            dev = dev[:2]
        keys = {
            key
            for row in dev
            for condition, pair in manifest["references"][row["example_id"]].items()
            if args.population == "dev" or condition == "intact"
            for key in pair
        }
        sequences = {key: sequences[key] for key in keys}
    layer = metadata["dna_embedding_layer"]
    identity = {"encoder": metadata["dna_model_name"], "layer": layer,
                "max_length_dna": metadata["max_length_dna"], "projection_input_dtype": "bfloat16",
                "manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
                "fp8_input_projections": False}
    identity["observed_hf_revision"] = HfApi().model_info("arcinstitute/" + metadata["dna_model_name"]).sha
    if args.expected_revision and identity["observed_hf_revision"] != args.expected_revision:
        raise RuntimeError("Evo2 revision differs from the expected revision.")
    identity_path = output / "identity.json"
    if identity_path.exists() and json.loads(identity_path.read_text()) != identity:
        raise RuntimeError("Cache identity mismatch; refusing to mix encoders or preprocessing.")
    todo = [key for key in sorted(sequences) if not (output / f"{key}.pt").exists()]
    if not todo:
        print(f"Evo2 raw-token cache complete for {args.population}: {len(sequences)} sequences.", flush=True)
        return
    if args.limit:
        todo = todo[:args.limit]
    model = load_evo2(metadata["dna_model_name"])
    model.model = model.model.to("cuda", dtype=torch.bfloat16).eval()
    model.model.requires_grad_(False)
    tokenizer = Evo2Tokenizer(model.tokenizer)
    if model.model.config.get("use_fp8_input_projections", False):
        raise RuntimeError("Evo2 still has FP8 input projections enabled; refusing an invalid cache.")
    identity_path.write_text(json.dumps(identity, indent=2))
    completed = 0
    for key in todo:
        sequence = sequences[key]
        target = output / f"{key}.pt"
        t0 = time.monotonic()
        tokens = tokenizer([sequence], padding=True, truncation=True,
                           max_length=metadata["max_length_dna"], return_tensors="pt",
                           return_attention_mask=True, add_special_tokens=False)
        ids = tokens["input_ids"].to("cuda")
        with log.open("a") as stream:
            stream.write(json.dumps({"event": "start", "phase": "encoder_cache", "sequence_sha256": key,
                                     "tokens": int(ids.shape[1])}) + "\n")
        with torch.inference_mode():
            hidden = run_evo2_embeddings(model, ids, [layer])[layer].squeeze(0)
            # The released runner casts to the bf16 projector dtype before Linear.
            hidden = hidden.to(dtype=torch.bfloat16).contiguous().cpu()
        if hidden.shape != (ids.shape[1], metadata["dna_hidden_size"]):
            raise RuntimeError(f"Unexpected embedding shape: {tuple(hidden.shape)}")
        record = {"embedding": hidden, "sequence_sha256": key,
                  "input_ids": ids.cpu(), "layer": layer,
                  "tensor_sha256": hashlib.sha256(hidden.view(torch.uint16).numpy().tobytes()).hexdigest()}
        temporary = target.with_suffix(".tmp")
        torch.save(record, temporary)
        temporary.replace(target)
        with log.open("a") as stream:
            stream.write(json.dumps({"event": "completed", "phase": "encoder_cache", "sequence_sha256": key,
                                     "tokens": int(ids.shape[1]), "elapsed_seconds": time.monotonic() - t0}) + "\n")
        completed += 1
        if completed % 50 == 0:
            print(f"Cached {completed}/{len(todo)} missing {args.population} sequences", flush=True)
    existing = sum((output / f"{key}.pt").is_file() for key in sequences)
    print(f"Evo2 raw-token cache for {args.population}: {existing}/{len(sequences)} sequences.", flush=True)


if __name__ == "__main__":
    main()
