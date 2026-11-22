"""Apply a recorded WSP delta to a fresh checkpoint copy; never edit Evo2.

Run on the GPU pod, or later against the same downloaded original checkpoint.
The original checkpoint is always read-only to this script.
"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil

import torch
from safetensors import safe_open
from safetensors.torch import save_file
from wsp.edits import add_update


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def tensor_hash(value):
    return hashlib.sha256(value.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--delta", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    source, delta_path, target = Path(args.checkpoint).resolve(), Path(args.delta).resolve(), Path(args.output).resolve()
    if source == target or target.is_relative_to(source):
        raise ValueError("Write the edited checkpoint outside the immutable original directory.")
    metadata = json.loads(delta_path.with_suffix(".json").read_text())
    if file_hash(delta_path) != metadata["delta_sha256"]:
        raise ValueError("Delta file hash mismatch.")
    delta = torch.load(delta_path, map_location="cpu", weights_only=True)
    allowed = all(key.startswith("dna_projection.") or key.startswith("model.") or key == "lm_head.weight" for key in delta)
    if not allowed or not delta:
        raise ValueError("Only DNA projection and Qwen tensors may be edited.")
    if any(not torch.isfinite(value).all() for value in delta.values()):
        raise ValueError("Non-finite delta.")
    target.mkdir(parents=True, exist_ok=True)
    touched = []
    projection_delta = {key.removeprefix("dna_projection."): value for key, value in delta.items() if key.startswith("dna_projection.")}
    if projection_delta:
        original = source / "dna_projection.pt"
        if file_hash(original) != metadata["original_projection_sha256"]:
            raise ValueError("Original projection hash mismatch.")
        state = torch.load(original, map_location="cpu", weights_only=True)
        for key, update in projection_delta.items():
            if key not in state or state[key].shape != update.shape:
                raise ValueError("Projection delta shape/key mismatch.")
            state[key] = add_update(state[key], update)
            touched.append("dna_projection." + key)
        out = target / "dna_projection.pt"
        if out.exists():
            raise ValueError("Refusing to overwrite an existing edited projector.")
        torch.save(state, out)
    qwen_delta = {key: value for key, value in delta.items() if not key.startswith("dna_projection.")}
    if qwen_delta:
        for item in source.iterdir():
            if item.is_file() and item.suffix != ".safetensors" and item.name != "dna_projection.pt":
                shutil.copy2(item, target / item.name)
        if not projection_delta:
            shutil.copy2(source / "dna_projection.pt", target / "dna_projection.pt")
        found = set()
        for shard in sorted(source.glob("*.safetensors")):
            out = target / shard.name
            if out.exists():
                raise ValueError("Refusing to overwrite an existing edited shard.")
            with safe_open(shard, framework="pt", device="cpu") as stream:
                keys, shard_metadata = list(stream.keys()), stream.metadata()
                changed = set(keys) & set(qwen_delta)
                if not changed:
                    out.symlink_to(shard)
                    continue
                tensors = {key: stream.get_tensor(key).clone() for key in keys}
            for key in changed:
                if tensor_hash(tensors[key]) != metadata["original_tensor_sha256"][key]:
                    raise ValueError(f"Original Qwen tensor hash mismatch: {key}")
                update = qwen_delta[key]
                if update.shape != tensors[key].shape:
                    raise ValueError("Qwen delta shape mismatch.")
                tensors[key] = add_update(tensors[key], update)
                found.add(key)
                touched.append(key)
            save_file(tensors, out, metadata=shard_metadata)
        if found != set(qwen_delta):
            raise ValueError("Not all Qwen delta tensors were found.")
    (target / "applied_delta.json").write_text(json.dumps({"delta": str(delta_path), "sha256": metadata["delta_sha256"], "tensors": touched}, indent=2))
    print(json.dumps({"output": str(target), "tensors_touched": touched}, indent=2))


if __name__ == "__main__":
    main()
