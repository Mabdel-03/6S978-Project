"""Build and verify two independent BioReason attention edits from dev diagnostics.

Run with the existing .venv-qwen Python. Building uses CPU weight algebra only.
Export streams the original safetensors file and replaces one tensor in a new
checkpoint, keeping peak memory independent of the full checkpoint size.
"""
import argparse
import json
from pathlib import Path
import shutil
import struct
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch
from safetensors import safe_open
from apply_delta import file_hash, tensor_hash
from wsp.edits import add_update, norm64, stored_delta

SOURCE = ROOT / "checkpoints/qwen_followup/bio17"
OUTPUT = ROOT / "attempts/astra_attention"
STATISTICS = ROOT / "runs/answer_attention_statistics.json"
REVISION = "0fc8d19d6a0fc3046cc3aa7b75e3627c4e2f225f"
SPECS = {"dna_head_gain": ("dna_mass", 2), "gene_head_ablation": ("gene_mass", 0)}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def source_tensor(key):
    with safe_open(SOURCE / "model.safetensors", framework="pt", device="cpu") as stream:
        return stream.get_tensor(key).clone()


def build():
    source = read_json(SOURCE / "source.json")
    if source != {"model": "mims-harvard/bio-posttrain-qwen3-1.7b-dna-sft", "revision": REVISION}:
        raise ValueError("Unexpected base model or revision")
    if OUTPUT.exists():
        raise FileExistsError("Proposal already exists. Use verify to check it.")
    config = read_json(SOURCE / "config.json")
    stats = read_json(STATISTICS)
    heads = stats["answer_prefix_heads_by_layer"]
    if len(heads) != config["num_hidden_layers"] or any(len(row) != config["num_attention_heads"] for row in heads):
        raise ValueError("Diagnostic dimensions differ from the model")
    if stats["dev_queries"] != 96 or stats["eligible_genomes"] != 36:
        raise ValueError("Unexpected diagnostic population")
    head_dim = config["head_dim"]
    proposal = {
        "programmer": "GPT-6 Astra", "reasoning_effort": "high (user-selected)",
        "base": source, "source_sha256": file_hash(SOURCE / "model.safetensors"),
        "statistics_sha256": file_hash(STATISTICS), "label_fitted": False,
        "selection": "Argmax of equal-genome answer-prefix attention mass in the final half of layers; ties use lowest layer and head.",
        "control": "One seed-0 random sign per nonzero changed coordinate, with exactly matched stored update magnitudes.",
        "limitations": [stats["limitation"], "Attention association does not establish causal relevance.",
                       "Existing dev results informed these follow-up hypotheses.",
                       "Earlier raw-DNA work has already evaluated the historical held-out partition.",
                       "This is a BioReason adaptation of weight-space programming, using Astra high; the paper's Experiment 8 used max."],
        "evaluation_status": "Unevaluated. No model forward passes used to construct the edits.",
        "experiments": {},
    }
    for name, (metric, scale) in SPECS.items():
        column = stats["columns"].index(metric)
        candidates = [(l, h) for l in range(len(heads) // 2, len(heads)) for h in range(len(heads[l]))]
        layer, head = max(candidates, key=lambda pair: heads[pair[0]][pair[1]][column])
        proposal["experiments"][name] = {
            "layer": layer, "head": head, "indexing": "zero-based", "scale": scale,
            "selection_metric": metric, "selection_value": heads[layer][head][column],
            "tensor": f"model.layers.{layer}.self_attn.o_proj.weight",
            "columns": [head * head_dim, (head + 1) * head_dim],
        }
    OUTPUT.mkdir(parents=True)
    shutil.copyfile(STATISTICS, OUTPUT / "diagnostics.json")
    write_json(OUTPUT / "proposal.json", proposal)
    for name, spec in proposal["experiments"].items():
        original = source_tensor(spec["tensor"])
        if original.dtype != torch.float32 or tuple(original.shape) != (config["hidden_size"], config["num_attention_heads"] * head_dim):
            raise ValueError("Unexpected output projection layout or dtype")
        start, stop = spec["columns"]
        target = original.clone()
        target[:, start:stop] *= spec["scale"]
        edit = stored_delta(original, target - original)
        generator = torch.Generator(device="cpu").manual_seed(0)
        signs = torch.randint(0, 2, (original.shape[0], head_dim), generator=generator) * 2 - 1
        control_target = original.clone()
        control_target[:, start:stop] = original[:, start:stop] * (1 + signs)
        control = stored_delta(original, control_target - original)
        if not torch.equal(edit.abs(), control.abs()):
            raise ValueError("Stored control update magnitudes differ")
        folder = OUTPUT / name
        folder.mkdir()
        for variant, update in (("edit", edit), ("control", control)):
            path = folder / f"{variant}.pt"
            torch.save({spec["tensor"]: update}, path)
            write_json(path.with_suffix(".json"), {
                "delta_sha256": file_hash(path), "original_tensor_sha256": {spec["tensor"]: tensor_hash(original)},
                "proposal_sha256": file_hash(OUTPUT / "proposal.json"),
                "changed_values": int(torch.count_nonzero(update)), "frobenius_norm": float(norm64(update)),
                "label_fitted": False, "variant": variant,
            })
    verify()


def load_update(name, variant):
    path = OUTPUT / name / f"{variant}.pt"
    metadata = read_json(path.with_suffix(".json"))
    if file_hash(path) != metadata["delta_sha256"] or file_hash(OUTPUT / "proposal.json") != metadata["proposal_sha256"]:
        raise ValueError("Edit artifact checksum differs")
    spec = read_json(OUTPUT / "proposal.json")["experiments"][name]
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if set(payload) != {spec["tensor"]}:
        raise ValueError("Unexpected edited tensor")
    original = source_tensor(spec["tensor"])
    if tensor_hash(original) != metadata["original_tensor_sha256"][spec["tensor"]]:
        raise ValueError("Original tensor checksum differs")
    update = payload[spec["tensor"]]
    if original.shape != update.shape or not torch.isfinite(update).all():
        raise ValueError("Invalid update")
    return spec, original, update


def verify():
    proposal = read_json(OUTPUT / "proposal.json")
    if file_hash(OUTPUT / "diagnostics.json") != proposal["statistics_sha256"]:
        raise ValueError("Diagnostic source differs")
    records = {}
    for name in SPECS:
        spec, original, edit = load_update(name, "edit")
        _, _, control = load_update(name, "control")
        start, stop = spec["columns"]
        target = add_update(original, edit)
        expected = original.clone()
        expected[:, start:stop] *= spec["scale"]
        if not torch.equal(target, expected):
            raise ValueError("Edited weights differ from analytical transformation")
        for dtype in (torch.float32, torch.bfloat16):
            baseline = original.to(dtype)
            actual = target.to(dtype)
            random = add_update(original, control).to(dtype)
            if not torch.equal((actual.double() - baseline.double()).abs(), (random.double() - baseline.double()).abs()):
                raise ValueError("Control norm or support differs at inference precision")
        # Verify the column convention by testing the real linear map in float64.
        generator = torch.Generator().manual_seed(7)
        x = torch.randn(original.shape[1], generator=generator, dtype=torch.float64)
        predicted = original.double() @ x + (spec["scale"] - 1) * (original[:, start:stop].double() @ x[start:stop])
        if not torch.allclose(target.double() @ x, predicted, atol=1e-9, rtol=1e-9):
            raise ValueError("Head contribution algebra failed")
        records[name] = {"layer": spec["layer"], "head": spec["head"], "scale": spec["scale"],
                         "changed_values": int(torch.count_nonzero(edit)),
                         "stored_and_bf16_control_match": True, "linear_algebra_check": True}
    report = {"status": "weight transformations verified; model evaluation pending", "experiments": records}
    path = OUTPUT / "verification.json"
    if path.exists():
        if read_json(path) != report:
            raise ValueError("Verification differs from saved receipt")
    else:
        write_json(path, report)
    print(json.dumps(report, indent=2))


def export(name, variant, destination):
    verify()
    proposal = read_json(OUTPUT / "proposal.json")
    source_path = SOURCE / "model.safetensors"
    if file_hash(source_path) != proposal["source_sha256"]:
        raise ValueError("Base checkpoint checksum differs")
    spec, original, update = load_update(name, variant)
    target = add_update(original, update)
    with source_path.open("rb") as stream:
        header_size = struct.unpack("<Q", stream.read(8))[0]
        header = json.loads(stream.read(header_size))
    info = header[spec["tensor"]]
    start, stop = info["data_offsets"]
    if info["dtype"] != "F32" or info["shape"] != list(target.shape) or stop - start != target.numel() * 4:
        raise ValueError("Unexpected safetensors layout")
    destination = destination.resolve()
    if destination == SOURCE or destination.is_relative_to(SOURCE) or destination.exists():
        raise ValueError("Export needs a new directory outside the original checkpoint")
    destination.mkdir(parents=True)
    for item in SOURCE.iterdir():
        if item.is_file() and item.name not in {"download_complete", "source.json", "model.safetensors"}:
            shutil.copy2(item, destination / item.name)
    partial = destination / "model.safetensors.partial"
    shutil.copyfile(source_path, partial)
    with partial.open("r+b") as stream:
        stream.seek(8 + header_size + start)
        stream.write(target.contiguous().numpy().tobytes())
    # Compare every tensor, including all tensors outside the edited head.
    with safe_open(source_path, framework="pt", device="cpu") as before, safe_open(partial, framework="pt", device="cpu") as after:
        for key in before.keys():
            expected = target if key == spec["tensor"] else before.get_tensor(key)
            if not torch.equal(expected, after.get_tensor(key)):
                raise ValueError(f"Export verification failed for {key}")
    partial.rename(destination / "model.safetensors")
    write_json(destination / "applied_delta.json", {
        "experiment": name, "variant": variant, "base": proposal["base"],
        "proposal_sha256": file_hash(OUTPUT / "proposal.json"),
        "delta_sha256": file_hash(OUTPUT / name / f"{variant}.pt"),
        "checkpoint_sha256": file_hash(destination / "model.safetensors"),
        "all_tensors_verified": True, "model_evaluation": "pending",
    })
    print(f"Verified edited checkpoint at {destination}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("build", "verify", "export"))
    parser.add_argument("--experiment", choices=tuple(SPECS))
    parser.add_argument("--variant", choices=("edit", "control"), default="edit")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.action == "build":
        build()
    elif args.action == "verify":
        verify()
    elif args.experiment and args.output:
        export(args.experiment, args.variant, args.output)
    else:
        parser.error("export requires --experiment and --output")


if __name__ == "__main__":
    main()
