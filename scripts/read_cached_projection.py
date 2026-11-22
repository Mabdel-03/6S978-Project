"""Read projector weights and existing dev features, with no model forward."""
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import torch
from safetensors import safe_open
from eval import load_rows, populations
from apply_delta import file_hash


def main():
    torch.set_num_threads(2)
    rows = populations(load_rows())["dev"]
    features = np.load(ROOT / "runs/baseline/predictions.intact.features.npz")
    indices = {str(eid): index for index, eid in enumerate(features["ids"])}
    projected = features["projected"]
    manifest = json.loads((ROOT / "data/private/cache_manifest.json").read_text())
    means, seen = [], set()
    for row in rows:
        if row["genome_id"] in seen:
            continue
        seen.add(row["genome_id"])
        pair = projected[indices[row["example_id"]]].reshape(2, -1)
        keys = manifest["references"][row["example_id"]]["intact"]
        lengths = np.array([min(2048, len(manifest["sequences"][key])) for key in keys])
        means.append((pair * lengths[:, None]).sum(0) / lengths.sum())
    means = np.stack(means)
    centroid = means.mean(0)
    centered = means - centroid
    state = torch.load(ROOT / "checkpoints/original/dna_projection.pt", map_location="cpu", weights_only=True)
    weight = state["weight"].to(torch.bfloat16).float()
    singular = torch.linalg.svdvals(weight).numpy()
    energy = singular**2 / np.sum(singular**2)
    counts, text_norms = {}, None
    for shard in sorted((ROOT / "checkpoints/runtime").glob("*.safetensors")):
        with safe_open(shard, framework="pt", device="cpu") as stream:
            for key in stream.keys():
                counts[key] = math.prod(stream.get_slice(key).get_shape())
            if "model.embed_tokens.weight" in stream.keys():
                text_norms = stream.get_tensor("model.embed_tokens.weight").to(torch.bfloat16).float().norm(dim=-1)
    report = {"source": "Completed intact baseline features; development genomes only.",
              "features_sha256": file_hash(ROOT / "runs/baseline/predictions.intact.features.npz"),
              "projection_sha256": file_hash(ROOT / "checkpoints/original/dna_projection.pt"),
              "additional_neural_forwards": 0, "label_use": "None.",
              "dev_queries": len(rows), "dev_genomes": len(seen),
              "model_parameter_count": sum(counts.values()),
              "projector_parameter_count": sum(value.numel() for value in state.values()),
              "prospective_bias_centering": {"changed_values": int(np.count_nonzero(centroid)),
                   "percentage_of_model_and_projector": float(np.count_nonzero(centroid) / (sum(counts.values()) + sum(value.numel() for value in state.values())) * 100)},
              "projector": {"singular_values": singular.tolist(),
                            "effective_rank": float(np.exp(-np.sum(energy * np.log(np.maximum(energy, 1e-30))))),
                            "bias_norm": float(state["bias"].to(torch.bfloat16).float().norm())},
              "genome_mean_projected_tokens": {"centroid_norm": float(np.linalg.norm(centroid)),
                   "mean_norm_quantiles_05_50_95": np.quantile(np.linalg.norm(means, axis=1), [.05, .5, .95]).tolist(),
                   "centered_mean_norm_quantiles_05_50_95": np.quantile(np.linalg.norm(centered, axis=1), [.05, .5, .95]).tolist(),
                   "centroid_energy_fraction_of_genome_means": float(np.sum(centroid**2) / np.mean(np.sum(means**2, axis=1))),
                   "caveat": "Mean-pooled genome summaries, not the energy fraction across individual DNA tokens."},
              "text_embedding_norm_quantiles_05_50_95": torch.quantile(text_norms, torch.tensor([.05, .5, .95])).tolist()}
    destination = ROOT / "runs/diagnosis"
    destination.mkdir(exist_ok=True)
    (destination / "cached_projection_statistics.json").write_text(json.dumps(report, indent=2))
    torch.save({"projected_mean": torch.tensor(centroid, dtype=torch.float32), "n_genomes": len(seen),
                "source": "Existing intact dev prompt-feature cache, equal-genome token-weighted means."},
               destination / "cached_projected_centroid.pt")
    print(json.dumps({key: value for key, value in report.items() if key != "projector"} | {
        "projector_effective_rank": report["projector"]["effective_rank"],
        "projector_bias_norm": report["projector"]["bias_norm"]}, indent=2))


if __name__ == "__main__":
    main()
