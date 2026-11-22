"""One analytically specified, label-free projector-bias edit; no value search."""
import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path
import sys
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from apply_delta import file_hash
from wsp.edits import norm64

proposal_path = ROOT / "attempts/attempt1/proposal.json"
proposal = json.loads(proposal_path.read_text())
required = {"hypothesis", "tensors", "predicted_effect", "label_fitted", "derivation"}
if not required <= set(proposal) or proposal["label_fitted"] is not False:
    raise RuntimeError("Record the complete label-free proposal before creating the edit.")
if proposal["tensors"] != ["dna_projection.bias"]:
    raise RuntimeError("This edit touches only the projector bias.")
baseline = json.loads((ROOT / "runs/baseline/all_metrics.json").read_text())["overall"]
if abs(baseline["intact_accuracy"] - .823) > .01 or abs(baseline["shuffled_accuracy_mean"] - .814) > .01:
    raise RuntimeError("Both original-model replication gates must pass before editing.")
if not (ROOT / "frozen_eval.json").is_file():
    raise RuntimeError("Freeze the evaluation harness before editing.")
frozen = json.loads((ROOT / "frozen_eval.json").read_text())
for name, expected in frozen["sha256"].items():
    if file_hash(ROOT / name) != expected:
        raise RuntimeError(f"Frozen evaluation changed before editing: {name}")
stats_path = ROOT / "runs/diagnosis/cached_projection_statistics.json"
stats = json.loads(stats_path.read_text())
if stats["features_sha256"] != proposal["source_features_sha256"]:
    raise RuntimeError("Feature provenance differs from the predeclared proposal.")
if file_hash(ROOT / proposal["source_features_path"]) != proposal["source_features_sha256"]:
    raise RuntimeError("Archived source activations differ from the recorded hash.")
if stats["projection_sha256"] != proposal["original_projection_sha256"] or file_hash(ROOT / "checkpoints/original/dna_projection.pt") != proposal["original_projection_sha256"]:
    raise RuntimeError("Original projection differs from the predeclared proposal.")
moments = torch.load(ROOT / "runs/diagnosis/cached_projected_centroid.pt", map_location="cpu", weights_only=True)
if moments.get("n_genomes") != stats["dev_genomes"] or stats["dev_genomes"] != 37:
    raise RuntimeError("Centroid must use exactly the predeclared development genomes.")
if not math.isclose(float(moments["projected_mean"].float().norm()),
                    proposal["predicted_delta_frobenius_norm"], rel_tol=1e-6, abs_tol=1e-6):
    raise RuntimeError("Centroid norm differs from the predeclared analytical edit.")
delta = {"dna_projection.bias": -moments["projected_mean"].float()}
target = proposal_path.parent / "delta.pt"
if target.exists():
    raise RuntimeError("Attempt delta already exists; no silent replacement.")
changed = int(torch.count_nonzero(delta["dna_projection.bias"]))
total = stats["model_parameter_count"] + stats["projector_parameter_count"]
if changed != proposal["changed_values"] or total != proposal["total_model_and_projector_values"] or not torch.isfinite(delta["dna_projection.bias"]).all():
    raise RuntimeError("Derived edit differs from the predeclared size or is non-finite.")
torch.save(delta, target)
metadata = {"attempt": 1, "label_fitted": False,
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "proposal_sha256": file_hash(proposal_path), "statistics_sha256": file_hash(stats_path),
            "derivation": "Subtract the equal-genome-weighted, token-weighted reference/variant mean from the completed intact development feature cache. No coefficient was selected by accuracy.",
            "delta_sha256": file_hash(target),
            "original_projection_sha256": file_hash(ROOT / "checkpoints/original/dna_projection.pt"),
            "tensors": {key: list(value.shape) for key, value in delta.items()},
            "changed_values": changed, "total_model_and_projector_values": total,
            "percentage_changed": changed / total * 100,
            "frobenius_norm": float(norm64(delta["dna_projection.bias"]))}
target.with_suffix(".json").write_text(json.dumps(metadata, indent=2))
print(json.dumps(metadata, indent=2))
