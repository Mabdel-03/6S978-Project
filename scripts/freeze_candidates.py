"""Freeze every dev-qualified candidate and its single matched random control.

Run only after all development attempts are closed. This reads aggregate dev
and guard scores, never edited held-out predictions. The final runner verifies
these hashes before decoding any candidate.
"""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import torch
from apply_delta import file_hash
from eval import accuracy, load_rows, populations, read_predictions
from wsp.edits import norm64


def verify_harness():
    frozen = json.loads((ROOT / "frozen_eval.json").read_text())
    for name, expected in frozen["sha256"].items():
        if file_hash(ROOT / name) != expected:
            raise RuntimeError(f"Frozen evaluation changed: {name}")
    return frozen


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--plan", required=True,
                        help="JSON with all_attempts_closed=true and an accepted list")
    args = parser.parse_args()
    destination = ROOT / "frozen_candidates.json"
    if destination.exists():
        raise RuntimeError("Candidates are already frozen; no replacement is allowed.")
    harness = verify_harness()
    plan = json.loads(Path(args.plan).read_text())
    if plan.get("all_attempts_closed") is not True:
        raise RuntimeError("Close every attempt before any final feedback.")
    events = [json.loads(line) for line in (ROOT / "forward_pass_log.jsonl").read_text().splitlines()]
    if any(e.get("event") == "start" and e.get("phase") == "final" for e in events):
        raise RuntimeError("Final evaluation has already begun.")
    baseline = json.loads((ROOT / "runs/baseline/all_metrics.json").read_text())["overall"]
    if abs(baseline["intact_accuracy"] - .823) > .01 or abs(baseline["shuffled_accuracy_mean"] - .814) > .01:
        raise RuntimeError("Baseline replication gate has not passed.")
    old_dev = json.loads((ROOT / "runs/baseline_dev/dev_metrics.json").read_text())["overall"]
    labels = json.loads((ROOT / "data/labels.json").read_text())
    guard = populations(load_rows())["guard"]
    old_guard = None
    if plan["accepted"]:
        original_guard = json.loads((ROOT / "runs/baseline_guard/guard_metrics.json").read_text())
        if original_guard["n"] != len(guard) or original_guard["scorer_sha256"] != harness["sha256"]["eval.py"]:
            raise RuntimeError("Matched guard reference differs from the frozen cohort/scorer.")
        old_guard = original_guard["aggregate_accuracy"]
    candidates, checkpoint_hashes, used_attempts = {}, {}, set()
    for item in plan["accepted"]:
        attempt = item["attempt"]
        if attempt not in (1, 2, 3) or attempt in used_attempts:
            raise RuntimeError("At most one candidate per attempt may be frozen.")
        used_attempts.add(attempt)
        dev = json.loads((ROOT / item["dev_metrics"]).read_text())
        guard_result = json.loads((ROOT / item["guard_metrics"]).read_text())
        proposal_path = str(Path(item["delta"]).parent / "proposal.json")
        proposal = json.loads((ROOT / proposal_path).read_text())
        if proposal.get("label_fitted") is not False or not proposal.get("hypothesis") or not proposal.get("predicted_effect"):
            raise RuntimeError("A reasoned label-free proposal must precede the edit.")
        if dev["scorer_sha256"] != harness["sha256"]["eval.py"] or dev["overall"]["n"] != old_dev["n"]:
            raise RuntimeError("Dev scores do not use the frozen scorer and full dev set.")
        current = dev["overall"]
        if current["minority_accuracy"] <= old_dev["minority_accuracy"] or current["intact_minus_shuffled"] <= old_dev["intact_minus_shuffled"]:
            raise RuntimeError("Candidate did not improve both dev selection metrics.")
        if guard_result["n"] != len(guard) or old_guard - guard_result["aggregate_accuracy"] > .01:
            raise RuntimeError("Candidate failed the aggregate regression guard.")
        source_delta = torch.load(ROOT / item["delta"], map_location="cpu", weights_only=True)
        random_delta = torch.load(ROOT / item["control_delta"], map_location="cpu", weights_only=True)
        if set(source_delta) != set(random_delta):
            raise RuntimeError("Control touches different tensors.")
        for name, value in source_delta.items():
            control = random_delta[name]
            if not torch.equal(value != 0, control != 0) or not torch.allclose(norm64(value), norm64(control), rtol=1e-6, atol=1e-7):
                raise RuntimeError("Control support or Frobenius norm is not matched.")
        for role in ("candidate", "random_control"):
            control = role == "random_control"
            prefix = "control_" if control else ""
            name = item["name"] + ("_random" if control else "")
            if name in candidates or not name.replace("_", "").isalnum():
                raise RuntimeError("Candidate names must be unique and alphanumeric/underscore.")
            delta = item[prefix + "delta"]
            metadata_path = str(Path(delta).with_suffix(".json"))
            metadata = json.loads((ROOT / metadata_path).read_text())
            if metadata.get("proposal_sha256") != file_hash(ROOT / proposal_path):
                raise RuntimeError("Proposal changed after the delta was constructed.")
            if file_hash(ROOT / delta) != metadata["delta_sha256"]:
                raise RuntimeError("Delta does not match its recorded hash.")
            if metadata.get("label_fitted") is not False:
                raise RuntimeError("Label-fitted candidates require a separate study registry.")
            checkpoint = item.get(prefix + "checkpoint", "checkpoints/runtime")
            projection = item.get(prefix + "projection", str(Path(checkpoint) / "dna_projection.pt"))
            if checkpoint not in checkpoint_hashes:
                files = [p for p in (ROOT / checkpoint).iterdir() if p.is_file() and p.suffix in (".json", ".safetensors", ".model")]
                checkpoint_hashes[checkpoint] = {p.name: file_hash(p) for p in sorted(files)}
            artifacts = {delta: file_hash(ROOT / delta), metadata_path: file_hash(ROOT / metadata_path),
                         projection: file_hash(ROOT / projection), proposal_path: file_hash(ROOT / proposal_path),
                         item["dev_metrics"]: file_hash(ROOT / item["dev_metrics"]),
                         item["guard_metrics"]: file_hash(ROOT / item["guard_metrics"])}
            candidates[name] = {"attempt": attempt, "role": role, "checkpoint": checkpoint,
                                "projection": projection, "delta": delta, "sha256": artifacts}
    reference_paths = ["runs/baseline/predictions.jsonl", "runs/baseline/dev_metrics.json",
                       "runs/baseline/held_out_metrics.json", "runs/baseline/all_metrics.json",
                       "runs/baseline_dev/predictions.jsonl", "runs/baseline_dev/dev_metrics.json",
                       "runs/baseline_dev/repeatability.json"]
    if plan["accepted"]:
        reference_paths.append("runs/baseline_guard/guard_metrics.json")
    manifest = {"frozen_at_utc": datetime.now(timezone.utc).isoformat(), "all_attempts_closed": True,
                "plan_sha256": file_hash(args.plan), "harness_sha256": file_hash(ROOT / "frozen_eval.json"),
                "guard_baseline_accuracy": old_guard, "checkpoint_sha256": checkpoint_hashes,
                "baseline_references_sha256": {name: file_hash(ROOT / name) for name in reference_paths},
                "candidates": candidates,
                "policy": "No candidate or control may be revised after freezing. Full-cohort predictions are decoded once per condition and reused for held-out scoring."}
    destination.write_text(json.dumps(manifest, indent=2))
    print(json.dumps({"frozen_candidates": list(candidates), "registry_sha256": file_hash(destination)}))


if __name__ == "__main__":
    main()
