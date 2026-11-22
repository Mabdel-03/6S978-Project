"""Verify frozen artifacts and evaluate each qualified candidate exactly once."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from apply_delta import file_hash
from scripts.freeze_candidates import verify_harness


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--analysis-python", default="/opt/bioreason-analysis-venv/bin/python")
    args = parser.parse_args()
    verify_harness()
    registry = json.loads((ROOT / "frozen_candidates.json").read_text())
    if not registry["all_attempts_closed"] or file_hash(ROOT / "frozen_eval.json") != registry["harness_sha256"]:
        raise RuntimeError("All attempts must be closed under the frozen harness.")
    for name, expected in registry["baseline_references_sha256"].items():
        if file_hash(ROOT / name) != expected:
            raise RuntimeError(f"Original comparison reference changed after freezing: {name}")
    for checkpoint, files in registry["checkpoint_sha256"].items():
        for name, expected in files.items():
            if file_hash(ROOT / checkpoint / name) != expected:
                raise RuntimeError(f"Checkpoint changed after freezing: {checkpoint}/{name}")
    for name, item in registry["candidates"].items():
        for filename, expected in item["sha256"].items():
            if file_hash(ROOT / filename) != expected:
                raise RuntimeError(f"Candidate changed after freezing: {filename}")
    for name, item in registry["candidates"].items():
        target = ROOT / "runs/final" / name
        target.mkdir(parents=True, exist_ok=False)
        predictions = target / "predictions.jsonl"
        command = [sys.executable, "-u", "scripts/run_inference.py", "--population", "all", "--phase", "final",
                   "--candidate", name, "--attempt", str(item["attempt"]), "--checkpoint", item["checkpoint"],
                   "--projection", item["projection"], "--output", str(predictions)]
        print(f"Final evaluation: {name}; frozen artifacts verified.", flush=True)
        with (target / "generation.log").open("w") as log:
            subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)
        for population in ("dev", "held_out", "all"):
            with (target / f"{population}_scoring.log").open("w") as log:
                subprocess.run([args.analysis_python, "eval.py", "--predictions", str(predictions),
                                "--baseline", "runs/baseline/predictions.jsonl", "--population", population,
                                "--output", str(target / f"{population}_metrics.json"), "--final"],
                               cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)
        for population in ("dev", "held_out", "all"):
            with (target / f"{population}_probes.log").open("w") as log:
                subprocess.run([args.analysis_python, "scripts/run_probes.py", "--features",
                                str(predictions.with_name("predictions.intact.features.npz")),
                                "--population", population, "--output", str(target / f"{population}_probes.json")],
                               cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)
        print(f"Final decoding, scoring and diagnostic probes completed: {name}", flush=True)


if __name__ == "__main__":
    main()
