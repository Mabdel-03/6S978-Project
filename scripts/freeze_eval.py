"""Freeze the harness before any weight-edit evaluation."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
files = ["eval.py", "scripts/run_inference.py", "scripts/run_probes.py", "wsp/model_inputs.py", "wsp/vllm_features.py", "wsp/feature_io.py",
         "wsp/runtime.py", "data/split_manifest.json", "data/labels.json", "data/private/cache_manifest.json"]
hashes = {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in files}
target = ROOT / "frozen_eval.json"
if target.exists():
    previous = json.loads(target.read_text())
    if previous["sha256"] != hashes:
        raise RuntimeError("Frozen evaluation changed; do not proceed with weight editing.")
else:
    target.write_text(json.dumps({"frozen_at_utc": datetime.now(timezone.utc).isoformat(), "sha256": hashes,
        "final_evaluation": "One generation run per condition and candidate over the full cohort; reuse held-out predictions. Prompt residuals are captured during generation prefill, without a separate model pass.",
        "guard": "At most five intact aggregate-accuracy runs per attempt, separate from fifty dev passes."}, indent=2))
print("Evaluation harness hashes frozen and verified.")
