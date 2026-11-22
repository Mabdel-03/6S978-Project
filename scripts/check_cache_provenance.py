"""Verify completed encoder records; inference validates each cache entry it uses.

Avoid bulk directory enumeration or bursts of thousands of NFS stat requests
on the remounted provider filesystem. Completion records were written only
after atomic cache-file replacement during the successful original cache job.
"""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
source = ROOT / "data/private/cache_manifest.json"
manifest = json.loads(source.read_text())
identity = json.loads((ROOT / "cache/evo2_raw/identity.json").read_text())
if identity["manifest_sha256"] != hashlib.sha256(source.read_bytes()).hexdigest():
    raise RuntimeError("Cache preprocessing identity differs from the manifest.")
completed = set()
with (ROOT / "runs/encoder_forward_log.jsonl").open() as stream:
    for line in stream:
        item = json.loads(line)
        if item.get("event") == "completed":
            completed.add(item["sequence_sha256"])
expected = set(manifest["sequences"])
report = {"expected": len(expected), "recorded_completed": len(expected & completed),
          "missing_completion_records": len(expected - completed),
          "manifest_sha256": identity["manifest_sha256"], "encoder_forwards": 0,
          "method": "Existing atomic-write completion records and cache identity; individual files are checked when inference loads them.",
          "limitation": "This recovery check does not independently read or stat every cached tensor."}
(ROOT / "runs/cache_provenance_audit.json").write_text(json.dumps(report, indent=2))
print(json.dumps(report), flush=True)
if expected - completed:
    raise RuntimeError("Encoder completion log does not cover the required cache.")
