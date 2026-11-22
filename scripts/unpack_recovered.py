"""Validate and unpack the study-only recovery archive without displaying rows."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import tarfile
import zipfile

ROOT = Path(__file__).resolve().parents[1]
archive = ROOT / "infra/recovered_results.tar"
target = ROOT / "runs/recovered_20261113"
if target.exists():
    raise RuntimeError("Recovery target already exists; do not overwrite it.")
target.mkdir()
with tarfile.open(archive) as stream:
    stream.extractall(target, filter="data")
features = target / "runs/baseline/predictions.intact.features.npz"
digest = hashlib.sha256(features.read_bytes()).hexdigest()
if digest != "9293fa20bbcf36f566cb79fc21e5992fdacd59b85613619cbf40c8ea63e70667":
    raise RuntimeError("Recovered intact features differ from their recorded hash.")
with zipfile.ZipFile(features) as stream:
    if stream.testzip() is not None:
        raise RuntimeError("Recovered feature archive failed CRC validation.")
with (target / "runs/baseline/predictions.jsonl").open() as stream:
    records = [json.loads(line) for line in stream]
keys = [(row["example_id"], row["condition"]) for row in records]
if len(set(keys)) != len(keys):
    raise RuntimeError("Duplicate predictions in the recovery archive.")
receipt = {"source_pod": "c7d52a562f724f3cbe3e0ade9dc8781c", "target": str(target),
           "archive_bytes": archive.stat().st_size, "intact_features_sha256": digest,
           "intact_features_crc_valid": True, "predictions": len(records),
           "conditions": dict(Counter(row["condition"] for row in records)),
           "probe_reports": sorted(path.name for path in (target / "runs/baseline").glob("*probes.json"))}
(ROOT / "infra/recovery_receipt.json").write_text(json.dumps(receipt, indent=2))
print(json.dumps(receipt, indent=2))
