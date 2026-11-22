"""Verify and unpack a study-only snapshot without displaying query contents."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import tarfile
import zipfile

parser = argparse.ArgumentParser()
parser.add_argument("--archive", required=True)
parser.add_argument("--sha256", required=True)
parser.add_argument("--target", required=True)
parser.add_argument("--receipt", required=True)
args = parser.parse_args()
source, target = Path(args.archive), Path(args.target)
if hashlib.sha256(source.read_bytes()).hexdigest() != args.sha256:
    raise RuntimeError("Snapshot archive does not match the source checksum.")
if target.exists():
    raise RuntimeError("Refusing to overwrite an existing recovered snapshot.")
target.mkdir(parents=True)
with tarfile.open(source) as stream:
    stream.extractall(target, filter="data")
features = target / "runs/baseline/predictions.intact.features.npz"
with zipfile.ZipFile(features) as stream:
    if stream.testzip() is not None:
        raise RuntimeError("Recovered intact feature file failed CRC validation.")
with (target / "runs/baseline/predictions.jsonl").open() as stream:
    records = [json.loads(line) for line in stream]
keys = [(record["example_id"], record["condition"]) for record in records]
if len(keys) != len(set(keys)):
    raise RuntimeError("Duplicate predictions in the recovered snapshot.")
report = {"archive_sha256": args.sha256, "intact_features_sha256": hashlib.sha256(features.read_bytes()).hexdigest(),
          "intact_features_crc_valid": True, "conditions": dict(Counter(record["condition"] for record in records)),
          "target": str(target)}
Path(args.receipt).write_text(json.dumps(report, indent=2))
print(json.dumps(report, indent=2))
