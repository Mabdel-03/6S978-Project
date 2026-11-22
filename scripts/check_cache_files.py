"""Check expected cache filenames without a large NFS READDIR operation."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
source = ROOT / "data/private/cache_manifest.json"
manifest = json.loads(source.read_text())
identity = json.loads((ROOT / "cache/evo2_raw/identity.json").read_text())
if identity["manifest_sha256"] != hashlib.sha256(source.read_bytes()).hexdigest():
    raise RuntimeError("Cache preprocessing identity differs from the manifest.")


def cached_size(key):
    try:
        return (ROOT / "cache/evo2_raw" / (key + ".pt")).stat().st_size
    except FileNotFoundError:
        return 0


with ThreadPoolExecutor(max_workers=8) as pool:
    sizes = list(pool.map(cached_size, manifest["sequences"]))
report = {"expected": len(sizes), "present": sum(size > 0 for size in sizes),
          "bytes": sum(sizes), "manifest_sha256": identity["manifest_sha256"],
          "method": "Known manifest filenames only; no directory enumeration.",
          "encoder_forwards": 0}
(ROOT / "runs/cache_file_audit.json").write_text(json.dumps(report, indent=2))
print(json.dumps(report), flush=True)
if report["present"] != report["expected"]:
    raise RuntimeError("Expected cached embeddings are missing; do not regenerate silently.")
