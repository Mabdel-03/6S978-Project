"""Fetch public data and small model configs, pinning revisions and file hashes.

No model weights, GPU allocation, authentication, or paid services are used.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
DATASET = "wanglab/kegg"
MODEL = "mims-harvard/bio-posttrain-qwen3-1.7b-dna-sft"


def fetch(url: str) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": "bioreason-wsp-preflight/1"})
    with urllib.request.urlopen(request, timeout=60) as response:
        return response.read()


def download(url: str, target: Path, expected_sha256: str | None = None) -> dict:
    target.parent.mkdir(parents=True, exist_ok=True)
    content = fetch(url)
    digest = hashlib.sha256(content).hexdigest()
    if expected_sha256 is not None and digest != expected_sha256:
        raise RuntimeError(f"Download hash mismatch: {target.name}")
    target.write_bytes(content)
    return {"url": url, "path": target.relative_to(ROOT).as_posix(),
            "bytes": len(content), "sha256": digest}


def main() -> None:
    destination = ROOT / "data/raw"
    destination.mkdir(parents=True, exist_ok=True)
    manifest_path = destination / "sources.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        for entry in manifest["files"]:
            digest = hashlib.sha256((ROOT / entry["path"]).read_bytes()).hexdigest()
            if digest != entry["sha256"]:
                raise RuntimeError(f"Existing source changed: {entry['path']}")
        print("Existing public sources verified; no network downloads needed.")
        return
    dataset_meta = json.loads(fetch(f"https://huggingface.co/api/datasets/{DATASET}"))
    model_meta = json.loads(fetch(f"https://huggingface.co/api/models/{MODEL}"))
    ds_revision, model_revision = dataset_meta["sha"], model_meta["sha"]
    tree = json.loads(fetch(
        f"https://huggingface.co/api/datasets/{DATASET}/tree/{ds_revision}?recursive=true"))
    manifest = {"dataset": DATASET, "dataset_revision": ds_revision,
                "model": MODEL, "model_revision": model_revision, "files": []}
    for split in ("train", "test", "val"):
        filename = f"data/{split}-00000-of-00001.parquet"
        entry = next(item for item in tree if item["path"] == filename)
        manifest["files"].append(download(
            f"https://huggingface.co/datasets/{DATASET}/resolve/{ds_revision}/{filename}",
            destination / f"{split}.parquet", entry["lfs"]["oid"]))
    for filename in ("config.json", "dna_model_config.json", "generation_config.json"):
        manifest["files"].append(download(
            f"https://huggingface.co/{MODEL}/resolve/{model_revision}/{filename}",
            destination / "model_config" / filename))
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"dataset_revision": ds_revision, "model_revision": model_revision,
                      "downloaded_files": len(manifest["files"]),
                      "downloaded_bytes": sum(f["bytes"] for f in manifest["files"])}, indent=2))


if __name__ == "__main__":
    main()
