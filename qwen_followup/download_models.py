"""Download official, pinned public checkpoint files to the workspace."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from fnmatch import fnmatch
import json
import subprocess
import sys
from urllib.parse import quote
from urllib.request import urlopen

from .benchmark import BIO_REVISION, MODELS, ROOT, sha_file

HF = "https://huggingface.co"
PATTERNS = ("model*.safetensors", "model*.safetensors.index.json", "config.json", "tokenizer*.json",
            "generation_config.json", "vocab.json", "merges.txt")


def metadata(url):
    with urlopen(url, timeout=30) as response:
        return json.load(response)


def download(model, revision, directory, entry):
    name = entry["rfilename"]
    path = directory / name
    expected_size = entry.get("size")
    digest = (entry.get("lfs") or {}).get("sha256")
    if path.is_file() and path.stat().st_size == expected_size and (not digest or sha_file(path) == digest):
        return
    url = f"{HF}/{model}/resolve/{revision}/{quote(name)}"
    partial = path.with_suffix(path.suffix + ".transfer")
    if expected_size and expected_size > 32 * 1024**2:
        curl = "curl.exe" if sys.platform == "win32" else "curl"
        subprocess.run([curl, "--silent", "--show-error", "--fail", "--location", "--retry", "2",
                        "--speed-limit", "1024", "--speed-time", "40", "--max-time", "1500", "--continue-at", "-",
                        "--output", str(partial), url], check=True)
    else:
        with urlopen(url, timeout=120) as response, partial.open("wb") as stream:
            for chunk in iter(lambda: response.read(1024 * 1024), b""):
                stream.write(chunk)
    if expected_size is not None and partial.stat().st_size != expected_size:
        raise RuntimeError(f"Unexpected file size: {model}/{name}")
    if digest and sha_file(partial) != digest:
        raise RuntimeError(f"Upstream checkpoint hash mismatch: {model}/{name}")
    partial.replace(path)
    print(f"Verified {model}/{name} ({path.stat().st_size:,} bytes)", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", nargs="+", choices=tuple(MODELS))
    args = parser.parse_args()
    for name in args.models:
        directory = ROOT / "checkpoints/qwen_followup" / name
        directory.mkdir(parents=True, exist_ok=True)
        revision_path = directory / "source.json"
        model = MODELS[name]
        if revision_path.exists():
            source = json.loads(revision_path.read_text(encoding="utf-8"))
            if source["model"] != model:
                raise RuntimeError("Saved checkpoint source has a different model ID.")
            revision = source["revision"]
        else:
            revision = BIO_REVISION if name == "bio17" else metadata(f"{HF}/api/models/{model}")["sha"]
            revision_path.write_text(json.dumps({"model": model, "revision": revision}, indent=2), encoding="utf-8")
        if not revision or len(revision) != 40:
            raise RuntimeError("Expected a full checkpoint commit hash.")
        print(f"Downloading {model} revision {revision}", flush=True)
        info = metadata(f"{HF}/api/models/{model}/revision/{revision}?blobs=true")
        entries = [entry for entry in info["siblings"]
                   if any(fnmatch(entry["rfilename"], pattern) for pattern in PATTERNS)]
        if not any(entry["rfilename"].endswith(".safetensors") for entry in entries):
            raise RuntimeError(f"No official safetensors found for {model}.")
        with ThreadPoolExecutor(max_workers=4) as pool:
            files = [pool.submit(download, model, revision, directory, entry) for entry in entries]
            for file in files:
                file.result()
        (directory / "download_complete").touch()
        print(f"Checkpoint ready: {name}", flush=True)


if __name__ == "__main__":
    main()
