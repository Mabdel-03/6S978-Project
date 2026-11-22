"""Inspect public package versions without installing GPU packages locally."""
import json
from pathlib import Path
import urllib.request

out = {}
for package, version in (("vllm", "0.11.0"), ("evo2", None), ("vtx", None), ("flash-attn", "2.8.0.post2")):
    url = f"https://pypi.org/pypi/{package}/" + (f"{version}/json" if version else "json")
    with urllib.request.urlopen(url, timeout=45) as response:
        data = json.load(response)
    out[package] = {k: data["info"].get(k) for k in ("version", "requires_python", "requires_dist")}
Path("infra/package_metadata.json").write_text(json.dumps(out, indent=2))
print(json.dumps(out, indent=2))
