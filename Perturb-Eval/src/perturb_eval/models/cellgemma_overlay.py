"""vLLM-loadable view of the locked CellGemma snapshot (DR-004).

Ported from bio_reasoning ``src/bioreason/systems/cellgemma/overlay.py`` @8aac22f. vLLM 0.21's Gemma 4 model creates a
``k_norm`` weight in every attention layer and refuses to start when the checkpoint lacks one; CellGemma's 18
KV-shared layers (``num_kv_shared_layers``) carry no ``k_proj``/``v_proj``/``k_norm`` and vLLM never applies ``k_norm``
there (``if not self.is_kv_shared_layer``). The overlay symlinks every LOCKED snapshot file unchanged and adds one
shard of bfloat16-ones placeholders plus an index that maps them. The placeholders are never read in a forward pass;
the HF-vs-vLLM distributional parity check is the evidence (G5).

The overlay lives under ``$PE/models/overlays/`` (never in another project's tree) and is locked like a checkpoint:
``locks/models/cellgemma_e4b.overlay.json`` records the base lock digest, the placeholder shard sha256 and the
rewritten index sha256; ``verify`` re-checks them before serving.
"""

from __future__ import annotations

import hashlib
import json
import os
import struct
from pathlib import Path
from typing import Any

from .manifest import LOCK_DIR, load_lock

SHARD = "model-kv-shared-knorm.safetensors"
SYSTEM = "cellgemma_e4b"


def placeholder_tensors(cfg: dict[str, Any]) -> dict[str, int]:
    tc = cfg.get("text_config") or cfg
    n_layers, n_shared = int(tc["num_hidden_layers"]), int(tc.get("num_kv_shared_layers", 0))
    out = {}
    for i in range(n_layers - n_shared, n_layers):
        per_layer = (tc.get("per_layer_config") or {}).get(f"{i:02d}", {})
        out[f"model.layers.{i}.self_attn.k_norm.weight"] = int(per_layer.get("head_dim", tc["head_dim"]))
    return out


def bf16_ones_bytes(tensors: dict[str, int]) -> bytes:
    header, blobs, off = {}, [], 0
    for name, n in sorted(tensors.items()):
        data = struct.pack(f"<{n}H", *([0x3F80] * n))
        header[name] = {"dtype": "BF16", "shape": [n], "data_offsets": [off, off + len(data)]}
        blobs.append(data)
        off += len(data)
    raw = json.dumps(header, separators=(",", ":")).encode()
    raw += b" " * (-len(raw) % 8)
    return struct.pack("<Q", len(raw)) + raw + b"".join(blobs)


def overlay_dir(root: Path) -> Path:
    lock = load_lock(SYSTEM)
    return Path(root) / "models" / "overlays" / f"cellgemma-e4b-{lock['revision'][:12]}"


def build(root: Path) -> dict[str, Any]:
    lock = load_lock(SYSTEM)
    snap = Path(lock["snapshot"])
    cfg = json.loads((snap / "config.json").read_text())
    index = json.loads((snap / "model.safetensors.index.json").read_text())
    missing = {k: n for k, n in placeholder_tensors(cfg).items() if k not in index["weight_map"]}
    out = overlay_dir(root)
    out.mkdir(parents=True, exist_ok=True)
    for rel in sorted(lock["files"]):
        if rel == "model.safetensors.index.json" or "/" in rel:  # index is rewritten; decoders/ unused by vLLM
            continue
        link = out / rel
        if link.is_symlink():
            link.unlink()
        elif link.exists():
            raise SystemExit(f"{link} exists and is not a link")
        os.symlink((snap / rel).resolve(), link)
    shard = bf16_ones_bytes(missing)
    (out / SHARD).write_bytes(shard)
    index["weight_map"].update({k: SHARD for k in missing})
    index.setdefault("metadata", {})["perturb_eval_overlay"] = (
        f"placeholder k_norm for {len(missing)} KV-shared layers (unused by vLLM); models/cellgemma_overlay.py")
    idx_bytes = (json.dumps(index, indent=1, sort_keys=True) + "\n").encode()
    (out / "model.safetensors.index.json").write_bytes(idx_bytes)
    rec = {"schema_version": "1.0.0", "system_id": SYSTEM, "base_files_digest": lock["files_digest"],
           "base_revision": lock["revision"], "overlay_dir": str(out), "n_placeholders": len(missing),
           "placeholders": sorted(missing), "shard_sha256": hashlib.sha256(shard).hexdigest(),
           "index_sha256": hashlib.sha256(idx_bytes).hexdigest()}
    (LOCK_DIR / f"{SYSTEM}.overlay.json").write_text(json.dumps(rec, indent=1, sort_keys=True) + "\n")
    return rec


def verify(root: Path) -> list[str]:
    p = LOCK_DIR / f"{SYSTEM}.overlay.json"
    if not p.exists():
        return ["no overlay lock"]
    rec = json.loads(p.read_text())
    lock = load_lock(SYSTEM)
    out = Path(rec["overlay_dir"])
    probs = []
    if rec["base_files_digest"] != lock["files_digest"]:
        probs.append("overlay built on a different base lock")
    if hashlib.sha256((out / SHARD).read_bytes()).hexdigest() != rec["shard_sha256"]:
        probs.append("placeholder shard differs from the overlay lock")
    if hashlib.sha256((out / "model.safetensors.index.json").read_bytes()).hexdigest() != rec["index_sha256"]:
        probs.append("overlay index differs from the overlay lock")
    snap = Path(lock["snapshot"])
    for f in out.iterdir():
        if f.is_symlink():
            rel = f.name
            if rel not in lock["files"] or f.resolve() != (snap / rel).resolve():
                probs.append(f"{rel}: overlay link does not point at the locked snapshot file")
    return probs
