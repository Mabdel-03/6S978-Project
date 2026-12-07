"""Canonical JSON bytes and content hashes. Every identity in the benchmark goes through here."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from pydantic import BaseModel


def canonical_bytes(obj: Any) -> bytes:
    if isinstance(obj, BaseModel):
        obj = obj.model_dump(mode="json")
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf-8")


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_obj(obj: Any) -> str:
    return sha256_bytes(canonical_bytes(obj))


def sha256_file(path: str | Path, chunk: int = 1 << 22) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def md5_file(path: str | Path, chunk: int = 1 << 22) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def request_id(*, run_id: str, system_config_sha256: str, model_manifest_sha256: str,
               episode_public_sha256: str, view: str, draw_index: int) -> str:
    """Deterministic idempotent request identity (plan: predict-then-package)."""
    return sha256_obj({
        "run_id": run_id, "system_config": system_config_sha256, "manifest": model_manifest_sha256,
        "episode": episode_public_sha256, "view": view, "draw": draw_index,
    })


def derived_seed(episode_id: str, draw_index: int, salt: str = "pe-seed-v1") -> int:
    """Seed from immutable episode identity and draw index (spec §12.4), not batch position."""
    return int(sha256_obj({"e": episode_id, "d": draw_index, "s": salt})[:8], 16)


def live_audit_selected(request_id: str, fraction: float) -> bool:
    """Deterministic, outcome-blind live-audit selection from the request identity (plan: 2% of every run)."""
    return int(request_id[:8], 16) < int(fraction * 0x1_0000_0000)


def opaque_id(*parts: str, salt: str, prefix: str = "pe-", n: int = 12) -> str:
    return prefix + sha256_obj({"p": list(parts), "salt": salt})[:n]
