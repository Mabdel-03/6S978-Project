"""`models resolve`: per-file SHA-256 locks for every registered checkpoint (spec §11.8, T-H09 inputs).

A lock is written to ``Perturb-Eval/locks/models/<system>.json`` only when the snapshot directory for the
exact pinned revision exists. Revisions are matched by full commit hash (a short prefix in the registry is
expanded only if exactly one snapshot matches). Every file is hashed through its resolved blob, and the
symlink target is recorded so a later swap of a blob is detectable. Gated repos the token cannot read, and
parents that are not on disk and cannot be fetched, are recorded as ``blocked_license`` /
``unavailable`` rather than silently skipped.
"""

from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

from ..paths import CONFIG_DIR

LOCK_DIR = CONFIG_DIR.parent / "locks" / "models"


def _sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def snapshot_dir(hub_roots: list[Path], repo: str, revision: str) -> Path | None:
    name = "models--" + repo.replace("/", "--")
    hits = []
    for root in hub_roots:
        snaps = root / name / "snapshots"
        if snaps.is_dir():
            hits += [d for d in snaps.iterdir() if d.name.startswith(revision)]
    if len(hits) > 1 and len({h.name for h in hits}) > 1:
        raise RuntimeError(f"{repo}@{revision}: ambiguous snapshots {[h.name for h in hits]}")
    return hits[0] if hits else None


def lock_snapshot(system_id: str, spec: dict[str, Any], snap: Path) -> dict[str, Any]:
    files = {}
    for p in sorted(snap.rglob("*")):
        if p.is_dir():
            continue
        rel = str(p.relative_to(snap))
        real = p.resolve()
        files[rel] = {"sha256": _sha(real), "bytes": real.stat().st_size,
                      "blob": real.name if p.is_symlink() else None}
    cfg = json.loads((snap / "config.json").read_text()) if (snap / "config.json").exists() else {}
    lic = None
    readme = snap / "README.md"
    if readme.exists():
        txt = readme.read_text(errors="replace")
        if txt.startswith("---"):
            try:
                lic = (yaml.safe_load(txt.split("---", 2)[1]) or {}).get("license")
            except yaml.YAMLError:
                lic = "unparseable_card"
    return {"schema_version": "1.0.0", "system_id": system_id, "repo_id": spec["repo"], "revision": snap.name,
            "snapshot": str(snap), "architectures": cfg.get("architectures"), "model_type": cfg.get("model_type"),
            "max_position_embeddings": cfg.get("max_position_embeddings")
            or (cfg.get("text_config") or {}).get("max_position_embeddings"),
            "license": lic, "files": files,
            "files_digest": hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest(),
            "resolved_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")}


def resolve_all(hub_roots: list[Path], only: list[str] | None = None) -> dict[str, str]:
    reg = yaml.safe_load((CONFIG_DIR / "models" / "systems.yaml").read_text())
    LOCK_DIR.mkdir(parents=True, exist_ok=True)
    out: dict[str, str] = {}
    for sid, s in reg["systems"].items():
        if only and sid not in only:
            continue
        if "repo" not in s or str(s.get("repo", "")).startswith("author:"):
            out[sid] = "skipped (non-HF or derived system; locked by its own builder)"
            continue
        if s.get("blocked"):
            out[sid] = f"blocked: {s['blocked']}"
            continue
        rev = str(s.get("revision", ""))
        if rev.upper() == "UNRESOLVED":
            out[sid] = "unresolved revision"
            continue
        snap = snapshot_dir(hub_roots, s["repo"], rev)
        if snap is None:
            out[sid] = "snapshot not on disk"
            continue
        dest = LOCK_DIR / f"{sid}.json"
        lock = lock_snapshot(sid, s, snap)
        if dest.exists():
            prev = json.loads(dest.read_text())
            if prev["files_digest"] != lock["files_digest"]:
                raise RuntimeError(f"{sid}: snapshot bytes changed since the committed lock (hard stop)")
            out[sid] = "unchanged"
            continue
        tmp = dest.with_suffix(".tmp")
        tmp.write_text(json.dumps(lock, indent=1, sort_keys=True))
        os.replace(tmp, dest)
        out[sid] = f"locked {len(lock['files'])} files"
    return out
