"""Immutable, atomically published artifact directories (spec §20: refuse to overwrite).

Ported (generic parts only) from src/dnaharness/bm/regmech/harbor_export.py
(repo 6S978 @7b156cb, blob 033de64c): O_EXCL lock, staging dir, merkle manifest, atomic rename,
ReleaseConflictError. No dnaharness import.
"""

from __future__ import annotations

import datetime as _dt
import hashlib
import json
import os
import shutil
import subprocess
from pathlib import Path
from typing import Any

MANIFEST = "manifest.json"


class ReleaseConflictError(RuntimeError):
    pass


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def merkle(root: Path, exclude: tuple[str, ...] = (MANIFEST,)) -> str:
    """sha256 over sorted (relative path, file sha256) of every regular file under root."""
    h = hashlib.sha256()
    files = sorted(p for p in root.rglob("*") if p.is_file() and not p.is_symlink()
                   and p.relative_to(root).as_posix() not in exclude)
    for p in files:
        h.update(p.relative_to(root).as_posix().encode() + b"\0" + sha256_file(p).encode() + b"\n")
    return h.hexdigest()


def git_head(cwd: Path | None = None) -> str | None:
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, timeout=10,
                             cwd=cwd or Path(__file__).resolve().parent).stdout.strip()
        return out or None
    except Exception:
        return None


def now_utc() -> str:
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class AtomicRelease:
    """Context manager: write into a private staging dir, then publish with one rename.

    If the destination exists with identical content -> noop; different content -> ReleaseConflictError.
    """

    def __init__(self, final: Path, manifest_extra: dict[str, Any] | None = None):
        self.final = Path(final)
        self.parent = self.final.parent
        self.parent.mkdir(parents=True, exist_ok=True)
        self.lock = self.parent / f".{self.final.name}.lock"
        self.staging = self.parent / f".{self.final.name}.staging-{os.getpid()}"
        self.extra = manifest_extra or {}
        self._fd: int | None = None
        self.result: dict[str, Any] | None = None

    def __enter__(self) -> "AtomicRelease":
        try:
            self._fd = os.open(self.lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
        except FileExistsError:
            raise ReleaseConflictError(f"another writer holds {self.lock}") from None
        os.write(self._fd, str(os.getpid()).encode())
        if self.staging.exists():
            shutil.rmtree(self.staging)
        self.staging.mkdir(parents=True)
        return self

    def publish(self) -> dict[str, Any]:
        mk = merkle(self.staging)
        if self.final.exists():
            old = json.loads((self.final / MANIFEST).read_text()) if (self.final / MANIFEST).exists() else {}
            if old.get("merkle_sha256") == mk:
                self.result = {"status": "noop", "path": str(self.final), "merkle_sha256": mk}
                return self.result
            raise ReleaseConflictError(f"{self.final} exists with different content "
                                       f"({old.get('merkle_sha256')} != {mk})")
        manifest = {"merkle_sha256": mk, "created_at_utc": now_utc(), "code_version": git_head(), **self.extra}
        (self.staging / MANIFEST).write_text(json.dumps(manifest, sort_keys=True, indent=1))
        os.rename(self.staging, self.final)
        self.result = {"status": "written", "path": str(self.final), "merkle_sha256": mk}
        return self.result

    def __exit__(self, et, ev, tb) -> bool:
        try:
            if self.staging.exists():
                shutil.rmtree(self.staging, ignore_errors=True)
        finally:
            if self._fd is not None:
                os.close(self._fd)
                self._fd = None
            self.lock.unlink(missing_ok=True)
        return False


def verify_tree(root: Path) -> dict[str, Any]:
    man = json.loads((root / MANIFEST).read_text())
    mk = merkle(root)
    if mk != man["merkle_sha256"]:
        raise ReleaseConflictError(f"merkle mismatch under {root}: {mk} != {man['merkle_sha256']}")
    return {"merkle_ok": True, "merkle_sha256": mk}
