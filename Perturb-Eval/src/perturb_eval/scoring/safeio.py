"""Hostile-input-safe artifact reading for the verifier (spec §9.5, §16.6, T-M07, T-M08).

Stdlib + numpy only. Never follows symlinks, never unpickles, rejects duplicate JSON keys,
NaN/Infinity literals, oversized files and paths escaping the artifact root.
"""

from __future__ import annotations

import hashlib
import json
import os
import stat
from pathlib import Path
from typing import Any

MAX_JSON_BYTES = 8 * 1024 * 1024
MAX_NPZ_BYTES = 64 * 1024 * 1024


class UnsafeArtifact(ValueError):
    """The model-side artifact is malformed or unsafe -> a model failure (invalid_output)."""


def _no_dupes(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in pairs:
        if k in out:
            raise UnsafeArtifact(f"duplicate JSON key {k!r}")
        out[k] = v
    return out


def _reject_constant(name: str) -> Any:
    raise UnsafeArtifact(f"non-finite JSON literal {name}")


def resolve_under(root: Path, rel: str) -> Path:
    if os.path.isabs(rel) or ".." in Path(rel).parts or rel.startswith("~"):
        raise UnsafeArtifact(f"path {rel!r} escapes the artifact root")
    p = root / rel
    # every component must be a real directory/file (no symlinks anywhere below root)
    cur = root
    for part in Path(rel).parts:
        cur = cur / part
        try:
            st = os.lstat(cur)
        except FileNotFoundError:
            raise UnsafeArtifact(f"missing artifact {rel!r}") from None
        if stat.S_ISLNK(st.st_mode):
            raise UnsafeArtifact(f"symlink in artifact path {rel!r}")
    return p


def read_regular_file(path: Path, max_bytes: int) -> bytes:
    try:
        st = os.lstat(path)
    except FileNotFoundError:
        raise
    if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode):
        raise UnsafeArtifact(f"{path} is not a regular file")
    if st.st_size > max_bytes:
        raise UnsafeArtifact(f"{path} exceeds {max_bytes} bytes")
    fd = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    with os.fdopen(fd, "rb") as f:
        data = f.read(max_bytes + 1)
    if len(data) > max_bytes:
        raise UnsafeArtifact(f"{path} exceeds {max_bytes} bytes")
    return data


def loads_strict(data: bytes) -> Any:
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError as e:
        raise UnsafeArtifact("artifact is not UTF-8") from e
    try:
        return json.loads(text, object_pairs_hook=_no_dupes, parse_constant=_reject_constant)
    except UnsafeArtifact:
        raise
    except json.JSONDecodeError as e:
        raise UnsafeArtifact(f"invalid JSON: {e}") from e


def read_json(path: Path, max_bytes: int = MAX_JSON_BYTES) -> tuple[Any, str, int]:
    data = read_regular_file(path, max_bytes)
    return loads_strict(data), hashlib.sha256(data).hexdigest(), len(data)


def load_npz_safe(path: Path, expected_keys: set[str] = frozenset({"genes", "values"})):
    import numpy as np

    data = read_regular_file(path, MAX_NPZ_BYTES)
    import io

    try:
        with np.load(io.BytesIO(data), allow_pickle=False) as z:
            keys = set(z.files)
            if keys != set(expected_keys):
                raise UnsafeArtifact(f"unexpected arrays {sorted(keys)}")
            arrays = {k: z[k] for k in keys}
    except UnsafeArtifact:
        raise
    except Exception as e:  # ValueError for object arrays, BadZipFile, etc.
        raise UnsafeArtifact(f"unreadable npz: {type(e).__name__}") from e
    genes, values = arrays["genes"], arrays["values"]
    if genes.dtype.kind != "U":
        raise UnsafeArtifact("gene IDs must be a unicode array")
    if values.dtype.kind not in "fi":
        raise UnsafeArtifact("values must be numeric")
    if genes.ndim != 1 or values.shape[0] != genes.shape[0]:
        raise UnsafeArtifact("inconsistent dimensions")
    if len(set(genes.tolist())) != genes.shape[0]:
        raise UnsafeArtifact("duplicate gene IDs")
    if not np.all(np.isfinite(values)):
        raise UnsafeArtifact("non-finite profile values")
    return genes, values, hashlib.sha256(data).hexdigest()


def gene_universe_sha256(genes) -> str:
    return hashlib.sha256("\n".join(sorted(str(g) for g in genes)).encode()).hexdigest()


def atomic_write_text(path: Path, text: str) -> None:
    tmp = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
