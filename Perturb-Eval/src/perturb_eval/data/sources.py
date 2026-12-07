"""Source acquisition, verification and locking (spec §5.4-5.5; plan WP2 "sources resolve/download/inspect").

Every file lands in ``$PE/raw/<source_id>/`` as a read-only copy (never a symlink into another project).
Bytes are streamed once while MD5 and SHA-256 are computed. Verification order:

1. publisher checksum (figshare/Zenodo MD5, HF LFS SHA-256, git blob SHA-1)   -> mismatch = HARD STOP
2. prior local record (an earlier project's manifest)                         -> mismatch = HARD STOP
3. expected byte size                                                         -> mismatch = HARD STOP

``mutable_upstream`` references (HGNC, Reactome) have no publisher checksum; they are locked by the SHA-256
of the retrieved bytes plus the retrieval timestamp and become immutable inputs from then on.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

from ..paths import CONFIG_DIR

CHUNK = 1 << 24
USER_AGENT = "perturb-eval-acquire/0.1 (research benchmark build)"


class SourceHardStop(RuntimeError):
    """Checksum, size or inventory mismatch against a lock: halts dependent work."""


def utcnow() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _digest_stream(src, dst, size_hint: int | None = None) -> tuple[str, str, int]:
    md5, sha = hashlib.md5(), hashlib.sha256()
    n = 0
    while True:
        b = src.read(CHUNK)
        if not b:
            break
        md5.update(b)
        sha.update(b)
        dst.write(b)
        n += len(b)
    return md5.hexdigest(), sha.hexdigest(), n


def digest_file(path: Path) -> tuple[str, str, int]:
    md5, sha = hashlib.md5(), hashlib.sha256()
    n = 0
    with open(path, "rb") as f:
        while True:
            b = f.read(CHUNK)
            if not b:
                break
            md5.update(b)
            sha.update(b)
            n += len(b)
    return md5.hexdigest(), sha.hexdigest(), n


def git_blob_sha1(path: Path) -> str:
    data = path.read_bytes()
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def _verify(entry: dict[str, Any], md5: str, sha: str, n: int) -> dict[str, Any]:
    checks: dict[str, Any] = {}
    if entry.get("bytes") is not None:
        checks["bytes"] = n == int(entry["bytes"])
    if entry.get("publisher_md5"):
        checks["publisher_md5"] = md5 == entry["publisher_md5"]
    if entry.get("publisher_sha256"):
        checks["publisher_sha256"] = sha == entry["publisher_sha256"]
    if entry.get("prior_md5"):
        checks["prior_md5"] = md5 == entry["prior_md5"]
    if entry.get("prior_sha256"):
        checks["prior_sha256"] = sha == entry["prior_sha256"]
    bad = [k for k, v in checks.items() if v is False]
    if bad:
        raise SourceHardStop(f"{entry['name']}: integrity mismatch on {bad} (md5={md5} sha256={sha} bytes={n})")
    return checks


def _finalize(tmp: Path, final: Path) -> None:
    os.replace(tmp, final)
    os.chmod(final, 0o444)


def _existing(final: Path, entry: dict[str, Any]) -> dict[str, Any] | None:
    """Re-verify an already acquired file instead of re-copying (idempotent re-runs)."""
    if not final.exists():
        return None
    md5, sha, n = digest_file(final)
    checks = _verify(entry, md5, sha, n)
    return {"md5": md5, "sha256": sha, "bytes": n, "checks": checks, "reverified_utc": utcnow()}


def acquire_copy(entry: dict[str, Any], dest_dir: Path) -> dict[str, Any]:
    final = dest_dir / entry["name"]
    prev = _existing(final, entry)
    if prev:
        return {**prev, "method": "copy", "origin": entry["origin"]}
    src = Path(entry["origin"])
    if src.is_symlink():
        raise SourceHardStop(f"origin {src} is a symlink; refusing to follow")
    tmp = dest_dir / f".{entry['name']}.part"
    t0 = time.time()
    with open(src, "rb") as fi, open(tmp, "wb") as fo:
        md5, sha, n = _digest_stream(fi, fo)
        fo.flush()
        os.fsync(fo.fileno())
    checks = _verify(entry, md5, sha, n)
    _finalize(tmp, final)
    return {"method": "copy", "origin": str(src), "md5": md5, "sha256": sha, "bytes": n, "checks": checks,
            "acquired_utc": utcnow(), "seconds": round(time.time() - t0, 1)}


def acquire_http(entry: dict[str, Any], dest_dir: Path, retries: int = 5) -> dict[str, Any]:
    import httpx

    final = dest_dir / entry["name"]
    prev = _existing(final, entry)
    if prev:
        return {**prev, "method": "http", "url": entry["url"]}
    tmp = dest_dir / f".{entry['name']}.part"
    t0 = time.time()
    last_err = None
    headers_seen: dict[str, str] = {}
    for attempt in range(retries):
        try:
            if tmp.exists():
                tmp.unlink()  # restart from zero: hashes are computed in one pass over the stream
            with httpx.Client(follow_redirects=True, timeout=httpx.Timeout(120.0, connect=30.0),
                              headers={"user-agent": USER_AGENT}) as c:
                with c.stream("GET", entry["url"]) as r:
                    r.raise_for_status()
                    headers_seen = {k: v for k, v in r.headers.items()
                                    if k.lower() in ("content-length", "etag", "last-modified", "content-md5")}
                    md5, sha = hashlib.md5(), hashlib.sha256()
                    n = 0
                    with open(tmp, "wb") as fo:
                        for b in r.iter_bytes(CHUNK):
                            md5.update(b)
                            sha.update(b)
                            fo.write(b)
                            n += len(b)
                        fo.flush()
                        os.fsync(fo.fileno())
            md5h, shah = md5.hexdigest(), sha.hexdigest()
            checks = _verify(entry, md5h, shah, n)
            _finalize(tmp, final)
            return {"method": "http", "url": entry["url"], "md5": md5h, "sha256": shah, "bytes": n,
                    "checks": checks, "http_headers": headers_seen, "acquired_utc": utcnow(),
                    "seconds": round(time.time() - t0, 1), "attempts": attempt + 1}
        except SourceHardStop:
            raise
        except Exception as e:  # noqa: BLE001 - network errors are retried, then reported
            last_err = f"{type(e).__name__}: {e}"
            time.sleep(min(60, 5 * 2 ** attempt))
    raise RuntimeError(f"{entry['name']}: download failed after {retries} attempts: {last_err}")


def acquire_git_tree(entry: dict[str, Any], dest_dir: Path) -> dict[str, Any]:
    repo = Path(entry["origin"])
    head = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True,
                          check=True).stdout.strip()
    if head != entry["commit"]:
        raise SourceHardStop(f"{entry['name']}: origin HEAD {head} != pinned {entry['commit']}")
    out = dest_dir / entry["name"]
    out.mkdir(parents=True, exist_ok=True)
    files = {}
    for fn in entry["files"]:
        rel = f"{entry['subdir']}/{fn}"
        ls = subprocess.run(["git", "-C", str(repo), "ls-tree", entry["commit"], rel], capture_output=True,
                            text=True, check=True).stdout.split()
        if len(ls) < 3:
            raise SourceHardStop(f"{rel} missing from pinned tree")
        blob = ls[2]
        data = subprocess.run(["git", "-C", str(repo), "cat-file", "blob", blob], capture_output=True,
                              check=True).stdout  # bytes from the object store, not the working tree
        if hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest() != blob:
            raise SourceHardStop(f"{rel}: git object hash mismatch")
        final = out / fn
        if final.exists():
            if final.read_bytes() != data:
                raise SourceHardStop(f"{final} exists with different bytes")
        else:
            tmp = out / f".{fn}.part"
            tmp.write_bytes(data)
            _finalize(tmp, final)
        files[fn] = {"git_blob_sha1": blob, "sha256": hashlib.sha256(data).hexdigest(),
                     "md5": hashlib.md5(data).hexdigest(), "bytes": len(data)}
    return {"method": "git_tree", "origin": str(repo), "commit": head, "files": files, "acquired_utc": utcnow()}


def acquire_hf_dataset(entry: dict[str, Any], dest_dir: Path) -> dict[str, Any]:
    from huggingface_hub import HfApi, hf_hub_download

    api = HfApi()
    info = api.dataset_info(entry["repo"], revision=entry["revision"], files_metadata=True)
    if info.sha != entry["revision"]:
        raise SourceHardStop(f"{entry['repo']}: resolved {info.sha} != pinned {entry['revision']}")
    out = dest_dir / entry["name"]
    out.mkdir(parents=True, exist_ok=True)
    files = {}
    for s in info.siblings:
        fn = s.rfilename
        final = out / fn
        final.parent.mkdir(parents=True, exist_ok=True)
        lfs_sha = s.lfs.sha256 if s.lfs else None
        if not final.exists():
            p = hf_hub_download(entry["repo"], fn, repo_type="dataset", revision=entry["revision"],
                                cache_dir=str(dest_dir / ".hf_cache"))
            tmp = final.with_name(f".{final.name}.part")
            shutil.copyfile(p, tmp)
            _finalize(tmp, final)
        md5, sha, n = digest_file(final)
        if lfs_sha and sha != lfs_sha:
            raise SourceHardStop(f"{fn}: sha256 {sha} != HF LFS {lfs_sha}")
        if not lfs_sha and s.blob_id and git_blob_sha1(final) != s.blob_id:
            raise SourceHardStop(f"{fn}: git blob mismatch")
        files[fn] = {"sha256": sha, "md5": md5, "bytes": n, "hf_lfs_sha256": lfs_sha, "hf_blob_id": s.blob_id}
    shutil.rmtree(dest_dir / ".hf_cache", ignore_errors=True)
    card = getattr(info, "card_data", None)
    return {"method": "hf_dataset", "repo": entry["repo"], "revision": info.sha, "files": files,
            "license": (card or {}).get("license") if isinstance(card, dict) else getattr(card, "license", None),
            "acquired_utc": utcnow()}


METHODS = {"copy": acquire_copy, "http": acquire_http, "git_tree": acquire_git_tree, "hf_dataset": acquire_hf_dataset}


def _content_id(rec: dict[str, Any]) -> Any:
    if rec.get("sha256"):
        return rec["sha256"]
    files = rec.get("files") or {}
    return sorted((k, v.get("sha256")) for k, v in files.items())


def _merge_receipt(path: Path, rec: dict[str, Any]) -> dict[str, Any]:
    """Keep the first acquisition record (its timestamp is the lock time of a mutable upstream); a re-run only
    appends a re-verification. Different content under the same name is a hard stop, never an overwrite."""
    if path.exists():
        old = json.loads(path.read_text())
        if _content_id(old) != _content_id(rec):
            raise SourceHardStop(f"{path.name}: content differs from the existing receipt")
        old.setdefault("reverifications", []).append(
            {"utc": rec.get("reverified_utc") or rec.get("acquired_utc") or utcnow(), "checks": rec.get("checks")})
        rec = old
    tmp = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    tmp.write_text(json.dumps(rec, indent=1, sort_keys=True))
    os.replace(tmp, path)
    return rec


def load_plan() -> dict[str, list[dict[str, Any]]]:
    return yaml.safe_load((CONFIG_DIR / "acquisition.yaml").read_text())["sources"]


def acquire(root: Path, only: list[str] | None = None, receipts_dir: Path | None = None,
            roles: list[str] | None = None) -> dict[str, Any]:
    plan = load_plan()
    results: dict[str, Any] = {}
    receipts_dir = receipts_dir or (root / "raw" / "_receipts")
    receipts_dir.mkdir(parents=True, exist_ok=True)
    for sid, entries in plan.items():
        if only and sid not in only:
            continue
        dest = root / "raw" / sid
        dest.mkdir(parents=True, exist_ok=True)
        for entry in entries:
            if roles and entry.get("role", "primary") not in roles:
                continue
            key = f"{sid}/{entry['name']}"
            print(f"[acquire] {key} via {entry['method']}", flush=True)
            rec = METHODS[entry["method"]](entry, dest)
            rec.update({"source_id": sid, "name": entry["name"], "role": entry.get("role", "primary"),
                        "mutable_upstream": bool(entry.get("mutable_upstream")),
                        "declared": {k: v for k, v in entry.items() if k not in ("files",)}})
            rec = _merge_receipt(receipts_dir / f"{sid}__{entry['name']}.json", rec)
            results[key] = rec
            print(f"[acquire] OK {key} sha256={rec.get('sha256', '(tree)')}", flush=True)
    return results


def write_lock(root: Path, lock_path: Path) -> dict[str, Any]:
    """Merge all receipts into locks/sources.lock.json (small, committed)."""
    declared = {f"{sid}/{e['name']}": e.get("role", "primary") for sid, es in load_plan().items() for e in es}
    recs = {}
    for p in sorted((root / "raw" / "_receipts").glob("*.json")):
        r = json.loads(p.read_text())
        k = f"{r['source_id']}/{r['name']}"
        # the role is a declaration (acquisition.yaml), not content: receipts stay immutable, the lock carries the
        # current declared role and keeps the role recorded at acquisition when they differ
        if k in declared and declared[k] != r.get("role"):
            r = {**r, "role_at_acquisition": r.get("role"), "role": declared[k]}
        recs[k] = r
    lock = {"schema_version": "1.0.0", "generated_utc": utcnow(), "root_relative": "raw/", "entries": recs}
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    lock_path.write_text(json.dumps(lock, indent=1, sort_keys=True))
    return lock
