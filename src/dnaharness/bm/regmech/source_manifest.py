"""Immutable source cache for the RegMech empirical source (spec 2.4, 5.4).

    download_source(cfg, cache_dir) -> SourceManifest   (.part + rename, pinned SHA-256, retrieval record)

A checksum mismatch raises SourceIntegrityError: a spec 24.4 STOP condition. Tar members are checked against
the direct files (they must be byte-identical, not independent sources) with traversal-safe reads.
"""
from __future__ import annotations

import datetime as _dt
import hashlib
import json
import tarfile
import urllib.request
from pathlib import Path
from typing import Dict, Optional

import yaml

from dnaharness import config

from .contracts import SourceFile, canonical_json

SOURCE_CFG = config.CONFIG_DIR / "regmech" / "source_kim2021.yaml"


class SourceIntegrityError(RuntimeError):
    """Pinned bytes differ, or an archive member is unsafe/inconsistent. Stop the empirical build."""


def load_source_cfg(path: Optional[Path] = None) -> dict:
    return yaml.safe_load(Path(path or SOURCE_CFG).read_text())


def sha256_file(p: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def source_root() -> Path:
    return Path(config.path("root")) / "bm" / "regmech" / "source"


def download_dir() -> Path:
    return source_root() / "downloads"


def _fetch(url: str, dest: Path) -> None:
    tmp = dest.with_name(dest.name + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "dnaharness-regmech/0.1 (research data fetch)"})
    with urllib.request.urlopen(req, timeout=300) as r, open(tmp, "wb") as fh:
        while True:
            b = r.read(1 << 20)
            if not b:
                break
            fh.write(b)
    tmp.rename(dest)


def _safe_member(tf: tarfile.TarFile, name: str) -> tarfile.TarInfo:
    m = tf.getmember(name)
    if m.name.startswith("/") or ".." in Path(m.name).parts or not m.isfile():
        raise SourceIntegrityError(f"unsafe or non-regular tar member {m.name!r}")
    return m


def download_source(cfg: Optional[dict] = None, cache_dir: Optional[Path] = None,
                    verify_only: bool = False) -> dict:
    """Fetch (unless present) and verify every pinned file; check tar members against the direct files.
    Returns the source manifest dict (also written to <source_root>/source_manifest.json)."""
    cfg = cfg or load_source_cfg()
    d = Path(cache_dir or download_dir())
    d.mkdir(parents=True, exist_ok=True)
    records: Dict[str, dict] = {}
    for key, f in cfg["files"].items():
        p = d / f["name"]
        retrieved = None
        if not p.exists():
            if verify_only:
                raise FileNotFoundError(p)
            _fetch(f["url"], p)
            retrieved = _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")
        got = sha256_file(p)
        if got != f["sha256"]:
            raise SourceIntegrityError(f"{p.name}: sha256 {got} != pinned {f['sha256']}")
        prev = _previous_record(d, key)
        rec = SourceFile(source_id=f"{cfg['source_id']}:{key}", accession=cfg["accession"], url=f["url"],
                         sha256=got, bytes=p.stat().st_size,
                         retrieved_at_utc=retrieved or (prev or {}).get("retrieved_at_utc") or "unknown",
                         license_status=cfg["license_status"], archive_members={})
        records[key] = rec.to_dict()
    # RAW.tar must contain the same three GSM files, byte-identical.
    tar_p = d / cfg["files"]["raw_tar"]["name"]
    members = {}
    with tarfile.open(tar_p) as tf:
        names = set(tf.getnames())
        for key in ("design", "fasta", "plasmid"):
            nm = cfg["files"][key]["name"]
            if nm not in names:
                raise SourceIntegrityError(f"{tar_p.name} lacks member {nm}")
            m = _safe_member(tf, nm)
            h = hashlib.sha256(tf.extractfile(m).read()).hexdigest()
            if h != cfg["files"][key]["sha256"]:
                raise SourceIntegrityError(f"tar member {nm} sha256 {h} != direct file {cfg['files'][key]['sha256']}")
            members[nm] = h
    records["raw_tar"]["archive_members"] = members
    manifest = {"schema_version": "regmech.source_manifest.v1", "source_id": cfg["source_id"],
                "accession": cfg["accession"], "parser_version": cfg["parser_version"],
                "files": records}
    manifest["manifest_sha256"] = hashlib.sha256(canonical_json(
        {k: v for k, v in manifest.items() if k != "manifest_sha256"}).encode()).hexdigest()
    out = source_root() / "source_manifest.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(manifest, indent=2, sort_keys=True))
    return manifest


def _previous_record(d: Path, key: str) -> Optional[dict]:
    p = d.parent / "source_manifest.json"
    if p.exists():
        try:
            return json.loads(p.read_text())["files"].get(key)
        except Exception:
            return None
    return None


def source_path(key: str, cfg: Optional[dict] = None) -> Path:
    cfg = cfg or load_source_cfg()
    p = download_dir() / cfg["files"][key]["name"]
    if not p.exists():
        raise FileNotFoundError(f"{p} missing: run `python -m dnaharness.bm.regmech.cli source download`")
    return p
