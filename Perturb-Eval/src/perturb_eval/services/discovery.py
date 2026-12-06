"""``runs/<run_id>/services.json``: logical service name -> live endpoint (written by the serve job after
its health check, read by the trusted agent at trial time). Tokens never appear here, only the path of a
mode-600 token file, because Harbor scrubs secret-looking env vars and job YAMLs are archived.
"""

from __future__ import annotations

import fcntl
import json
import os
import stat
from pathlib import Path
from typing import Any

from pydantic import Field

from ..schemas.base import StrictModel

SHA_RE = r"^[0-9a-f]{64}$"


class ServiceEntry(StrictModel):
    url: str = Field(pattern=r"^http://127\.0\.0\.1:[0-9]{4,5}$")
    token_file: str
    system_id: str
    system_config_sha256: str = Field(pattern=SHA_RE)
    model_manifest_sha256: str = Field(pattern=SHA_RE)
    run_dir: str
    host: str
    pid: int
    started_utc: str


def read_services(path: Path) -> dict[str, ServiceEntry]:
    obj = json.loads(Path(path).read_text())
    return {k: ServiceEntry.model_validate(v) for k, v in obj.get("services", {}).items()}


def register_service(path: Path, name: str, entry: ServiceEntry) -> None:
    """Merge one entry under an exclusive lock; replace atomically."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    lock = os.open(str(path) + ".lock", os.O_CREAT | os.O_RDWR, 0o600)
    try:
        fcntl.flock(lock, fcntl.LOCK_EX)
        cur: dict[str, Any] = json.loads(path.read_text()) if path.exists() else {"services": {}}
        cur.setdefault("services", {})[name] = entry.model_dump(mode="json")
        tmp = path.with_name(f".{path.name}.tmp-{os.getpid()}")
        tmp.write_text(json.dumps(cur, indent=1, sort_keys=True))
        os.replace(tmp, path)
    finally:
        fcntl.flock(lock, fcntl.LOCK_UN)
        os.close(lock)


def unregister_service(path: Path, name: str, pid: int) -> None:
    path = Path(path)
    if not path.exists():
        return
    lock = os.open(str(path) + ".lock", os.O_CREAT | os.O_RDWR, 0o600)
    try:
        fcntl.flock(lock, fcntl.LOCK_EX)
        cur = json.loads(path.read_text())
        if cur.get("services", {}).get(name, {}).get("pid") == pid:
            del cur["services"][name]
            tmp = path.with_name(f".{path.name}.tmp-{os.getpid()}")
            tmp.write_text(json.dumps(cur, indent=1, sort_keys=True))
            os.replace(tmp, path)
    finally:
        fcntl.flock(lock, fcntl.LOCK_UN)
        os.close(lock)


def read_token(token_file: str | Path) -> str:
    p = Path(token_file)
    st = p.stat()
    if stat.S_IMODE(st.st_mode) & 0o077:
        raise PermissionError(f"token file {p} must be mode 600")
    if st.st_uid != os.getuid():
        raise PermissionError(f"token file {p} not owned by this user")
    tok = p.read_text().strip()
    if len(tok) < 32:
        raise ValueError("token too short")
    return tok


def write_token(token_file: Path) -> str:
    import secrets

    token_file = Path(token_file)
    token_file.parent.mkdir(parents=True, exist_ok=True)
    tok = secrets.token_hex(32)
    fd = os.open(token_file, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as f:
        f.write(tok)
    os.chmod(token_file, 0o600)
    return tok
