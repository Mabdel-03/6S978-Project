"""``runs/<run_id>/services.json``: logical service name -> live endpoint (written by the serve job after
its health check, read by the trusted agent at trial time). Tokens never appear here, only the path of a
mode-600 token file, because Harbor scrubs secret-looking env vars and job YAMLs are archived.

Storage is lock-free: each service owns one entry file ``services.json.d/<name>.json`` written atomically
(tmp + rename), and readers merge the directory. ``flock`` on the BCS NFS mount backs off in 30-second steps
under contention (observed: 10 concurrent registrations took > 90 s), so no lock is taken. A legacy
single-file ``services.json`` is still read, and a directory entry wins over it.
"""

from __future__ import annotations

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


def _entries_dir(path: Path) -> Path:
    path = Path(path)
    return path.with_name(path.name + ".d")


def read_services(path: Path) -> dict[str, ServiceEntry]:
    path = Path(path)
    out: dict[str, Any] = {}
    if path.exists():
        out.update(json.loads(path.read_text()).get("services", {}))
    d = _entries_dir(path)
    if d.is_dir():
        for p in sorted(d.glob("*.json")):
            try:
                out[p.stem] = json.loads(p.read_text())
            except (FileNotFoundError, json.JSONDecodeError):  # unregistered between glob and read
                continue
    if not out and not path.exists() and not d.is_dir():
        raise FileNotFoundError(f"no service registry at {path}")
    return {k: ServiceEntry.model_validate(v) for k, v in out.items()}


def _check_name(name: str) -> None:
    if not name or "/" in name or name.startswith("."):
        raise ValueError(f"bad service name {name!r}")


def register_service(path: Path, name: str, entry: ServiceEntry) -> None:
    """Atomically (re)write this service's own entry file; no lock is needed because no file is shared."""
    _check_name(name)
    d = _entries_dir(path)
    d.mkdir(parents=True, exist_ok=True)
    tmp = d / f".{name}.tmp-{os.getpid()}"
    tmp.write_text(json.dumps(entry.model_dump(mode="json"), indent=1, sort_keys=True))
    os.replace(tmp, d / f"{name}.json")


def unregister_service(path: Path, name: str, pid: int) -> None:
    """Remove the entry only if it still belongs to this process (a restarted service keeps its new entry)."""
    _check_name(name)
    p = _entries_dir(path) / f"{name}.json"
    try:
        cur = json.loads(p.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return
    if cur.get("pid") == pid:
        p.unlink(missing_ok=True)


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
