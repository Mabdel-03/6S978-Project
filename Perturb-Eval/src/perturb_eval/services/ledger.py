"""Append-only request ledger (plan: predict-then-package).

One JSONL file per (run, system, writer shard) under ``runs/<run_id>/ledger/<system_id>/``. Every line is
a canonical JSON record carrying its own sha256. Readers load every shard of a system; a request_id that
appears twice with different response bytes is a hard error (non-idempotent generation must never be
silently overwritten). Appends take an exclusive flock and fsync before returning.
"""

from __future__ import annotations

import fcntl
import json
import os
import threading
from pathlib import Path
from typing import Any

from ..hashing import canonical_bytes, sha256_bytes, sha256_obj


class LedgerCorrupt(RuntimeError):
    pass


class LedgerConflict(RuntimeError):
    pass


def _seal(record: dict[str, Any]) -> dict[str, Any]:
    body = {k: v for k, v in record.items() if k != "record_sha256"}
    return {**body, "record_sha256": sha256_obj(body)}


def _check(record: dict[str, Any], where: str) -> None:
    body = {k: v for k, v in record.items() if k != "record_sha256"}
    if record.get("record_sha256") != sha256_obj(body):
        raise LedgerCorrupt(f"record hash mismatch in {where}")


class RequestLedger:
    def __init__(self, system_dir: Path, writer: str):
        if not writer.replace("-", "").replace("_", "").isalnum():
            raise ValueError("writer shard name must be alphanumeric")
        self.dir = Path(system_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.path = self.dir / f"{writer}.jsonl"
        self._lock = threading.Lock()
        self._index: dict[str, dict[str, Any]] = {}
        self.reload()

    def reload(self) -> None:
        idx: dict[str, dict[str, Any]] = {}
        for shard in sorted(self.dir.glob("*.jsonl")):
            with open(shard, "rb") as f:
                for n, line in enumerate(f, 1):
                    if not line.strip():
                        continue
                    if not line.endswith(b"\n"):
                        # torn final line from a killed writer: ignore it, it was never acknowledged
                        break
                    rec = json.loads(line)
                    _check(rec, f"{shard.name}:{n}")
                    rid = rec["request_id"]
                    prev = idx.get(rid)
                    if prev is not None and prev["response_sha256"] != rec["response_sha256"]:
                        raise LedgerConflict(f"request {rid} recorded twice with different responses")
                    idx.setdefault(rid, rec)
        self._index = idx

    def __len__(self) -> int:
        return len(self._index)

    def get(self, request_id: str) -> dict[str, Any] | None:
        return self._index.get(request_id)

    def request_ids(self) -> list[str]:
        return sorted(self._index)

    def append(self, *, request_id: str, request_sha256: str, response: dict[str, Any],
               engine: str, created_utc: str, extra: dict[str, Any] | None = None) -> dict[str, Any]:
        resp_bytes = canonical_bytes(response)
        rec = _seal({"request_id": request_id, "request_sha256": request_sha256, "engine": engine,
                     "created_utc": created_utc, "response": response,
                     "response_sha256": sha256_bytes(resp_bytes), **(extra or {})})
        line = canonical_bytes(rec) + b"\n"
        with self._lock:
            prev = self._index.get(request_id)
            if prev is not None:
                if prev["response_sha256"] != rec["response_sha256"]:
                    raise LedgerConflict(f"request {request_id} already recorded with a different response")
                return prev
            fd = os.open(self.path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o640)
            try:
                fcntl.flock(fd, fcntl.LOCK_EX)
                os.write(fd, line)
                os.fsync(fd)
            finally:
                fcntl.flock(fd, fcntl.LOCK_UN)
                os.close(fd)
            self._index[request_id] = rec
        return rec


def count_events(ledger_root: Path) -> int:
    """Total ledger lines across all systems (T-H06: regrade must add zero)."""
    n = 0
    for p in Path(ledger_root).rglob("*.jsonl"):
        with open(p, "rb") as f:
            n += sum(1 for line in f if line.strip())
    return n
