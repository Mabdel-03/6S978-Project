"""Engine contract behind the front-end. Engines never compute artifact hashes or touch the ledger.

Real engines (vLLM / HF / CellWhisperer workers) live in other Python environments and speak JSON-lines
over a unix socket (``perturb_eval.engines``); ``SocketEngine`` adapts them to this protocol. The mock
engine (``services.mock_engine``) implements it in-process for infrastructure tests.
"""

from __future__ import annotations

import io
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Protocol

from ..schemas.service import ServiceRequest

EngineStatus = Literal["ok", "abstained", "invalid_output", "length_limit", "unsupported_interface"]


class EngineCrashed(RuntimeError):
    """Engine raised or died; the front-end answers service_error/engine_crashed (infra, no reward)."""


class EngineUnavailable(RuntimeError):
    pass


@dataclass
class EngineProfile:
    name: str  # becomes profiles/<name>.npz
    genes: Any  # 1-D unicode numpy array
    values: Any  # 1-D or 2-D float numpy array, first axis aligned to genes
    effect_scale: str
    reference_frame: str
    kind: str  # delta_profile | ranked_genes | posterior_profile


@dataclass
class EngineOutput:
    status: EngineStatus
    submission: dict[str, Any] | None
    raw_text: str | None
    usage: dict[str, Any]
    finish_reason: str | None
    input_transform_sha256: str | None
    failure_code: str | None = None
    failure_detail: str | None = None
    profiles: list[EngineProfile] = field(default_factory=list)


class Engine(Protocol):
    name: str
    deterministic: bool

    def capabilities(self) -> dict[str, Any]: ...

    def predict(self, req: ServiceRequest) -> EngineOutput: ...


_ZIP_EPOCH = (1980, 1, 1, 0, 0, 0)


def npz_bytes(arrays: dict[str, Any]) -> bytes:
    """Byte-deterministic .npz (fixed zip timestamps, sorted members, stored, no pickle)."""
    import numpy as np

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_STORED) as zf:
        for key in sorted(arrays):
            arr = np.ascontiguousarray(arrays[key])
            if arr.dtype.kind == "O":
                raise ValueError("object arrays are not allowed in profiles")
            member = io.BytesIO()
            np.lib.format.write_array(member, arr, allow_pickle=False)
            info = zipfile.ZipInfo(f"{key}.npy", date_time=_ZIP_EPOCH)
            info.external_attr = 0o644 << 16
            zf.writestr(info, member.getvalue())
    return buf.getvalue()


def write_bytes_atomic(path: Path, data: bytes) -> None:
    import os

    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != data:
            raise RuntimeError(f"content-addressed path {path} already holds different bytes")
        return
    import threading
    import uuid

    # unique per writer: concurrent threads (or processes) may write the same content-addressed path; each renames
    # its own complete temp file over it (identical bytes), so no writer can lose or tear another's file
    tmp = path.with_name(f".{path.name}.tmp-{os.getpid()}-{threading.get_ident()}-{uuid.uuid4().hex[:8]}")
    with open(tmp, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
