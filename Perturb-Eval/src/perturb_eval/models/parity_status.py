"""Declared parity outcomes (configs/models/parity.yaml ``<name>_outcome`` blocks).

Every result row of a system whose engine parity was assessed carries its ``parity_status``. A system listed in no
outcome block has ``not_assessed``; production for a frozen model system needs an outcome (G5), checked by the caller.
A system listed in two outcome blocks is a configuration error.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ..paths import CONFIG_DIR


def parity_outcome(system_id: str, path: Path | None = None) -> dict[str, Any]:
    import yaml

    p = path or CONFIG_DIR / "models" / "parity.yaml"
    doc = yaml.safe_load(Path(p).read_text()) or {}
    hits = [(k, v) for k, v in doc.items()
            if k.endswith("_outcome") and isinstance(v, dict) and system_id in (v.get("systems") or [])]
    if len(hits) > 1:
        raise ValueError(f"{system_id} is listed in several parity outcome blocks: {[k for k, _ in hits]}")
    if not hits:
        return {"parity_status": "not_assessed", "decision": None, "block": None}
    k, v = hits[0]
    if not isinstance(v.get("parity_status"), str):
        raise ValueError(f"{p} block {k} has no parity_status")
    return {"parity_status": v["parity_status"], "decision": v.get("decision"), "block": k,
            "primary_receipt": v.get("primary_receipt")}
