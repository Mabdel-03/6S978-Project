"""Replay-only engine for the CPU Harbor phase of predict-then-package (DR-003).

The front-end serves every request from the run's ledger (``served_from = ledger_replay``) before an engine is
consulted. This engine exists so a replay service never generates: a request that reaches it (a ledger miss outside
``replay_only``, or a live-audit request) is an infrastructure error, never a fabricated or scored answer. The live
audit is executed on the GPU right after generation (``runs.predict.run_plan``), so the Harbor phase runs with
``live_audit_fraction = 0``.
"""

from __future__ import annotations

from typing import Any

from ..schemas.service import ServiceRequest
from .engine import EngineOutput, EngineUnavailable


class ReplayOnlyEngine:
    def __init__(self, system_id: str, deterministic: bool = False):
        self.name = f"replay-only:{system_id}"
        self.deterministic = deterministic

    def capabilities(self) -> dict[str, Any]:
        return {"engine": self.name, "replay_only": True}

    def predict(self, req: ServiceRequest) -> EngineOutput:
        raise EngineUnavailable("replay-only service: request not in the ledger (generation happens on the GPU)")
