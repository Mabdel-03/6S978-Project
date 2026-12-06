"""In-process mock engine for infrastructure validation (WP1 / G1). Never used for a reported result.

Modes
-----
oracle          answer from an answers file (episode_id -> submission object), plus a tiny profile
abstain         abstain on every query
malformed       unparseable native output -> invalid_output (raw preserved)
schema_invalid  parseable but schema-violating submission -> invalid_output
length_limit    truncated native output -> length_limit
unsupported     unsupported_interface (must surface as infrastructure, never a zero)
crash           engine raises -> service_error/engine_crashed
die             the whole service process exits mid-request (T-H05 killed service)
hang            sleeps past the budget -> service_error/timeout
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

from ..hashing import sha256_obj
from ..schemas.base import SCHEMA_VERSION
from ..schemas.service import ServiceRequest
from .engine import EngineCrashed, EngineOutput, EngineProfile

MODES = ("oracle", "abstain", "malformed", "schema_invalid", "length_limit", "unsupported", "crash", "die",
         "hang")


def _usage(prompt: int | None = 11, gen: int | None = 7) -> dict[str, Any]:
    return {"prompt_tokens": prompt, "generated_tokens": gen, "reasoning_tokens": None, "n_calls": 1,
            "native_profile_draws": None, "wall_time_s": None, "peak_memory_mb": None, "hardware": "cpu",
            "backend": "mock", "truncated": False}


def _ans(q, **kw) -> dict[str, Any]:
    return {"query_id": q.query_id, "prediction_kind": q.prediction_kind.value,
            "effect_scale": q.effect_scale.value, **kw}


class MockEngine:
    deterministic = True

    def __init__(self, mode: str, answers_file: Path | None = None, hang_s: float = 3600.0):
        if mode not in MODES:
            raise ValueError(mode)
        self.mode = mode
        self.name = f"mock-{mode}"
        self.hang_s = hang_s
        self.answers: dict[str, Any] = json.loads(Path(answers_file).read_text()) if answers_file else {}

    def capabilities(self) -> dict[str, Any]:
        return {"engine": self.name, "deterministic": True, "families": ["S01"], "mock": True}

    def predict(self, req: ServiceRequest) -> EngineOutput:
        ep = req.episode
        xform = sha256_obj({"mock": self.mode, "episode": req.episode_public_hash})
        m = self.mode
        if m == "die":
            os._exit(17)
        if m == "crash":
            raise EngineCrashed("injected engine crash")
        if m == "hang":
            time.sleep(self.hang_s)
        if m == "unsupported":
            return EngineOutput("unsupported_interface", None, None, _usage(None, None), None, xform,
                                failure_detail="mock: family not supported")
        if m == "malformed":
            return EngineOutput("invalid_output", None, '{"answers": [ {"query_id": ', _usage(), "stop", xform,
                                failure_code="unparseable_json", failure_detail="JSON ended mid-object")
        if m == "length_limit":
            return EngineOutput("length_limit", None, '{"answers": [', _usage(gen=4096), "length", xform,
                                failure_code="max_new_tokens", failure_detail="hit generation cap")
        if m == "schema_invalid":
            sub = {"schema_version": SCHEMA_VERSION, "episode_id": ep.episode_id,
                   "answers": [_ans(q, probabilities={"up": 0.9, "down": 0.9}) for q in ep.queries]}
            return EngineOutput("ok", sub, json.dumps(sub), _usage(), "stop", xform)
        if m == "abstain":
            sub = {"schema_version": SCHEMA_VERSION, "episode_id": ep.episode_id,
                   "answers": [_ans(q, abstain=True) for q in ep.queries]}
            return EngineOutput("abstained", sub, json.dumps(sub), _usage(), "stop", xform)
        # oracle
        sub = self.answers.get(ep.episode_id)
        if sub is None:
            raise EngineCrashed(f"no mock answer for episode {ep.episode_id}")
        import numpy as np

        prof = EngineProfile(name="mock_delta", genes=np.array(["A", "B"], dtype="U"),
                             values=np.array([0.0, -2.0], dtype=np.float32), effect_scale="synthetic_linear_delta",
                             reference_frame="synthetic_baseline", kind="delta_profile")
        return EngineOutput("ok", dict(sub), json.dumps(sub, sort_keys=True), _usage(), "stop", xform,
                            profiles=[prof])
