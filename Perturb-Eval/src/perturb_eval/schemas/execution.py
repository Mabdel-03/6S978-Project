"""Trusted execution envelope (spec §9.7) and usage record (§17.3: missing != zero)."""

from __future__ import annotations

from typing import Literal

from pydantic import Field, model_validator

from .base import StrictModel
from .enums import ServedFrom, Status

SHA_RE = r"^[0-9a-f]{64}$"


class Usage(StrictModel):
    # All required-but-nullable: an unmeasured count is null, never 0.
    prompt_tokens: int | None
    generated_tokens: int | None
    reasoning_tokens: int | None
    n_calls: int | None
    native_profile_draws: int | None
    wall_time_s: float | None
    peak_memory_mb: float | None
    hardware: str | None
    backend: str | None
    truncated: bool | None

    @classmethod
    def unmeasured(cls) -> "Usage":
        return cls(
            prompt_tokens=None, generated_tokens=None, reasoning_tokens=None, n_calls=None,
            native_profile_draws=None, wall_time_s=None, peak_memory_mb=None, hardware=None,
            backend=None, truncated=None,
        )


class ArtifactHash(StrictModel):
    path: str
    sha256: str = Field(pattern=SHA_RE)
    size_bytes: int = Field(ge=0)


class ExecutionEnvelope(StrictModel):
    schema_version: str
    episode_id: str
    episode_public_sha256: str = Field(pattern=SHA_RE)
    request_id: str
    run_id: str
    system_id: str
    model_manifest_sha256: str = Field(pattern=SHA_RE)
    status: Status | Literal["in_progress"]
    finish_reason: str | None
    error_code: str | None
    usage: Usage
    raw_output_ref: str | None
    raw_output_sha256: str | None
    input_transform_sha256: str | None
    served_from: ServedFrom
    draw_index: int = Field(ge=0)
    seed: int
    submission: ArtifactHash | None
    profiles: list[ArtifactHash]
    oracle: bool

    @model_validator(mode="after")
    def _rules(self) -> "ExecutionEnvelope":
        st = self.status
        if st in (Status.ok, Status.abstained) and self.submission is None:
            raise ValueError("ok/abstained envelopes must reference a submission")
        if st in (Status.invalid_output, Status.length_limit) and self.submission is not None:
            raise ValueError("model-failure envelopes carry no accepted submission")
        if st in (Status.invalid_output, Status.length_limit) and not self.oracle and self.raw_output_ref is None:
            raise ValueError("model failures must preserve the raw output reference")
        if st == "in_progress" and (self.submission is not None or self.profiles):
            raise ValueError("in_progress envelope cannot reference artifacts")
        if st in (Status.infrastructure_error, Status.verifier_error, Status.unsupported_interface,
                  Status.unavailable_data, Status.context_overflow):
            raise ValueError(f"status {st} is handled by preflight/Harbor policy, not a trial envelope")
        if self.oracle and self.served_from is not ServedFrom.oracle:
            raise ValueError("oracle envelopes must declare served_from=oracle")
        return self
