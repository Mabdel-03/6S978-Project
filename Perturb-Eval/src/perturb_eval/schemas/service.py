"""Model-service HTTP protocol (spec §17.3): typed request and discriminated response union."""

from __future__ import annotations

from typing import Annotated, Any, Literal, Union

from pydantic import Field

from .base import StrictModel
from .execution import Usage
from .episode import Episode
from .submission import Submission

PROTOCOL_VERSION = "pe-service-1"
SHA_RE = r"^[0-9a-f]{64}$"


class Budget(StrictModel):
    max_generated_tokens: int = Field(gt=0)
    max_calls: int = Field(gt=0)
    max_profile_draws: int = Field(ge=0)
    timeout_s: float = Field(gt=0)


class ServiceRequest(StrictModel):
    protocol_version: Literal["pe-service-1"]
    request_id: str = Field(pattern=r"^[0-9a-f]{64}$")
    run_id: str
    episode_public_hash: str = Field(pattern=SHA_RE)
    system_id: str
    model_manifest_hash: str = Field(pattern=SHA_RE)
    episode: Episode
    instruction_sha256: str = Field(pattern=SHA_RE)
    budget: Budget
    seed: int
    draw_index: int = Field(ge=0)
    view: str
    profile_handles: list[str]
    replay_only: bool
    bypass_ledger: bool


class Timing(StrictModel):
    queued_s: float | None
    compute_s: float | None
    total_s: float | None


class _RespBase(StrictModel):
    protocol_version: Literal["pe-service-1"]
    request_id: str
    system_manifest_hash: str = Field(pattern=SHA_RE)
    native_output_ref: str | None
    native_output_sha256: str | None
    usage: Usage
    timing: Timing
    input_transform_hash: str | None
    finish_reason: str | None
    served_from: Literal["generated", "ledger_replay", "profile_cache"]
    profiles: list[dict[str, Any]] = Field(default_factory=list)


class OkResponse(_RespBase):
    status: Literal["ok"]
    submission: Submission


class AbstainedResponse(_RespBase):
    status: Literal["abstained"]
    submission: Submission


class ModelFailure(StrictModel):
    code: str
    detail: str


class InvalidOutputResponse(_RespBase):
    status: Literal["invalid_output"]
    failure: ModelFailure


class LengthLimitResponse(_RespBase):
    status: Literal["length_limit"]
    failure: ModelFailure


class ServiceErrorResponse(StrictModel):
    protocol_version: Literal["pe-service-1"]
    request_id: str
    status: Literal["service_error"]
    error_code: Literal[
        "input_contract_mismatch",
        "manifest_mismatch",
        "engine_unavailable",
        "engine_crashed",
        "timeout",
        "ledger_miss_in_replay",
        "handle_not_allowed",
        "internal",
    ]
    detail: str


class UnsupportedResponse(StrictModel):
    protocol_version: Literal["pe-service-1"]
    request_id: str
    status: Literal["unsupported_interface"]
    detail: str


ServiceResponse = Annotated[
    Union[
        OkResponse,
        AbstainedResponse,
        InvalidOutputResponse,
        LengthLimitResponse,
        ServiceErrorResponse,
        UnsupportedResponse,
    ],
    Field(discriminator="status"),
]
