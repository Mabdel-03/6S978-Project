"""Model manifest (spec §11.8) and system declaration."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import Field

from .base import StrictModel
from .enums import Capability, ExecutionRegime, ExposureStatus

SHA_RE = r"^[0-9a-f]{64}$"


class Checkpoint(StrictModel):
    repo_id: str
    revision: str = Field(pattern=r"^[0-9a-f]{7,40}$")
    local_snapshot: str | None
    files: dict[str, str]  # relative path -> sha256
    license: str
    base_architecture: str
    biological_training_stage: str


class Component(StrictModel):
    name: str
    kind: Literal["tokenizer", "decoder", "mean_shift", "projector", "encoder", "kg_sentences",
                  "calibrator", "retrieval_index", "overlay", "adapter_weights", "code"]
    ref: str
    sha256: str = Field(pattern=SHA_RE)
    lineage: str | None


class Decoding(StrictModel):
    do_sample: bool
    temperature: float | None
    top_p: float | None
    top_k: int | None
    min_p: float | None
    max_new_tokens: int = Field(gt=0)
    enable_thinking: bool | None
    extra: dict[str, Any]


class ContextLimit(StrictModel):
    max_positions: int = Field(gt=0)
    evidence: str


class ModelManifest(StrictModel):
    schema_version: str
    system_id: str
    display_name: str
    execution_regime: ExecutionRegime
    checkpoint: Checkpoint
    components: list[Component]
    native_interface: str
    native_input_frames: list[str]
    native_output_frames: list[str]
    context_limit: ContextLimit
    capabilities: dict[str, Capability]
    prompt_resources: dict[str, str]  # task -> prompt file sha256
    decoding: Decoding
    precision: Literal["bf16", "fp16", "fp32"]
    backend: Literal["vllm", "hf", "cw_native", "cpu", "composite"]
    engine_env: str
    env_lock_sha256: str | None
    exposure: dict[str, ExposureStatus]
    parent_system_id: str | None
    notes: list[str]
