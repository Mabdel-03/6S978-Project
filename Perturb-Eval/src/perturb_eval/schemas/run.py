"""Run configuration (spec §20.3) and result rows (spec §23)."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import Field

from .base import StrictModel
from .enums import ExecutionRegime, ExposureStatus, InformationRegime, Status


class Cohort(StrictModel):
    selection: Literal["deterministic_group_sample", "all_eligible"]
    selection_seed: int
    max_parent_episodes_per_family: int | None
    preserve_complete_panels: bool


class Generation(StrictModel):
    seed: int
    draws: int = Field(ge=1, le=10)
    draw_subset: str | None


class Analysis(StrictModel):
    bootstrap_unit: str
    bootstrap_draws: int = Field(ge=100)
    primary_comparison_manifest: str | None


class Preflight(StrictModel):
    require_frozen_sources: bool
    require_model_manifest: bool
    require_no_private_input_dependency: bool
    require_supported_capability: bool


class RunConfig(StrictModel):
    schema_version: str
    plan_name: str
    release: str
    backend: Literal["docker", "singularity"]
    models: list[str] = Field(min_length=1)
    task_families: list[str] = Field(min_length=1)
    split_profile: str
    evidence_regimes: list[InformationRegime]
    views: list[str]
    execution_regime: ExecutionRegime
    cohort: Cohort
    generation: Generation
    analysis: Analysis
    preflight: Preflight
    live_audit_fraction: float = Field(ge=0.0, le=1.0)


class ResultRow(StrictModel):
    schema_version: str
    run_id: str
    plan_sha256: str
    system_id: str
    model_manifest_sha256: str
    episode_id: str
    parent_episode_id: str
    task_family: str
    view: str
    draw_index: int
    status: Status
    reward_valid: bool
    reward: float | None
    query_coverage: float | None
    submission_sha256: str | None
    scorer_version: str
    result_sha256: str
    exposure: ExposureStatus
    served_from: str
    metrics: dict[str, Any]
