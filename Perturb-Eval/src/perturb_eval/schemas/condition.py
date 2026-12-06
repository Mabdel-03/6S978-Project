"""Canonical (private) condition record (spec §9.2). All context keys must be explicit."""

from __future__ import annotations

from typing import Any

from pydantic import Field, model_validator

from .base import StrictModel
from .enums import EffectScale, InferenceScope
from .episode import Dose, Intervention


class CanonicalContext(StrictModel):
    species: str
    cell_line: str | None
    cell_type: str | None
    state: str | None
    donor: str | None
    protocol: str | None
    batch: str | None
    time_value: float | None
    time_unit: str | None


class QCRecord(StrictModel):
    n_cells_raw: int = Field(ge=0)
    n_cells_retained: int = Field(ge=0)
    filters: list[str]
    exclusion_reasons: list[str]
    passed: bool


class Condition(StrictModel):
    condition_id: str
    source_id: str
    lineage_ids: list[str]
    context: CanonicalContext
    interventions: list[Intervention]
    targets: list[dict[str, Any]]  # canonical + original IDs
    dose: Dose | None
    guide_ids: list[str]
    control_condition_ids: list[str]
    biological_unit_ids: list[str]
    counts_ref: str
    qc: QCRecord
    effect_scale: EffectScale
    inference_scope: InferenceScope
    is_control: bool

    @model_validator(mode="after")
    def _controls(self) -> "Condition":
        if not self.is_control and not self.control_condition_ids:
            raise ValueError("treated conditions need explicit matched controls")
        return self
