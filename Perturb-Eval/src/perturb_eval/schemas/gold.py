"""Private gold contract (spec §9.6). Lives only in private bundles / verifier tests."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import Field, model_validator

from .base import StrictModel
from .enums import ClaimRelation, InferenceScope, LabelState, MolecularLayer, TruthType


class ScorerSpec(StrictModel):
    family: str
    version: str
    config: dict[str, Any]


class GoldQuery(StrictModel):
    query_id: str
    eligible: bool
    ineligibility_reason: str | None
    label_state: LabelState | None
    categorical_label: str | None
    point_estimate: float | None
    interval: tuple[float, float] | None
    eligible_metrics: list[str]
    accepted_alternatives: list[str]
    cluster_id: str
    experimental_units: list[str]
    strata: dict[str, str]

    @model_validator(mode="after")
    def _rules(self) -> "GoldQuery":
        if not self.eligible and not self.ineligibility_reason:
            raise ValueError("ineligible gold queries must say why")
        if self.eligible and self.label_state is None and self.categorical_label is None and self.point_estimate is None:
            raise ValueError("eligible gold query needs a label, category or point estimate")
        if self.interval is not None and not (self.interval[0] <= self.interval[1]):
            raise ValueError("interval lower bound exceeds upper bound")
        if self.label_state is LabelState.unresolved and self.eligible:
            raise ValueError("unresolved labels are not eligible for determinate scoring")
        return self


class ReferenceClaim(StrictModel):
    ref_claim_id: str
    subject: str
    relation: ClaimRelation
    object: str
    molecular_layer: MolecularLayer
    context_scope: str
    evidence_tier: Literal["direct_experimental", "indirect_experimental", "curated_database", "review"]
    citations: list[str] = Field(min_length=1)
    quoted_spans: list[str] = Field(min_length=1)
    status: Literal["draft_unreviewed", "llm_reviewed", "human_reviewed", "unassessable"]


class DiagnosticArm(StrictModel):
    arm_id: str
    description: str
    measured_label: str | None
    measured: bool


class MechanismReference(StrictModel):
    narrowest_supported_claims: list[ReferenceClaim]
    alternatives: list[str]
    disqualifying_contradictions: list[str]
    context_assumptions: list[str]
    diagnostic_arms: list[DiagnosticArm]
    frozen_sha256: str | None


class Provenance(StrictModel):
    source_ids: list[str]
    lineage_component_ids: list[str]
    split_profile: str
    partition: Literal["train", "dev", "test", "smoke", "pilot"]
    parent_episode_id: str


class Gold(StrictModel):
    schema_version: str
    episode_id: str
    truth_type: TruthType
    inference_scope: InferenceScope
    label_policy_id: str
    label_policy_sha256: str | None
    scorer: ScorerSpec
    queries: list[GoldQuery] = Field(min_length=1)
    mechanism_reference: MechanismReference | None
    provenance: Provenance

    @model_validator(mode="after")
    def _unique(self) -> "Gold":
        qids = [q.query_id for q in self.queries]
        if len(set(qids)) != len(qids):
            raise ValueError("duplicate gold query_id")
        return self
