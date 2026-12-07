"""Submission contract (spec §9.5). Structural validation only; semantic checks live in scoring."""

from __future__ import annotations

import math
from typing import Literal

from pydantic import Field, field_validator, model_validator

from .base import SCHEMA_VERSION, StrictModel
from .enums import ClaimRelation, EffectScale, MolecularLayer, PredictionKind, ReferenceFrame

SHA_RE = r"^[0-9a-f]{64}$"
PROB_REJECT_TOL = 1e-3  # |sum-1| above this is a substantial violation -> invalid
PROB_EXACT_TOL = 1e-6  # within this no normalization is needed


class Answer(StrictModel):
    query_id: str
    prediction_kind: PredictionKind
    label: str | None = None
    probabilities: dict[str, float] | None = None
    predicted_effect: float | None = None
    effect_scale: EffectScale
    reference_frame: ReferenceFrame | None = None
    abstain: bool = False
    evidence_ids: list[str] = Field(default_factory=list)

    @field_validator("probabilities")
    @classmethod
    def _probs(cls, v: dict[str, float] | None) -> dict[str, float] | None:
        if v is None:
            return v
        if not v:
            raise ValueError("empty probability vector")
        for k, p in v.items():
            if not math.isfinite(p) or p < 0:
                raise ValueError(f"probability for {k} must be finite and nonnegative")
        s = sum(v.values())
        if abs(s - 1.0) > PROB_REJECT_TOL:
            raise ValueError(f"probabilities sum to {s}, outside tolerance")
        return v

    @model_validator(mode="after")
    def _abstain(self) -> "Answer":
        if self.abstain and (self.label is not None or self.predicted_effect is not None):
            raise ValueError("an abstained answer carries no label or effect")
        if len(set(self.evidence_ids)) != len(self.evidence_ids):
            raise ValueError("duplicate evidence_ids")
        return self


class DiagnosticPrediction(StrictModel):
    arm_id: str
    predicted_label: str


class Claim(StrictModel):
    claim_id: str
    query_ids: list[str]
    subject: str = Field(min_length=1, max_length=200)
    relation: ClaimRelation
    object: str = Field(min_length=1, max_length=200)
    molecular_layer: MolecularLayer
    context_scope: str = Field(max_length=200)
    evidence_ids: list[str]
    confidence: float = Field(ge=0.0, le=1.0)
    assumption: bool = False
    diagnostic_prediction: DiagnosticPrediction | None = None


class ProfileArtifact(StrictModel):
    path: str = Field(pattern=r"^profiles/[A-Za-z0-9_.\-]{1,96}\.npz$")
    sha256: str = Field(pattern=SHA_RE)
    shape: list[int] = Field(min_length=1, max_length=2)
    gene_universe_sha256: str = Field(pattern=SHA_RE)
    effect_scale: EffectScale
    reference_frame: ReferenceFrame
    kind: Literal["delta_profile", "ranked_genes", "posterior_profile"]


class Submission(StrictModel):
    schema_version: str
    episode_id: str
    answers: list[Answer]
    claims: list[Claim] = Field(default_factory=list, max_length=5)
    rationale: str | None = Field(default=None, max_length=20000)
    profile_artifacts: list[ProfileArtifact] = Field(default_factory=list)

    @field_validator("schema_version")
    @classmethod
    def _ver(cls, v: str) -> str:
        if v != SCHEMA_VERSION:
            raise ValueError(f"unsupported schema_version {v}")
        return v

    @model_validator(mode="after")
    def _unique(self) -> "Submission":
        qids = [a.query_id for a in self.answers]
        if len(set(qids)) != len(qids):
            raise ValueError("duplicate query answers")
        cids = [c.claim_id for c in self.claims]
        if len(set(cids)) != len(cids):
            raise ValueError("duplicate claim_id")
        paths = [p.path for p in self.profile_artifacts]
        if len(set(paths)) != len(paths):
            raise ValueError("duplicate profile artifact path")
        kinds = [p.kind for p in self.profile_artifacts]
        if len(set(kinds)) != len(kinds):
            raise ValueError("duplicate profile artifact kind")  # one artifact per kind: never a silent choice
        return self
