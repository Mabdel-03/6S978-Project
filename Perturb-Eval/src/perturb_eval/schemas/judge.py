"""LLM-judge verdict schema (decision DR-001; spec §14.2 rubric dimensions).

Diagnostic commitment is scored deterministically against measured arms, not by the judge.
"""

from __future__ import annotations

from typing import Literal

from pydantic import Field

from .base import StrictModel
from .enums import SupportStatus

Score = Literal[0, 1, 2, "unassessable"]


class ClaimVerdict(StrictModel):
    claim_index: int = Field(ge=0, le=4)
    input_grounding: Score
    independent_support: Score
    molecular_semantics: Score
    context_uncertainty: Score
    support_status: SupportStatus
    reference_claim_ids: list[str]
    mapped_diagnostic_arm: str | None
    rationale: str = Field(max_length=800)


class JudgeVerdict(StrictModel):
    item_id: str
    claims: list[ClaimVerdict] = Field(max_length=5)
    overall_note: str = Field(max_length=800)


def verdict_json_schema() -> dict:
    """JSON schema passed to output_config.format (additionalProperties false everywhere)."""
    claim = {
        "type": "object",
        "properties": {
            "claim_index": {"type": "integer"},
            "input_grounding": {"enum": [0, 1, 2, "unassessable"]},
            "independent_support": {"enum": [0, 1, 2, "unassessable"]},
            "molecular_semantics": {"enum": [0, 1, 2, "unassessable"]},
            "context_uncertainty": {"enum": [0, 1, 2, "unassessable"]},
            "support_status": {"enum": [s.value for s in SupportStatus]},
            "reference_claim_ids": {"type": "array", "items": {"type": "string"}},
            "mapped_diagnostic_arm": {"anyOf": [{"type": "string"}, {"type": "null"}]},
            "rationale": {"type": "string"},
        },
        "required": [
            "claim_index", "input_grounding", "independent_support", "molecular_semantics",
            "context_uncertainty", "support_status", "reference_claim_ids", "mapped_diagnostic_arm",
            "rationale",
        ],
        "additionalProperties": False,
    }
    return {
        "type": "object",
        "properties": {
            "item_id": {"type": "string"},
            "claims": {"type": "array", "items": claim},
            "overall_note": {"type": "string"},
        },
        "required": ["item_id", "claims", "overall_note"],
        "additionalProperties": False,
    }
