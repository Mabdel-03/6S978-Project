"""LLM-judge verdict schemas (decision DR-001; spec §14.2 rubric dimensions).

Two layers:

* Host records (``JudgeVerdict``, ``InterpretationVerdict``, ``ReferenceReview``): strict Pydantic models, integer
  scores, used for storage, agreement statistics and export.
* Wire schemas (``*_wire_schema``): what is sent as ``output_config.format``. Scores travel as the strings "0", "1",
  "2" (one JSON type per enum, ``additionalProperties: false`` everywhere) and are converted by ``from_wire``.

Diagnostic commitment is scored deterministically against measured arms, never by the judge; the judge only maps
free text to a listed arm id (``mapped_diagnostic_arm``).
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import Field

from .base import StrictModel
from .enums import SupportStatus

Score = Literal[0, 1, 2, "unassessable"]
IScore = Literal[0, 1, 2, "unassessable", "not_applicable"]
MECH_DIMS = ("input_grounding", "independent_support", "molecular_semantics", "context_uncertainty")
INTERP_DIMS = ("process_correctness", "unsupported_specificity", "membership_grounding",
               "feature_direction_grounding", "independent_support")
INTERP_APPLICABLE = {
    "I01": {"process_correctness", "unsupported_specificity", "membership_grounding"},
    "I02": {"unsupported_specificity", "feature_direction_grounding", "independent_support"},
}


class ClaimVerdict(StrictModel):
    claim_index: int = Field(ge=0, le=4)
    input_grounding: Score
    independent_support: Score
    molecular_semantics: Score
    context_uncertainty: Score
    support_status: SupportStatus
    reference_claim_ids: list[str]
    mapped_diagnostic_arm: str | None
    rationale: str = Field(max_length=1200)


class JudgeVerdict(StrictModel):
    item_id: str
    claims: list[ClaimVerdict] = Field(max_length=5)
    overall_note: str = Field(max_length=1200)


class InterpretationVerdict(StrictModel):
    item_id: str
    process_correctness: IScore
    unsupported_specificity: IScore
    membership_grounding: IScore
    feature_direction_grounding: IScore
    independent_support: IScore
    n_claims_assessed: int = Field(ge=0, le=20)
    n_unsupported_claims: int = Field(ge=0, le=20)
    rationale: str = Field(max_length=1200)


class SpanCheck(StrictModel):
    reference_claim_id: str
    span_status: Literal["verbatim", "paraphrase_close", "not_found", "source_unreachable"]
    semantic_status: Literal["consistent", "overstated", "wrong_layer", "wrong_sign", "wrong_context", "unsupported"]
    recommendation: Literal["keep", "revise", "set_unassessable"]
    revised_wording: str | None = Field(max_length=600)
    note: str = Field(max_length=800)


class ReferenceReview(StrictModel):
    reference_id: str
    checks: list[SpanCheck]


# ----------------------------------------------------------------------------------------------- wire schemas


def _str_score(extra: tuple[str, ...] = ("unassessable",)) -> dict:
    return {"type": "string", "enum": ["0", "1", "2", *extra]}


def _obj(props: dict[str, Any]) -> dict:
    return {"type": "object", "properties": props, "required": list(props), "additionalProperties": False}


def verdict_wire_schema() -> dict:
    claim = _obj({
        "claim_index": {"type": "integer"},
        **{d: _str_score() for d in MECH_DIMS},
        "support_status": {"type": "string", "enum": [s.value for s in SupportStatus]},
        "reference_claim_ids": {"type": "array", "items": {"type": "string"}},
        "mapped_diagnostic_arm": {"anyOf": [{"type": "string"}, {"type": "null"}]},
        "rationale": {"type": "string"},
    })
    return _obj({"item_id": {"type": "string"}, "claims": {"type": "array", "items": claim},
                 "overall_note": {"type": "string"}})


def interpretation_wire_schema() -> dict:
    return _obj({"item_id": {"type": "string"},
                 **{d: _str_score(("unassessable", "not_applicable")) for d in INTERP_DIMS},
                 "n_claims_assessed": {"type": "integer"}, "n_unsupported_claims": {"type": "integer"},
                 "rationale": {"type": "string"}})


def reference_review_wire_schema() -> dict:
    check = _obj({
        "reference_claim_id": {"type": "string"},
        "span_status": {"type": "string", "enum": ["verbatim", "paraphrase_close", "not_found", "source_unreachable"]},
        "semantic_status": {"type": "string", "enum": ["consistent", "overstated", "wrong_layer", "wrong_sign",
                                                       "wrong_context", "unsupported"]},
        "recommendation": {"type": "string", "enum": ["keep", "revise", "set_unassessable"]},
        "revised_wording": {"anyOf": [{"type": "string"}, {"type": "null"}]},
        "note": {"type": "string"},
    })
    return _obj({"reference_id": {"type": "string"}, "checks": {"type": "array", "items": check}})


def verdict_json_schema() -> dict:
    """Back-compatible name: the wire schema for mechanism verdicts."""
    return verdict_wire_schema()


def _score(v: Any) -> Any:
    return int(v) if v in ("0", "1", "2") else v


def from_wire(kind: str, obj: dict) -> StrictModel:
    """Convert a wire JSON object (string scores) into the strict host record; raises on any violation."""
    if kind == "mechanism":
        claims = [{**c, **{d: _score(c[d]) for d in MECH_DIMS}} for c in obj["claims"]]
        return JudgeVerdict.model_validate({**obj, "claims": claims})
    if kind == "interpretation":
        return InterpretationVerdict.model_validate({**obj, **{d: _score(obj[d]) for d in INTERP_DIMS}})
    if kind == "reference_review":
        return ReferenceReview.model_validate(obj)
    raise ValueError(f"unknown verdict kind {kind}")
