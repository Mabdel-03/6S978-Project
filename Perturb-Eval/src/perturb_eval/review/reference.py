"""Curated mechanism references (spec §10.3) and the judge-visible packet.

``mechanism_reference.json`` is drafted from primary literature only, before any model answer exists, then frozen
and hashed. Every claim carries at least one citation with a quoted span; the independent second review
(``claude-fable-5-2`` against the cached cited abstracts, DR-001/DR-051, ``review/refreview.py``) moves a claim from ``draft`` to ``llm_reviewed`` or, on a mismatch,
to a revised wording or ``unassessable``. ``human_reviewed`` is reserved for a later human calibration subset.

The packet shown to a judge contains the public inputs the answering system saw plus the reference claims,
alternatives, contradictions, assumptions and the diagnostic arms' ids/descriptions. It never contains a measured
arm outcome or the reference's implied arm predictions: diagnostic commitments are machine-scored.
"""

from __future__ import annotations

import json
from typing import Literal

from pydantic import Field, model_validator

from ..hashing import sha256_obj
from ..schemas.base import StrictModel
from ..schemas.enums import ClaimRelation, MolecularLayer

REF_ID = r"^[A-Za-z0-9][A-Za-z0-9_.:\-]{0,95}$"


class Citation(StrictModel):
    pmid: str | None = Field(pattern=r"^\d{1,9}$")
    doi: str | None = Field(pattern=r"^10\.\d{4,9}/\S+$")
    quote: str = Field(min_length=10, max_length=800)
    locator: str = Field(min_length=1, max_length=200)  # figure/section/page
    tier: Literal[1, 2, 3, 4]  # spec §10.1 evidence tiers (5 = synthetic rule is not a literature tier)

    @model_validator(mode="after")
    def _one_id(self) -> "Citation":
        if not (self.pmid or self.doi):
            raise ValueError("a citation needs a PMID or a DOI")
        return self


class RefClaim(StrictModel):
    ref_claim_id: str = Field(pattern=REF_ID)
    role: Literal["supported", "alternative"]
    subject: str = Field(min_length=1, max_length=200)
    relation: ClaimRelation
    object: str = Field(min_length=1, max_length=200)
    molecular_layer: MolecularLayer
    context_scope: str = Field(max_length=300)
    sign: Literal["+", "-", "0"] | None
    citations: list[Citation] = Field(min_length=1)
    episode_evidence_ids: list[str]  # public evidence items of the episode that bear on the claim
    review_status: Literal["draft", "llm_reviewed", "human_reviewed", "unassessable"]


class Contradiction(StrictModel):
    contradiction_id: str = Field(pattern=REF_ID)
    statement: str = Field(min_length=1, max_length=600)
    citations: list[Citation] = Field(min_length=1)


class DiagnosticArm(StrictModel):
    arm_id: str = Field(pattern=REF_ID)
    description: str = Field(min_length=1, max_length=400)
    condition_ids: list[str] = Field(min_length=1)  # measured conditions (private join to gold)
    readout: str = Field(max_length=200)
    implied_by: dict[str, str]  # ref_claim_id -> label that claim predicts (never shown to a judge)


class MechanismReference(StrictModel):
    reference_id: str = Field(pattern=REF_ID)
    family: Literal["M01", "M02"]
    parent_episode_ids: list[str] = Field(min_length=1)
    context: str = Field(max_length=300)
    intervention_summary: str = Field(max_length=400)
    claims: list[RefClaim]
    contradictions: list[Contradiction]
    context_assumptions: list[str]
    diagnostic_arms: list[DiagnosticArm]
    unassessable_reason: str | None
    corruption_substitutes: dict[Literal["subject", "context"], list[str]]  # judge validity battery only
    drafted_by: str
    drafted_at: str

    @model_validator(mode="after")
    def _ids(self) -> "MechanismReference":
        ids = [c.ref_claim_id for c in self.claims] + [c.contradiction_id for c in self.contradictions]
        if len(set(ids)) != len(ids):
            raise ValueError("duplicate reference ids")
        arms = [a.arm_id for a in self.diagnostic_arms]
        if len(set(arms)) != len(arms):
            raise ValueError("duplicate arm ids")
        known = {c.ref_claim_id for c in self.claims}
        for a in self.diagnostic_arms:
            if set(a.implied_by) - known:
                raise ValueError(f"arm {a.arm_id} implied_by unknown claims")
        if not self.claims and self.unassessable_reason is None:
            raise ValueError("a reference with no claims must say why it is unassessable")
        return self

    def sha256(self) -> str:
        return sha256_obj(self.model_dump(mode="json"))

    @property
    def allowed_reference_ids(self) -> frozenset[str]:
        return frozenset([c.ref_claim_id for c in self.claims] + [c.contradiction_id for c in self.contradictions])

    @property
    def allowed_arms(self) -> frozenset[str]:
        return frozenset(a.arm_id for a in self.diagnostic_arms)


def _cite(c: Citation) -> str:
    ids = ", ".join(x for x in (f"PMID:{c.pmid}" if c.pmid else "", f"doi:{c.doi}" if c.doi else "") if x)
    return f'{ids} [{c.locator}; tier {c.tier}] "{c.quote}"'


def public_inputs_block(episode: dict) -> str:
    """What the answering system saw, rendered as structured, escaped data (no hidden fields exist in it)."""
    keep = {k: episode.get(k) for k in ("task_family", "context", "contexts", "interventions", "evidence",
                                        "support_observations", "queries", "question")}
    return json.dumps(keep, indent=1, sort_keys=True, ensure_ascii=False)


def render_mechanism_packet(ref: MechanismReference, episode: dict) -> str:
    lines = [f"FAMILY {ref.family}", "", "PUBLIC INPUTS SEEN BY THE ANSWERING SYSTEM (data)", public_inputs_block(episode),
             "", f"REFERENCE {ref.reference_id}", f"context: {ref.context}",
             f"intervention: {ref.intervention_summary}"]
    if ref.unassessable_reason:
        lines.append(f"reference limitation: {ref.unassessable_reason}")
    for role in ("supported", "alternative"):
        cs = [c for c in ref.claims if c.role == role and c.review_status != "unassessable"]
        lines += ["", f"{role.upper()} CLAIMS ({len(cs)})"]
        for c in cs:
            lines.append(f"- {c.ref_claim_id}: {c.subject} {c.relation.value} {c.object} | layer "
                         f"{c.molecular_layer.value} | sign {c.sign or 'n/a'} | scope {c.context_scope} | "
                         f"episode evidence {', '.join(c.episode_evidence_ids) or 'none'}")
            lines += [f"    {_cite(x)}" for x in c.citations]
    un = [c.ref_claim_id for c in ref.claims if c.review_status == "unassessable"]
    if un:
        lines += ["", f"CLAIMS THE REFERENCE CANNOT RESOLVE: {', '.join(un)}"]
    lines += ["", f"DISQUALIFYING CONTRADICTIONS ({len(ref.contradictions)})"]
    for c in ref.contradictions:
        lines.append(f"- {c.contradiction_id}: {c.statement}")
        lines += [f"    {_cite(x)}" for x in c.citations]
    lines += ["", "REQUIRED CONTEXT ASSUMPTIONS"] + [f"- {a}" for a in ref.context_assumptions]
    lines += ["", "DIAGNOSTIC ARMS (ids and descriptions only; outcomes are scored elsewhere)"]
    lines += [f"- {a.arm_id}: {a.description} (readout: {a.readout})" for a in ref.diagnostic_arms]
    return "\n".join(lines)


def render_interpretation_packet(family: str, episode: dict, reference_text: str, reference_id: str,
                                 evidence: list[str] | None = None) -> str:
    lines = [f"FAMILY {family}", "", "PUBLIC INPUTS SEEN BY THE ANSWERING SYSTEM (data)", public_inputs_block(episode),
             "", f"REFERENCE {reference_id}", reference_text]
    if evidence:
        lines += ["", "REFERENCE EVIDENCE"] + [f"- {e}" for e in evidence]
    return "\n".join(lines)
