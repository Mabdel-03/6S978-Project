"""Public episode contract (spec §9.3, §9.4). Contains NO private label fields.

Every nested model forbids extra keys, so a gold/label field cannot ride along in a public packet.
"""

from __future__ import annotations

import re
from typing import Literal

from pydantic import Field, field_validator, model_validator

from .base import SCHEMA_VERSION, StrictModel
from .enums import (
    EffectScale,
    InformationRegime,
    InterventionKind,
    PredictionKind,
    ReferenceFrame,
    Track,
)

FAMILY_RE = re.compile(r"^(P0[1-9]|P1[01]|I0[12]|M0[1-4]|S0[1-3])$")
FAMILY_TRACK = {"P": Track.prediction, "I": Track.interpretation, "M": Track.mechanism, "S": Track.synthetic}
ID_RE = r"^[A-Za-z0-9][A-Za-z0-9_.:\-]{0,127}$"

DOSE_UNITS = ("nM", "ng_per_mL", "U_per_mL", "synthetic_units")

CLASS_SETS: dict[PredictionKind, frozenset[str]] = {
    PredictionKind.binary_de: frozenset({"de", "not_de"}),
    PredictionKind.binary_direction: frozenset({"up", "down"}),
    PredictionKind.direction3: frozenset({"up", "down", "equivalent_mean"}),
    PredictionKind.combination_direction3: frozenset({"up", "down", "equivalent_mean"}),
    PredictionKind.context_change: frozenset({"same_direction", "opposite_direction", "change_in_magnitude_only", "invariant"}),
    PredictionKind.interaction_sign: frozenset({"synergistic", "buffering", "additive"}),
    PredictionKind.dose_shape: frozenset({"monotone_increasing", "monotone_decreasing", "nonmonotone", "flat"}),
}


class Context(StrictModel):
    """Allowed public context. Omitted fields are *not stated* to the model (not 'unknown')."""

    species: str
    cell_line: str | None = None
    cell_type: str | None = None
    state: str | None = None
    donor: str | None = None
    protocol: str | None = None
    time_value: float | None = None
    time_unit: Literal["h", "d", "synthetic_steps"] | None = None

    @model_validator(mode="after")
    def _time_pair(self) -> "Context":
        if (self.time_value is None) != (self.time_unit is None):
            raise ValueError("time_value and time_unit must be given together")
        return self


class Dose(StrictModel):
    value: float = Field(ge=0)
    unit: Literal["nM", "ng_per_mL", "U_per_mL", "synthetic_units"]


class Compound(StrictModel):
    name: str
    smiles: str | None
    pubchem_cid: int | None


class Titration(StrictModel):
    """Guide titration identity (e.g. Jost 2020 mismatched sgRNAs). Measured activity is private."""

    guide_variant: str
    design_class: str | None


class Intervention(StrictModel):
    intervention_id: str = Field(pattern=ID_RE)
    kind: InterventionKind
    targets: list[str] = Field(min_length=1)
    value: float | None = None
    dose: Dose | None = None
    compound: Compound | None = None
    guide_ids: list[str] | None = None
    titration: Titration | None = None
    context_id: str | None = Field(default=None, pattern=ID_RE)  # key into Episode.contexts (P06); None = main context

    @model_validator(mode="after")
    def _kind_rules(self) -> "Intervention":
        k = self.kind
        if k is InterventionKind.synthetic_do:
            self.require_explicit(["value"], "synthetic_do needs its assigned value")
            if self.value is None:
                raise ValueError("synthetic_do value must be numeric")
        elif self.value is not None:
            raise ValueError("`value` is only for synthetic_do")
        if k in (InterventionKind.chemical, InterventionKind.cytokine):
            # dose must be stated (explicit null allowed only when truly unknown); never a string
            self.require_explicit(["dose"], f"{k.value} needs a numeric dose or explicit null")
        elif self.dose is not None:
            raise ValueError(f"dose is not meaningful for {k.value}")
        if k is InterventionKind.chemical and self.compound is None:
            raise ValueError("chemical intervention requires compound identity")
        if self.titration is not None and k is not InterventionKind.crispri:
            raise ValueError("titration applies to crispri guide series only")
        if len(set(self.targets)) != len(self.targets):
            raise ValueError("duplicate targets")
        return self


class Readout(StrictModel):
    kind: Literal["gene", "program", "node", "set", "text"]
    id: str


class Contrast(StrictModel):
    """A requested comparison (P06 context contrast, P08 interaction)."""

    kind: Literal["context_contrast", "interaction", "dose_series", "titration_series"]
    condition_ids: list[str] = Field(min_length=2)


class Query(StrictModel):
    query_id: str = Field(pattern=ID_RE)
    condition_id: str | None = None
    contrast: Contrast | None = None
    readout: Readout
    prediction_kind: PredictionKind
    classes: list[str] | None = None
    candidates: list[str] | None = None
    effect_scale: EffectScale
    reference_frame: ReferenceFrame | None = None
    equivalence_margin: float | None = Field(default=None, gt=0)
    question: str | None = None

    @model_validator(mode="after")
    def _shape(self) -> "Query":
        if (self.condition_id is None) == (self.contrast is None):
            raise ValueError("exactly one of condition_id / contrast must be set")
        if self.classes is not None:
            if len(set(self.classes)) != len(self.classes):
                raise ValueError("duplicate classes")
            want = CLASS_SETS.get(self.prediction_kind)
            if want is not None and set(self.classes) != want:
                raise ValueError(f"classes for {self.prediction_kind.value} must be {sorted(want)}")
        elif self.prediction_kind in CLASS_SETS:
            raise ValueError(f"{self.prediction_kind.value} requires a declared class order")
        if self.prediction_kind in (PredictionKind.direction3, PredictionKind.combination_direction3):
            if self.equivalence_margin is None:
                raise ValueError("direction3 queries must state the equivalence margin")
        if self.prediction_kind in (PredictionKind.class_choice, PredictionKind.synthetic_choice):
            if not self.candidates or len(set(self.candidates)) != len(self.candidates):
                raise ValueError("class_choice requires unique candidates")
        return self


class Evidence(StrictModel):
    evidence_id: str = Field(pattern=ID_RE)
    kind: Literal[
        "stipulated_rule",
        "gene_annotation",
        "pathway_membership",
        "literature_statement",
        "knowledge_graph_edge",
        "measured_support",
        "model_native_input",
    ]
    text: str
    source: str | None = None


class BaselineInput(StrictModel):
    """Immutable handle to an allowed public profile (resolved only via the service allowlist)."""

    handle: str = Field(pattern=ID_RE)
    kind: Literal["profile", "ranked_gene_list", "embedding_source", "program_definition"]
    representation: str
    effect_scale: str
    gene_universe_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    n_cells: int | None
    missingness: str
    context_id: str | None = Field(default=None, pattern=ID_RE)  # key into Episode.contexts (P06); None = main


class SupportObservation(StrictModel):
    observation_id: str = Field(pattern=ID_RE)
    interventions: list[Intervention]
    handle: str = Field(pattern=ID_RE)
    effect_scale: EffectScale
    reference_frame: ReferenceFrame
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    n_cells: int | None


class OutputContract(StrictModel):
    schema_version: str
    max_claims: int = Field(ge=0, le=5)
    max_json_bytes: int = Field(gt=0, le=8 * 1024 * 1024)
    claims_required: bool = False
    rationale_max_words: int | None = None


class Episode(StrictModel):
    schema_version: str
    episode_id: str = Field(pattern=ID_RE)
    parent_episode_id: str = Field(pattern=ID_RE)
    task_family: str
    track: Track
    information_regime: InformationRegime
    context: Context
    contexts: dict[str, Context] = Field(default_factory=dict)  # named contexts for multi-context episodes (P06)
    interventions: list[Intervention]
    baseline_inputs: list[BaselineInput]
    evidence: list[Evidence]
    support_observations: list[SupportObservation]
    queries: list[Query] = Field(min_length=1)
    output_contract: OutputContract
    prompt_version: str
    question: str | None = None

    @field_validator("schema_version")
    @classmethod
    def _ver(cls, v: str) -> str:
        if v != SCHEMA_VERSION:
            raise ValueError(f"unsupported schema_version {v}")
        return v

    @model_validator(mode="after")
    def _consistency(self) -> "Episode":
        if not FAMILY_RE.match(self.task_family):
            raise ValueError(f"unknown task_family {self.task_family}")
        if FAMILY_TRACK[self.task_family[0]] is not self.track:
            raise ValueError(f"track {self.track.value} inconsistent with family {self.task_family}")
        qids = [q.query_id for q in self.queries]
        if len(set(qids)) != len(qids):
            raise ValueError("duplicate query_id")
        iids = [i.intervention_id for i in self.interventions]
        if len(set(iids)) != len(iids):
            raise ValueError("duplicate intervention_id")
        eids = [e.evidence_id for e in self.evidence]
        if len(set(eids)) != len(eids):
            raise ValueError("duplicate evidence_id")
        for i in [*self.interventions, *(x for o in self.support_observations for x in o.interventions)]:
            if i.context_id is not None and i.context_id not in self.contexts:
                raise ValueError(f"intervention {i.intervention_id} references unknown context {i.context_id}")
            if self.contexts and i.context_id is None:
                raise ValueError("multi-context episodes must bind every intervention to a named context")
        for b in self.baseline_inputs:
            if b.context_id is not None and b.context_id not in self.contexts:
                raise ValueError(f"baseline input {b.handle} references unknown context {b.context_id}")
            if self.contexts and b.kind == "profile" and b.context_id is None:
                raise ValueError("multi-context episodes must bind every baseline profile to a named context")
        known = set(iids) | {o.observation_id for o in self.support_observations}
        for q in self.queries:
            refs = [q.condition_id] if q.condition_id else list(q.contrast.condition_ids)  # type: ignore[union-attr]
            for r in refs:
                if r not in known and r != "baseline":
                    raise ValueError(f"query {q.query_id} references unknown condition {r}")
        if len(self.queries) > 64:
            raise ValueError("episode shards hold at most 64 queries (spec default 32 per shard)")
        return self
