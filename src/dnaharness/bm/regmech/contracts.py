"""Typed RegMech records and boundary validation (spec 6).

Rules enforced at every trust boundary (spec 6.1):
  * every serialized record carries `schema_version`; unknown fields fail;
  * all numbers are finite (NaN / +-inf are rejected anywhere in a record, recursively);
  * missing values are None with an explicit reason, never silent zeros;
  * canonical JSON (sorted keys, compact, UTF-8, allow_nan=False) for every hash.

Private curation records, public episode/answer records and run records are separate types: a single
giant dictionary reused across boundaries is prohibited. The public answer contract is validated by the
stdlib-only scorer (scoring.py); the public episode allowlist lives here (validate_public_input).
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import re
from dataclasses import dataclass, field
from typing import Any, ClassVar, Dict, Iterable, List, Mapping, Optional, Tuple

DNA_RE = re.compile(r"^[ACGT]+$")
HANDLE_RE = re.compile(r"<DNA:[0-9a-f]{16}>")
STATES: Tuple[str, ...] = ("00", "10", "01", "11")


class ContractError(ValueError):
    """A record violates its typed contract at a trust boundary."""


# ----------------------------------------------------------------------------------------- canonical JSON

def canonical_json(obj: Any) -> str:
    """Sorted keys, compact separators, UTF-8 text, NaN/inf forbidden."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def sha256_json(obj: Any) -> str:
    return hashlib.sha256(canonical_json(obj).encode("utf-8")).hexdigest()


def sha256_text(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def seq_sha(seq: str) -> str:
    """Sequence identity used by handles.json / sequences.jsonl / the Evo2 cache (same as adapters.common)."""
    return hashlib.sha256(seq.encode()).hexdigest()


def check_finite(obj: Any, where: str = "$") -> None:
    """Raise ContractError on any non-finite float anywhere in a nested structure."""
    if isinstance(obj, bool) or obj is None or isinstance(obj, (str, int)):
        return
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise ContractError(f"non-finite number at {where}")
        return
    if isinstance(obj, Mapping):
        for k, v in obj.items():
            if not isinstance(k, str):
                raise ContractError(f"non-string key {k!r} at {where}")
            check_finite(v, f"{where}.{k}")
        return
    if isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            check_finite(v, f"{where}[{i}]")
        return
    # numpy scalars etc.: convert through float when possible
    try:
        f = float(obj)
    except Exception as e:  # pragma: no cover - defensive
        raise ContractError(f"unsupported value type {type(obj).__name__} at {where}") from e
    if not math.isfinite(f):
        raise ContractError(f"non-finite number at {where}")


def normalize_dna(s: str) -> str:
    u = s.strip().upper()
    if not DNA_RE.match(u):
        raise ContractError("DNA must be non-empty A/C/G/T only")
    return u


# ----------------------------------------------------------------------------------------- record base

@dataclass(frozen=True)
class Record:
    """Strict, finite, versioned record. Subclasses set SCHEMA and declare fields."""

    SCHEMA: ClassVar[str] = ""

    def to_dict(self) -> Dict[str, Any]:
        d = {"schema_version": self.SCHEMA}
        for f in dataclasses.fields(self):
            d[f.name] = _plain(getattr(self, f.name))
        check_finite(d, self.SCHEMA)
        return d

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]):
        if not isinstance(d, Mapping):
            raise ContractError(f"{cls.__name__}: expected an object")
        if d.get("schema_version") != cls.SCHEMA:
            raise ContractError(f"{cls.__name__}: schema_version {d.get('schema_version')!r} != {cls.SCHEMA!r}")
        names = {f.name for f in dataclasses.fields(cls)}
        unknown = set(d) - names - {"schema_version"}
        if unknown:
            raise ContractError(f"{cls.__name__}: unknown fields {sorted(unknown)}")
        missing = [f.name for f in dataclasses.fields(cls)
                   if f.name not in d and f.default is dataclasses.MISSING and f.default_factory is dataclasses.MISSING]
        if missing:
            raise ContractError(f"{cls.__name__}: missing fields {missing}")
        check_finite(dict(d), cls.SCHEMA)
        obj = cls(**{k: v for k, v in d.items() if k != "schema_version"})
        obj.validate()
        return obj

    def validate(self) -> None:  # overridden for invariants
        check_finite(self.to_dict(), self.SCHEMA)


def _plain(v: Any) -> Any:
    if dataclasses.is_dataclass(v) and not isinstance(v, type):
        return v.to_dict() if isinstance(v, Record) else dataclasses.asdict(v)
    if isinstance(v, tuple):
        return [_plain(x) for x in v]
    if isinstance(v, list):
        return [_plain(x) for x in v]
    if isinstance(v, dict):
        return {k: _plain(x) for k, x in v.items()}
    return v


# ----------------------------------------------------------------------------------------- private records

@dataclass(frozen=True)
class SourceFile(Record):
    SCHEMA: ClassVar[str] = "regmech.source_file.v1"
    source_id: str
    accession: str
    url: str
    sha256: str
    bytes: int
    retrieved_at_utc: str
    license_status: str
    archive_members: Dict[str, str] = field(default_factory=dict)

    def validate(self) -> None:
        super().validate()
        if not re.fullmatch(r"[0-9a-f]{64}", self.sha256):
            raise ContractError("SourceFile.sha256 must be 64 lowercase hex")
        if self.bytes <= 0:
            raise ContractError("SourceFile.bytes must be positive")


CONSTRUCT_KINDS = ("pair_state", "triple_state", "null_mutant", "control", "other")


@dataclass(frozen=True)
class Construct(Record):
    SCHEMA: ClassVar[str] = "regmech.construct.v1"
    construct_id: str
    family_id: Optional[str]
    construct_kind: str
    source_unique_id: str                 # PRIVATE (contains trajectory/grammar hints)
    source_example_id: str
    source_combo: str
    canonical_state: Optional[str]        # 00/10/01/11 for pair_state, else None
    insert_dna: str
    insert_sha256: str
    length: int
    assay_orientation: str
    barcode_ids: List[str]
    source_row_refs: List[int]
    n_barcodes: int

    def validate(self) -> None:
        super().validate()
        if self.construct_kind not in CONSTRUCT_KINDS:
            raise ContractError(f"bad construct_kind {self.construct_kind!r}")
        if normalize_dna(self.insert_dna) != self.insert_dna:
            raise ContractError("insert_dna must be normalized uppercase ACGT")
        if seq_sha(self.insert_dna) != self.insert_sha256 or len(self.insert_dna) != self.length:
            raise ContractError("insert sha/length mismatch")
        if self.construct_kind == "pair_state" and self.canonical_state not in STATES:
            raise ContractError("pair_state construct needs a canonical state")
        if self.construct_kind != "pair_state" and self.canonical_state is not None:
            raise ContractError("only pair_state constructs carry a canonical pair state")


FACTORIAL_STATUSES = ("strict_nucleotide_factorial", "motif_state_panel_only", "incomplete", "invalid_mapping")


@dataclass(frozen=True)
class Family(Record):
    SCHEMA: ClassVar[str] = "regmech.family.v1"
    family_id: str
    family_kind: str                      # pair | triple
    motif_a: str
    motif_b: str
    pair_key: str                         # canonical (order-free) label key
    construct_ids: Dict[str, str]         # state -> construct_id
    pos_a: int                            # verified motif-site centre (insert coords) of A
    pos_b: int
    region_id: str                        # PRIVATE
    feature_interval: Optional[str]       # PRIVATE, "<build>:<chrom>:<start>-<end>" in source convention
    genome_build: str
    factorial_status: str
    audit_reasons: List[str]
    identity_control: bool
    overlapping_windows: bool
    component_id: Optional[str] = None

    def validate(self) -> None:
        super().validate()
        if self.factorial_status not in FACTORIAL_STATUSES:
            raise ContractError(f"bad factorial_status {self.factorial_status!r}")
        if self.family_kind == "pair" and set(self.construct_ids) != set(STATES):
            raise ContractError("pair family needs exactly the four canonical states")


@dataclass(frozen=True)
class Measurement(Record):
    SCHEMA: ClassVar[str] = "regmech.measurement.v1"
    measurement_id: str
    construct_id: str
    context_id: str                       # day0 | day3 | day6
    scale_id: str                         # log2_rna_plasmid_ratio
    normalization_id: str                 # benchmark_log_ratio_v1
    point: Optional[float]
    replicate_estimates: List[Optional[float]]
    uncertainty_method: str
    se: Optional[float]
    interval: Optional[List[float]]
    qc_flags: List[str]
    dependency_node_ids: List[str]
    missing_reason: Optional[str] = None

    def validate(self) -> None:
        super().validate()
        if self.point is None and not self.missing_reason:
            raise ContractError("a missing measurement needs an explicit missing_reason")
        if self.normalization_id not in NORMALIZATION_IDS:
            raise ContractError(f"unknown normalization_id {self.normalization_id!r}")


@dataclass(frozen=True)
class DerivedTarget(Record):
    SCHEMA: ClassVar[str] = "regmech.derived_target.v1"
    target_id: str
    target_definition_id: str
    primitive_measurement_ids: List[str]
    coefficients: List[float]
    point: Optional[float]
    se: Optional[float]
    interval: Optional[List[float]]
    evidence_class: Optional[str]
    equivalence_margin_version: Optional[str]
    factorial_status: str
    normalization_id: str = "benchmark_log_ratio_v1"

    def validate(self) -> None:
        super().validate()
        if len(self.primitive_measurement_ids) != len(self.coefficients):
            raise ContractError("one coefficient per primitive measurement")
        if self.evidence_class is not None and self.equivalence_margin_version is None:
            raise ContractError("class labels require a versioned equivalence margin (spec 4.4)")


@dataclass(frozen=True)
class SplitAssignment(Record):
    SCHEMA: ClassVar[str] = "regmech.split_assignment.v1"
    family_id: str
    component_id: str
    split: str                            # train | dev | eval | purged
    manifest_id: str                      # region_holdout_v1 | pair_holdout_v1 | ...
    generalization_axis: str
    fold: Optional[int]
    purge_reason: Optional[str]
    grouping_config_hash: str


@dataclass(frozen=True)
class VisibilityRecord(Record):
    SCHEMA: ClassVar[str] = "regmech.visibility.v1"
    episode_id: str
    query_id: str
    track: str
    condition_id: str
    allowed_primitives: List[str]
    hidden_primitives: List[str]
    allowed_constructs: List[str]
    allowed_tools: List[str]
    allowed_handles: List[str]
    provenance_closure: str               # pass | fail | not_applicable
    affine_audit: str                     # reconstructable | non_reconstructable | not_applicable
    field_allowlist_hash: str


@dataclass(frozen=True)
class ExpectedTrial(Record):
    SCHEMA: ClassVar[str] = "regmech.expected_trial.v1"
    run_id: str
    run_fingerprint: str
    task_name: str
    release_id: str
    condition_id: str
    episode_id: str
    query_id: str
    family_id: Optional[str]
    component_id: Optional[str]
    split: str
    track: str
    model_id: str
    adapter_id: str
    execution_mode: str                   # harbor | native_batch
    attempt_index: int
    requested_seed: Optional[int]
    compatibility_status: str             # supported | unsupported
    unsupported_reason: Optional[str]
    budget_tokens: int
    expected_location: Optional[str]
    job_name: Optional[str] = None
    agent_label: Optional[str] = None


TRIAL_EXECUTION = ("completed", "timeout", "server_error", "environment_error", "missing")
TRIAL_PARSE = ("valid", "partial_components", "invalid", "absent")


@dataclass(frozen=True)
class Trial(Record):
    SCHEMA: ClassVar[str] = "regmech.trial.v1"
    run_id: str
    run_fingerprint: str
    task_name: str
    episode_id: str
    query_id: str
    family_id: Optional[str]
    component_id: Optional[str]
    split: str
    track: str
    profile: str
    condition_id: str
    model_id: str
    model_revision: Optional[str]
    adapter_id: str
    adapter_revision: Optional[str]
    prompt_hash: Optional[str]
    attempt_index: int
    requested_seed: Optional[int]
    effective_seed: Optional[int]
    retry_index: int
    compatibility_status: str
    execution_status: str
    parse_status: str
    answer_path: Optional[str]
    answer_sha256: Optional[str]
    raw_response_path: Optional[str]
    prediction_records: List[dict]
    component_scores: Dict[str, Any]
    reward: float
    wall_time_sec: Optional[float]
    input_tokens: Optional[int]
    output_tokens: Optional[int]
    encoder_tokens_or_rows: Optional[int]
    tool_calls: int
    child_calls: int
    gpu_seconds_if_measured: Optional[float]
    exception_category: Optional[str]
    exception_message_redacted: Optional[str]
    source_manifest_hash: Optional[str]
    split_hash: Optional[str]
    target_hash: Optional[str]
    scorer_hash: Optional[str]
    execution_mode: str = "harbor"
    retry_of: Optional[str] = None
    host_sandbox_agree: Optional[bool] = None

    def validate(self) -> None:
        super().validate()
        if self.execution_status not in TRIAL_EXECUTION:
            raise ContractError(f"bad execution_status {self.execution_status!r}")
        if self.parse_status not in TRIAL_PARSE:
            raise ContractError(f"bad parse_status {self.parse_status!r}")
        if not (0.0 <= self.reward <= 1.0):
            raise ContractError("reward must lie in [0,1]")


@dataclass(frozen=True)
class Decision(Record):
    SCHEMA: ClassVar[str] = "regmech.decision.v1"
    decision_id: str
    requirement_id: str
    previous_value: Any
    new_value: Any
    rationale: str
    evidence: str
    touches_labels_or_splits: bool
    requires_new_release: bool
    recorded_at_utc: str
    commit: Optional[str] = None


# ----------------------------------------------------------------------------------------- IDs and scales

NORMALIZATION_IDS = ("benchmark_log_ratio_v1", "author_reproduction")
UNCERTAINTY_METHODS = ("rep_cond_plasmid_moderated_v1", "rep_cond_plasmid_v1", "barcode_joint_boot_v1",
                       "unconditional_withinday_v1", "crossday_unpaired_v1", "cov_propagation_v1")
SCALE_ID = "log2_rna_plasmid_ratio"
DAYS = (0, 3, 6)
TRACKS = ("protocol_sanity", "atomic", "A_observed", "A_premise", "A_predicted", "B_missing", "B_panel",
          "B_transport", "B_pick_single", "C_grounded")
PROFILES = ("evidence_only", "dna_context", "dna_design_context", "dna_features_context", "predicted_facts",
            "oracle_sequence_facts", "oracle_outcomes", "synthetic_rule",
            "design_annotations_only")      # versioned extension (spec 3.3): annotations_only ablation, no DNA


# ----------------------------------------------------------------------------------------- public input

PUBLIC_TOP_KEYS = {
    "schema_version", "task_kind", "episode_id", "track", "input_profile", "target_definition_id",
    "representation", "answer_protocol", "contexts", "constructs", "observations", "targets", "allowed_tools",
    "response_schema", "evidence_policy", "facts", "scale_card", "rule", "atom_definitions", "question",
    "premises", "predictions_supplied", "context_variables", "subtask",
    # C_grounded (controlled.PUBLIC_FIELDS): definitions, conventions, context switches and the rule graph
    "matching_rules", "predicate_definitions", "synthetic_context", "rule_graph",
}
PUBLIC_CONSTRUCT_KEYS = {"construct_id", "design_state", "dna_handle", "dna", "length_bp", "role",
                         "intended_disruption"}
PUBLIC_OBS_KEYS = {"evidence_id", "construct_id", "context_id", "value", "unit", "kind", "status"}
PUBLIC_TARGET_KEYS = {"target_id", "kind", "construct_id", "context_id", "unit", "formula", "classes",
                      "answer_type", "contexts"}
PUBLIC_CONTEXT_KEYS = {"context_id", "evidence_id", "system", "differentiation_day", "evidence_ids",
                       "description"}
# Never allowed anywhere in a public record (spec 9.5): checked as key names and as string content.
FORBIDDEN_KEY_FRAGMENTS = ("logit", "synergy", "traj", "grammar", "unique_id", "example_id", "gold", "region_id",
                           "component", "family_id", "split", "source_", "chrom", "feature_interval", "atac",
                           "h3k27ac", "barcode", "count")
FORBIDDEN_TEXT_RE = re.compile(r"(chr[0-9XYM]+:\d+|TRAJ|grammar|synergy|logits|ggr\.|HG19|hg19)", re.I)


def validate_public_input(d: Mapping[str, Any]) -> None:
    """Allowlist validation of an agent-visible inputs.json (REQ-SEC-001; T-LEAK-04/05).

    Any key outside the allowlist fails, recursively for the structured lists; forbidden key fragments and
    source-identifier text fail anywhere."""
    if d.get("schema_version") != "regmech.input.v1" or d.get("task_kind") != "regmech":
        raise ContractError("public input must be regmech.input.v1 / task_kind regmech")
    unknown = set(d) - PUBLIC_TOP_KEYS
    if unknown:
        raise ContractError(f"public input has non-allowlisted keys {sorted(unknown)}")
    for key, allowed in (("constructs", PUBLIC_CONSTRUCT_KEYS), ("observations", PUBLIC_OBS_KEYS),
                         ("targets", PUBLIC_TARGET_KEYS), ("contexts", PUBLIC_CONTEXT_KEYS)):
        for i, item in enumerate(d.get(key) or []):
            if not isinstance(item, Mapping):
                raise ContractError(f"{key}[{i}] must be an object")
            bad = set(item) - allowed
            if bad:
                raise ContractError(f"{key}[{i}] has non-allowlisted keys {sorted(bad)}")
    check_finite(dict(d), "inputs")
    _scan_forbidden(d, "inputs")


def _scan_forbidden(obj: Any, where: str) -> None:
    if isinstance(obj, Mapping):
        for k, v in obj.items():
            lk = k.lower()
            for frag in FORBIDDEN_KEY_FRAGMENTS:
                if frag in lk and lk not in _KEY_EXCEPTIONS:
                    raise ContractError(f"forbidden key {k!r} at {where}")
            _scan_forbidden(v, f"{where}.{k}")
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            _scan_forbidden(v, f"{where}[{i}]")
    elif isinstance(obj, str):
        if FORBIDDEN_TEXT_RE.search(obj):
            raise ContractError(f"forbidden source-identifier text at {where}")


# key names that contain a forbidden fragment but are legitimate public fields
_KEY_EXCEPTIONS = {"count_ge", "max_count", "min_count", "count_threshold", "n_count", "counts_as"}


def iter_strings(obj: Any) -> Iterable[str]:
    if isinstance(obj, str):
        yield obj
    elif isinstance(obj, Mapping):
        for k, v in obj.items():
            yield k
            yield from iter_strings(v)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            yield from iter_strings(v)


def dna_runs(text: str, min_len: int = 12) -> List[str]:
    """Uppercase ACGT runs of >= min_len (detects a covert sequence channel in evidence-only text)."""
    return re.findall(r"[ACGT]{%d,}" % min_len, text)
