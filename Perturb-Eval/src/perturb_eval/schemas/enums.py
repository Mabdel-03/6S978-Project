"""Controlled vocabularies (spec §3, §6, §9.2, §9.6, §9.7, §20.1)."""

from __future__ import annotations

from enum import Enum


class _E(str, Enum):
    def __str__(self) -> str:  # pragma: no cover - cosmetic
        return self.value


class Track(_E):
    prediction = "prediction"
    interpretation = "interpretation"
    mechanism = "mechanism"
    synthetic = "synthetic"


class InformationRegime(_E):
    """Evidence regime visible to the model (spec §3)."""

    closed = "closed"
    knowledge = "knowledge"
    support = "support"
    open_literature = "open_literature"


class ExecutionRegime(_E):
    frozen_native = "frozen_native"
    frozen_calibrated = "frozen_calibrated"
    adapted = "adapted"
    composite_system = "composite_system"


class InterventionKind(_E):
    crispri = "crispri"
    crispra = "crispra"
    knockout = "knockout"
    chemical = "chemical"
    cytokine = "cytokine"
    degradation = "degradation"
    synthetic_do = "synthetic_do"


class EffectScale(_E):
    mean_log1p_tp10k_delta = "mean_log1p_tp10k_delta"
    program_activation = "program_activation"
    interaction_mean_log1p_tp10k = "interaction_mean_log1p_tp10k"
    context_contrast_mean_log1p_tp10k = "context_contrast_mean_log1p_tp10k"
    signed_rank = "signed_rank"
    legacy_perturbqa_de = "legacy_perturbqa_de"
    legacy_perturbqa_direction = "legacy_perturbqa_direction"
    synthetic_linear_delta = "synthetic_linear_delta"
    synthetic_boolean = "synthetic_boolean"
    categorical = "categorical"
    # declared native model scales for P04 delta_profile artifacts (scale-free metrics only; DR-028)
    cellgemma_log1p_delta = "cellgemma_log1p_delta"
    c2s_rank_model_log1p_delta = "c2s_rank_model_log1p_delta"


class ReferenceFrame(_E):
    matched_control = "matched_control"
    other_context = "other_context"
    additive_expectation = "additive_expectation"
    synthetic_baseline = "synthetic_baseline"
    not_applicable = "not_applicable"


class InferenceScope(_E):
    replicate_population = "replicate_population"
    conditional_screen = "conditional_screen"
    synthetic_exact = "synthetic_exact"


class TruthType(_E):
    measured_outcome = "measured_outcome"
    curated_causal_evidence = "curated_causal_evidence"
    knowledge_graph_reference = "knowledge_graph_reference"
    synthetic_exact = "synthetic_exact"
    curated_annotation = "curated_annotation"  # I01: published manual gene-group annotations (not causal truth)


class Status(_E):
    """Execution status (spec §9.7)."""

    ok = "ok"
    abstained = "abstained"
    invalid_output = "invalid_output"
    length_limit = "length_limit"
    context_overflow = "context_overflow"
    unsupported_interface = "unsupported_interface"
    unavailable_data = "unavailable_data"
    infrastructure_error = "infrastructure_error"
    verifier_error = "verifier_error"


TERMINAL_MODEL_STATUSES = frozenset(
    {Status.ok, Status.abstained, Status.invalid_output, Status.length_limit}
)
# Execution envelope may also carry this transient value; the verifier never rewards it.
IN_PROGRESS = "in_progress"


class Purpose(_E):
    """Mandatory data-access purposes (spec §20.1). Missing/unknown fails closed."""

    construct_public = "construct_public"
    fit_train = "fit_train"
    construct_private_gold = "construct_private_gold"
    predict = "predict"
    verify = "verify"
    aggregate = "aggregate"


class PredictionKind(_E):
    binary_de = "binary_de"  # P01 legacy
    binary_direction = "binary_direction"  # P02 legacy (conditional on DE)
    direction3 = "direction3"  # P03 up/down/equivalent_mean
    numeric_delta = "numeric_delta"  # P04 numeric
    signed_rank = "signed_rank"  # P04 rank endpoint
    program_activation = "program_activation"  # P05
    context_change = "context_change"  # P06 change/invariant
    combination_direction3 = "combination_direction3"  # P07
    interaction_sign = "interaction_sign"  # P08
    dose_shape = "dose_shape"  # P09
    class_choice = "class_choice"  # I02 / M02 / M04 closed choice
    free_explanation = "free_explanation"  # I01 / M01 claims-only
    synthetic_value = "synthetic_value"  # S01 numeric exact
    synthetic_choice = "synthetic_choice"  # S02/S03 closed


class LabelState(_E):
    up = "up"
    down = "down"
    equivalent_mean = "equivalent_mean"
    unresolved = "unresolved"
    # legacy binary
    positive = "positive"
    negative = "negative"
    # categorical / other closed labels are carried as strings in Gold.categorical_label


class ExposureStatus(_E):
    exposure_confirmed = "exposure_confirmed"
    exposure_possible = "exposure_possible"
    audited_no_known_overlap = "audited_no_known_overlap"
    prospective_after_freeze = "prospective_after_freeze"
    development_exposed = "development_exposed"


class TaskStatus(_E):
    enabled = "enabled"
    conditional = "conditional"
    blocked_missing_data = "blocked_missing_data"
    blocked_missing_arms = "blocked_missing_arms"
    blocked_license = "blocked_license"
    planned = "planned"


class Capability(_E):
    supported = "supported"
    exploratory = "exploratory"
    evaluated_extension = "evaluated_extension"
    unsupported_interface = "unsupported_interface"


class ServedFrom(_E):
    generated = "generated"
    ledger_replay = "ledger_replay"
    profile_cache = "profile_cache"
    oracle = "oracle"


class ClaimRelation(_E):
    positively_regulates = "positively_regulates"
    negatively_regulates = "negatively_regulates"
    required_for = "required_for"
    activates = "activates"
    inhibits = "inhibits"
    binds = "binds"
    member_of = "member_of"
    upstream_of = "upstream_of"
    downstream_of = "downstream_of"
    no_effect_on = "no_effect_on"
    compensates_for = "compensates_for"
    redundant_with = "redundant_with"


class MolecularLayer(_E):
    transcript = "transcript"
    protein_abundance = "protein_abundance"
    protein_activity = "protein_activity"
    complex = "complex"
    pathway = "pathway"
    cell_state = "cell_state"
    synthetic_variable = "synthetic_variable"


class SupportStatus(_E):
    """Judge/curator status of one claim (spec §14.2)."""

    supported = "supported"
    partly = "partly"
    contradicted = "contradicted"
    unassessable = "unassessable"
