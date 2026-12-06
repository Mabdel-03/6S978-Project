"""G0 gate tests: schemas reject unknown/missing scientific metadata; S01 oracle = analytic answer;
scorer handles oracle / malformed / abstention / contradictory / duplicate fixtures; light import."""

from __future__ import annotations

import json
import random
import subprocess
import sys
from fractions import Fraction

import pytest
from pydantic import ValidationError

from perturb_eval.hashing import sha256_obj
from perturb_eval.schemas.enums import Status
from perturb_eval.schemas.episode import Episode, Intervention, Query
from perturb_eval.schemas.execution import ExecutionEnvelope, Usage
from perturb_eval.schemas.submission import Submission
from perturb_eval.scoring.episode_scorer import argmax_label, score_episode
from perturb_eval.scoring.safeio import UnsafeArtifact, loads_strict
from perturb_eval.synthetic.scm import effect_symbolic, random_linear_scm, solve_numeric
from perturb_eval.tasks import smoke


# ---------------------------------------------------------------- schema strictness
def test_episode_rejects_unknown_field():
    obj = smoke.smoke_episode().model_dump(mode="json")
    obj["gold_label"] = "down"
    with pytest.raises(ValidationError):
        Episode.model_validate(obj)


def test_nested_unknown_field_rejected():
    obj = smoke.smoke_episode().model_dump(mode="json")
    obj["queries"][0]["answer"] = "down"
    with pytest.raises(ValidationError):
        Episode.model_validate(obj)


def test_track_family_consistency():
    obj = smoke.smoke_episode().model_dump(mode="json")
    obj["track"] = "prediction"
    with pytest.raises(ValidationError):
        Episode.model_validate(obj)


def test_chemical_requires_explicit_dose_and_compound():
    with pytest.raises(ValidationError):
        Intervention.model_validate({"intervention_id": "x", "kind": "chemical", "targets": ["HDAC1"],
                                     "compound": {"name": "vorinostat", "smiles": None, "pubchem_cid": None}})
    ok = Intervention.model_validate({"intervention_id": "x", "kind": "chemical", "targets": ["HDAC1"],
                                      "dose": {"value": 100, "unit": "nM"},
                                      "compound": {"name": "vorinostat", "smiles": None, "pubchem_cid": None}})
    assert ok.dose.unit == "nM"
    with pytest.raises(ValidationError):  # string-only concentration
        Intervention.model_validate({"intervention_id": "x", "kind": "chemical", "targets": ["HDAC1"],
                                     "dose": "100nM", "compound": {"name": "v", "smiles": None, "pubchem_cid": None}})


def test_crispr_modalities_distinct_and_titration_scoped():
    a = Intervention.model_validate({"intervention_id": "a", "kind": "crispra", "targets": ["CEBPA"]})
    i = Intervention.model_validate({"intervention_id": "i", "kind": "crispri", "targets": ["CEBPA"],
                                     "titration": {"guide_variant": "mm3", "design_class": None}})
    assert a.kind != i.kind
    with pytest.raises(ValidationError):
        Intervention.model_validate({"intervention_id": "a", "kind": "crispra", "targets": ["CEBPA"],
                                     "titration": {"guide_variant": "mm3", "design_class": None}})


def test_direction3_requires_margin_and_classes():
    base = {"query_id": "q", "condition_id": "c", "readout": {"kind": "gene", "id": "G"},
            "prediction_kind": "direction3", "effect_scale": "mean_log1p_tp10k_delta"}
    with pytest.raises(ValidationError):
        Query.model_validate({**base, "classes": ["up", "down", "equivalent_mean"]})
    with pytest.raises(ValidationError):
        Query.model_validate({**base, "classes": ["up", "down"], "equivalence_margin": 0.1})
    Query.model_validate({**base, "classes": ["down", "up", "equivalent_mean"], "equivalence_margin": 0.1})


def test_usage_missing_is_not_zero():
    with pytest.raises(ValidationError):
        Usage.model_validate({"prompt_tokens": 3})
    u = Usage.unmeasured()
    assert u.generated_tokens is None


def test_nan_rejected_in_records():
    obj = smoke.oracle_submission_obj()
    obj["answers"][0]["predicted_effect"] = float("nan")
    with pytest.raises(ValidationError):
        Submission.model_validate(obj)


def test_envelope_rules():
    sub = smoke.submission_bytes(smoke.oracle_submission_obj())
    env = smoke.oracle_execution_obj(sub)
    ExecutionEnvelope.model_validate(env)
    bad = dict(env, status="invalid_output")
    with pytest.raises(ValidationError):  # failure envelope must not carry a submission
        ExecutionEnvelope.model_validate(bad)
    bad2 = dict(env, status="infrastructure_error", submission=None)
    with pytest.raises(ValidationError):  # infra errors never become trial envelopes
        ExecutionEnvelope.model_validate(bad2)


# ---------------------------------------------------------------- S01 oracles
def test_smoke_oracle_is_analytic():
    g = smoke.smoke_gold()
    assert g.queries[0].label_state.value == "down"
    assert g.queries[0].point_estimate == -2.0


@pytest.mark.parametrize("seed", range(40))
def test_s01_two_oracles_agree(seed):
    rng = random.Random(seed)
    names = [f"N{i}" for i in range(8)]
    scm = random_linear_scm(rng, rng.randint(3, 8), 0.45, names)
    nodes = list(scm.nodes)
    k = rng.randint(1, 2)
    do = {n: Fraction(rng.choice([-1, 0, 2, 5])) for n in rng.sample(nodes, k)}
    for readout in nodes:
        sym = effect_symbolic(scm, do, readout)
        num = solve_numeric(scm, do)[readout] - solve_numeric(scm)[readout]
        assert sym == num


# ---------------------------------------------------------------- scorer fixtures
def _score(sub_obj, status=Status.ok):
    ep, gold = smoke.smoke_episode(), smoke.smoke_gold()
    try:
        sub = Submission.model_validate(sub_obj)
        err = None
    except ValidationError as e:
        sub, err = None, str(e)
    return score_episode(ep, gold, status, sub, err)


def test_oracle_scores_one():
    r = _score(smoke.oracle_submission_obj())
    assert r.reward == 1.0 and r.valid_submission == 1.0 and r.query_coverage == 1.0


def test_nop_zero_coverage():
    r = score_episode(smoke.smoke_episode(), smoke.smoke_gold(), "missing_submission", None)
    assert (r.reward, r.valid_submission, r.query_coverage, r.status) == (0.0, 0.0, 0.0, "missing_submission")


def test_wrong_answer_zero_but_valid():
    r = _score(smoke.variant_submission("wrong"))
    assert r.reward == 0.0 and r.valid_submission == 1.0 and r.query_coverage == 1.0


def test_abstention_counts_against_coverage():
    r = _score(smoke.variant_submission("abstain"), Status.abstained)
    assert r.reward == 0.0 and r.query_coverage == 0.0 and r.queries[0].status == "abstained"


def test_contradictory_is_flagged_not_repaired():
    r = _score(smoke.variant_submission("contradictory"))
    assert r.reward == 0.0 and r.queries[0].status == "internally_inconsistent"


def test_duplicate_query_is_invalid_output():
    r = _score(smoke.variant_submission("duplicate_query"))
    assert r.status == "invalid_output" and r.valid_submission == 0.0


def test_unknown_query_is_invalid_output():
    r = _score(smoke.variant_submission("unknown_query"))
    assert r.status == "invalid_output"


def test_prob_drift_normalized_and_logged():
    r = _score(smoke.variant_submission("prob_drift"))
    assert r.reward == 1.0 and any("normalized" in n for n in r.notes)


def test_tie_rule_is_declared_order():
    assert argmax_label({"up": 0.4, "down": 0.4, "equivalent_mean": 0.2}, ["down", "up", "equivalent_mean"]) == "down"


@pytest.mark.parametrize("name", list(smoke.BAD_SUBMISSIONS))
def test_bad_bytes_rejected(name):
    with pytest.raises(UnsafeArtifact):
        loads_strict(smoke.BAD_SUBMISSIONS[name].encode())


def test_reward_json_finite_scalars_only():
    r = _score(smoke.oracle_submission_obj())
    rj = r.reward_json()
    assert all(isinstance(v, float) for v in rj.values())
    json.dumps(rj, allow_nan=False)


def test_episode_hash_stable():
    assert sha256_obj(smoke.smoke_episode()) == sha256_obj(smoke.smoke_episode())


# ---------------------------------------------------------------- WP0: light import
def test_import_pulls_no_heavy_frameworks():
    code = ("import sys, perturb_eval, perturb_eval.schemas, perturb_eval.scoring.grader, perturb_eval.cli;"
            "bad=[m for m in ('torch','transformers','vllm','tensorflow','jax') if m in sys.modules];"
            "print(bad); sys.exit(1 if bad else 0)")
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert res.returncode == 0, res.stdout + res.stderr
