"""T-SCORE-01..07: the stdlib-only regmech_v1 scorer (strict parse, partial validation, per-track rewards, minimal
protocol, claim validators, reward.json contract) + the verifier bundle under `python3 -I -B`."""
import ast
import json
import math
import subprocess
import sys
from pathlib import Path

import pytest

from dnaharness.bm.regmech import scoring as S
from dnaharness.bm.regmech.harbor_export import SCORE_PY

EP = "ep_0123456789abcdef"


def b_missing_gold(**kw):
    g = {"scorer": "regmech_v1", "answer_protocol": S.ANSWER_SCHEMA, "episode_id": EP, "track": "B_missing",
         "targets": [{"target_id": "target_y11", "value": -0.40, "answer_type": "continuous"},
                     {"target_id": "target_epsilon", "value": 0.30, "answer_type": "continuous"}],
         "primary_target_id": "target_y11", "secondary_target_id": "target_epsilon",
         "required_target_ids": ["target_y11"], "bounded_loss_c": 2.0,
         "visible": {"y00": 0.5, "y10": 0.2, "y01": -0.4}, "epsilon_measured_displayed_singles": 0.30,
         "evidence": {"visible_evidence": {"e1": 0.5, "e2": 0.2, "e3": -0.4},
                      "hidden_ids": ["target_y11", "target_epsilon"],
                      "sequences": {"c1": "ACGTACGTAC" * 16, "c2": "ACGTACGTAA" * 16},
                      "relevant_regions": {"c1": [[20, 40]], "c2": [[20, 40]]},
                      "contexts": {"ctx_d3": {"differentiation_day": 3}}, "context_evidence_ids": ["x_d3"],
                      "motif_hits": [{"construct_id": "c1", "pwm_id": "MA0001.1", "start": 22, "strand": "+",
                                      "score": 9.123, "length": 8}],
                      "node_values": {}, "edits": {"c1|c2": [9 + 10 * i for i in range(16)]}},
         "evidence_policy": {"request_sequence_claim": True, "request_computation_claim": True}}
    g.update(kw)
    return g


def ans(preds, **extra):
    d = {"schema_version": S.ANSWER_SCHEMA, "episode_id": EP, "predictions": preds}
    d.update(extra)
    return json.dumps(d).encode()


# ------------------------------------------------------------------ T-SCORE-01 strict parse

@pytest.mark.parametrize("text,status,code", [
    (None, "absent", "no_answer_file"),
    (b"", "absent", "empty_answer"),
    (b"   \n", "absent", "empty_answer"),
    (b"The answer is 0.3", "invalid", "not_a_single_json_object"),
    (b'Sure! {"schema_version": "regmech.answer.v1"}', "invalid", "not_a_single_json_object"),
    (b'{"a": 1, "a": 2}', "invalid", "duplicate_key"),
    (b'{"a": NaN}', "invalid", "nonfinite_number"),
    (b'{"a": Infinity}', "invalid", "nonfinite_number"),
    (b'{"a": 1' + b"0" * 70 + b"}", "invalid", "number_too_long"),
    (b'{"a": ' + b"[" * 9 + b"1" + b"]" * 9 + b"}", "invalid", "too_deep"),
    (b"\xff\xfe{}", "invalid", "not_utf8"),
    (b"{" + b" " * (33 * 1024) + b"}", "invalid", "too_large"),
    (b'```json\n{"x": 1}\n```\n```json\n{"x": 2}\n```', "invalid", "invalid_json"),
])
def test_strict_parse_failures(text, status, code):
    rec = S.score_record(text, b_missing_gold())
    assert rec["parse_status"] == status and rec["parse_error"] == code
    assert rec["reward"] == 0.0 and rec["loss"] == 1.0 and rec["prediction_status"] == "missing"


def test_fenced_and_bare_equivalent():
    body = ans([{"target_id": "target_y11", "point": -0.40}]).decode()
    a = S.score_record(body.encode(), b_missing_gold())
    b = S.score_record(("```json\n" + body + "\n```").encode(), b_missing_gold())
    c = S.score_record(("```\n" + body + "\n```\n").encode(), b_missing_gold())
    assert a["reward"] == b["reward"] == c["reward"] == 1.0
    assert a["parse_status"] == b["parse_status"] == "valid"


# ------------------------------------------------------------------ T-SCORE-02 envelope

def test_envelope_rules():
    g = b_missing_gold()
    ok = [{"target_id": "target_y11", "point": -0.4}]
    assert S.score_record(ans(ok, extra_key=1), g)["parse_error"] == "bad_envelope_keys"
    bad = json.loads(ans(ok))
    bad["schema_version"] = "regmech.answer.v0"
    assert S.score_record(json.dumps(bad).encode(), g)["parse_error"] == "bad_schema_version"
    bad = json.loads(ans(ok))
    bad["episode_id"] = "ep_ffffffffffffffff"
    assert S.score_record(json.dumps(bad).encode(), g)["parse_error"] == "episode_id_mismatch"
    assert S.score_record(b'{"schema_version": "regmech.answer.v1", "episode_id": "%s", "predictions": {}}'
                          % EP.encode(), g)["parse_error"] == "predictions_not_list"


# ------------------------------------------------------------------ T-SCORE-03 partial validation

def test_invalid_claim_keeps_valid_forecast():
    g = b_missing_gold()
    rec = S.score_record(ans([{"target_id": "target_y11", "point": -0.4}],
                             claims=[{"kind": "telepathy"}, {"kind": "hypothesis", "text": "x",
                                                            "epistemic_status": "hypothesis"}]), g)
    assert rec["parse_status"] == "partial_components" and rec["reward"] == 1.0
    assert rec["evidence_schema_valid"] is False and rec["prediction_schema_valid"] is True
    assert rec["complete_output_schema_valid"] is False


def test_bad_prediction_dropped_but_others_scored():
    g = b_missing_gold()
    rec = S.score_record(ans([{"target_id": "target_y11", "point": -0.4},
                              {"target_id": "target_epsilon", "point": "0.3"},
                              {"target_id": "nope", "point": 1}]), g)
    assert rec["parse_status"] == "partial_components"
    assert rec["prediction_errors"] == {"target_epsilon": "point_not_finite_number", "nope": "unknown_target_id"}
    assert rec["reward"] == 1.0


def test_duplicate_prediction_removed():
    rec = S.score_record(ans([{"target_id": "target_y11", "point": -0.4}, {"target_id": "target_y11", "point": 0}]),
                         b_missing_gold())
    assert rec["prediction_errors"]["target_y11"] == "duplicate_prediction"
    assert rec["reward"] == 0.0 and rec["primary_submitted"] is False


# ------------------------------------------------------------------ T-SCORE-04 B_missing / B_transport

@pytest.mark.parametrize("y11,reward", [(-0.4, 1.0), (0.6, 0.5), (-1.4, 0.5), (5.0, 0.0), (-9.0, 0.0)])
def test_b_missing_bounded_loss(y11, reward):
    rec = S.score_record(ans([{"target_id": "target_y11", "point": y11}]), b_missing_gold())
    assert rec["reward"] == pytest.approx(reward)
    assert rec["loss"] == pytest.approx(1 - reward)


def test_b_missing_details_and_consistency():
    g = b_missing_gold()
    rec = S.score_record(ans([{"target_id": "target_y11", "point": -0.2},
                              {"target_id": "target_epsilon", "point": 0.5}]), g)
    d = rec["details"]
    # implied = -0.2 - 0.2 - (-0.4) + 0.5 = 0.5
    assert d["implied_epsilon"] == pytest.approx(0.5) and d["contrast_consistent"] is True
    assert d["abs_error_epsilon_implied"] == pytest.approx(0.2)
    add = S.score_record(ans([{"target_id": "target_y11", "point": -0.7}]), g)["details"]
    assert add["additive_copy"] is True                      # y10 + y01 - y00 = -0.7


def test_b_missing_only_y11_scored():
    g = b_missing_gold()
    rec = S.score_record(ans([{"target_id": "target_epsilon", "point": 0.3}]), g)
    assert rec["reward"] == 0.0 and rec["prediction_status"] == "missing"


def test_abstain_and_interval():
    g = b_missing_gold()
    rec = S.score_record(ans([{"target_id": "target_y11", "point": None, "abstain": True}]), g)
    assert rec["prediction_status"] == "abstained" and rec["reward"] == 0.0
    rec = S.score_record(ans([{"target_id": "target_y11", "point": None}]), g)
    assert rec["prediction_errors"]["target_y11"] == "null_point_without_abstain"
    rec = S.score_record(ans([{"target_id": "target_y11", "point": -0.4,
                               "interval": {"level": 0.9, "lower": -1.0, "upper": 0.0}}]), g)
    assert rec["details"]["interval_covers"] is True
    assert rec["details"]["interval_score"] == pytest.approx(1.0)
    rec = S.score_record(ans([{"target_id": "target_y11", "point": -0.4,
                               "interval": {"level": 0.9, "lower": 1.0, "upper": 0.0}}]), g)
    assert rec["prediction_errors"]["target_y11"] == "bad_interval"


def test_b_transport_delta():
    g = b_missing_gold(track="B_transport", source_epsilon_displayed=0.1, secondary_target_id="target_delta_epsilon",
                       targets=[{"target_id": "target_y11", "value": -0.4, "answer_type": "continuous"},
                                {"target_id": "target_delta_epsilon", "value": 0.2, "answer_type": "continuous"}])
    rec = S.score_record(ans([{"target_id": "target_y11", "point": -0.4},
                              {"target_id": "target_delta_epsilon", "point": 0.2}]), g)
    assert rec["reward"] == 1.0 and rec["details"]["contrast_consistent"] is True
    assert rec["details"]["implied_delta_epsilon"] == pytest.approx(0.2)


# ------------------------------------------------------------------ T-SCORE-05 B_panel

def panel_gold():
    return {"scorer": "regmech_v1", "episode_id": EP, "track": "B_panel", "primary_target_id": "target_epsilon",
            "targets": [{"target_id": f"target_y{s}", "value": v, "answer_type": "continuous"}
                        for s, v in (("00", 1.0), ("10", 0.5), ("01", 0.0), ("11", 0.0))] +
                       [{"target_id": "target_epsilon", "value": 0.5, "answer_type": "continuous"}],
            "panel_targets": {s: f"target_y{s}" for s in ("00", "10", "01", "11")}, "bounded_loss_c": 2.0,
            "epsilon_measured": 0.5}


def test_b_panel_contrast_from_primitives():
    preds = [{"target_id": f"target_y{s}", "point": v} for s, v in (("00", 2.0), ("10", 1.5), ("01", 1.0), ("11", 1.0))]
    rec = S.score_record(ans(preds + [{"target_id": "target_epsilon", "point": 99}]), panel_gold())
    assert rec["reward"] == 1.0                    # shifted panel, same contrast; the submitted epsilon is ignored
    rec = S.score_record(ans(preds[:3]), panel_gold())
    assert rec["reward"] == 0.0 and rec["details"]["failure"] == "missing_primitive_11"


# ------------------------------------------------------------------ T-SCORE-06 exact tracks

def exact_gold(**kw):
    g = {"scorer": "regmech_v1", "episode_id": EP, "track": "A_observed", "primary_target_id": "target_epsilon",
         "required_target_ids": ["target_contrast_10_vs_00", "target_epsilon"],
         "targets": [{"target_id": "target_contrast_10_vs_00", "value": -0.3, "tolerance": 0.005},
                     {"target_id": "target_epsilon", "value": 0.12, "tolerance": 0.005}]}
    g.update(kw)
    return g


def test_exact_tolerance_and_fraction():
    g = exact_gold()
    assert S.score_record(ans([{"target_id": "target_contrast_10_vs_00", "point": -0.3},
                               {"target_id": "target_epsilon", "point": 0.124}]), g)["reward"] == 1.0
    rec = S.score_record(ans([{"target_id": "target_contrast_10_vs_00", "point": -0.31},
                              {"target_id": "target_epsilon", "point": 0.12}]), g)
    assert rec["reward"] == 0.5 and rec["details"]["joint_correct"] is False


def test_binary_points():
    g = {"scorer": "regmech_v1", "episode_id": EP, "track": "C_grounded", "primary_target_id": "target_output",
         "targets": [{"target_id": "target_output", "value": 1, "answer_type": "binary", "tolerance": 0.0}]}
    assert S.score_record(ans([{"target_id": "target_output", "point": 1}]), g)["reward"] == 1.0
    rec = S.score_record(ans([{"target_id": "target_output", "point": 0.7}]), g)
    assert rec["prediction_errors"]["target_output"] == "binary_point_not_0_or_1" and rec["reward"] == 0.0


# ------------------------------------------------------------------ T-SCORE-07 minimal protocol

@pytest.mark.parametrize("text,ok,val", [
    ("I think it is low.\nAnswer: -0.25", True, -0.25),
    ("Answer: 3", True, 3.0),
    ("Answer: 1.5e-1\n\n", True, 0.15),
    ("Answer: -0.25\nThanks!", False, None),
    ("answer: -0.25", False, None),
    ("Answer: +0.25", False, None),
    ("Answer: .25", False, None),
    ("Answer: 0.25 log2", False, None),
    ("Answer: NaN", False, None),
    ("Answer: 01", False, None),
])
def test_min_protocol(text, ok, val):
    g = b_missing_gold(answer_protocol=S.MIN_SCHEMA, targets=[{"target_id": "target_y11", "value": -0.25}])
    rec = S.score_record(text.encode(), g)
    assert (rec["parse_status"] == "valid") is ok
    if ok:
        assert rec["predictions"]["target_y11"]["point"] == pytest.approx(val)
    else:
        assert rec["reward"] == 0.0 and rec["parse_error"] == "min_protocol_last_line"


def test_min_protocol_never_reads_json():
    g = b_missing_gold(answer_protocol=S.MIN_SCHEMA)
    rec = S.score_record(ans([{"target_id": "target_y11", "point": -0.4}]), g)
    assert rec["parse_status"] == "invalid"


# ------------------------------------------------------------------ claims

def test_claim_validators():
    g = b_missing_gold()
    claims = [
        {"kind": "substring", "construct_id": "c1", "start": 20, "end": 24, "bases": "ACGT", "epistemic_status": "observed"},
        {"kind": "substring", "construct_id": "c1", "start": 0, "end": 4, "bases": "TTTT", "epistemic_status": "observed"},
        {"kind": "motif_score", "construct_id": "c1", "pwm_id": "MA0001.1", "start": 22, "strand": "+", "score": 9.12,
         "epistemic_status": "observed"},
        {"kind": "measurement_value", "value": 0.2, "evidence_ids": ["e2"], "epistemic_status": "observed"},
        {"kind": "measurement_value", "value": -0.4, "evidence_ids": ["target_y11"], "epistemic_status": "observed"},
        {"kind": "linear_combination", "operands": ["prediction:target_y11", "e2", "e3", "e1"],
         "coefficients": [1, -1, -1, 1], "result": 0.3, "epistemic_status": "computed"},
    ]
    rec = S.score_record(ans([{"target_id": "target_y11", "point": -0.4}], claims=claims), g)
    out = rec["evidence"]["claims"]
    assert out[0]["factual"] and out[0]["relevant"] and out[0]["epistemic_ok"]
    assert out[1]["factual"] is False
    assert out[2]["factual"] and out[2]["epistemic_ok"] is False          # a PWM match is never "observed"
    assert out[3]["factual"] and out[3]["supported"]
    assert out[4]["cites_hidden_target"] and out[4]["factual"] is False and out[4]["supported"] is False
    assert out[5]["factual"] and out[5]["relevant"]
    assert rec["evidence"]["cites_hidden_target"] is True
    assert rec["evidence"]["coverage"] == {"sequence": True, "computation": True}
    assert rec["reward"] == 1.0                                           # claims never change the forecast score


def test_too_many_claims_truncated():
    g = b_missing_gold()
    cl = [{"kind": "hypothesis", "text": str(i), "epistemic_status": "hypothesis"} for i in range(9)]
    rec = S.score_record(ans([{"target_id": "target_y11", "point": -0.4}], claims=cl), g)
    assert "too_many_claims" in rec["claim_errors"] and rec["evidence"]["n_claims"] == S.MAX_CLAIMS


# ------------------------------------------------------------------ reward.json contract

def test_reward_fields_fixed_numeric():
    for text in (None, b"garbage", ans([{"target_id": "target_y11", "point": 0.1}])):
        rf = S.reward_fields(S.score_record(text, b_missing_gold()))
        assert tuple(rf) == S.REWARD_KEYS
        assert all(isinstance(v, float) and math.isfinite(v) for v in rf.values())


def test_score_record_deterministic_bytes():
    g = b_missing_gold()
    a = ans([{"target_id": "target_y11", "point": 0.1}])
    assert S.canonical(S.score_record(a, g)) == S.canonical(S.score_record(a, g))


def test_gold_must_name_scorer():
    with pytest.raises(ValueError):
        S.score_record(b"{}", {"scorer": "other"})


# ------------------------------------------------------------------ stdlib-only (AST) + verifier bundle

STDLIB_OK = {"json", "math", "re"}


def test_scoring_imports_stdlib_only():
    tree = ast.parse(Path(S.__file__).read_text())
    mods = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            mods |= {a.name.split(".")[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom):
            mods.add((node.module or "").split(".")[0])
    assert mods <= STDLIB_OK, mods


def run_verifier(tmp_path, gold, answer):
    tests = tmp_path / "tests"
    tests.mkdir()
    logs = tmp_path / "logs"
    (tests / "score.py").write_text(SCORE_PY.replace("/logs/", str(logs) + "/"))
    (tests / "regmech_scoring.py").write_bytes(Path(S.__file__).read_bytes())
    (tests / "gold.json").write_text(json.dumps(gold))
    if answer is not None:
        (logs / "agent").mkdir(parents=True)
        (logs / "agent" / "answer.txt").write_bytes(answer)
    r = subprocess.run([sys.executable, "-I", "-B", str(tests / "score.py")], capture_output=True, text=True,
                       cwd=tmp_path, timeout=60)
    assert r.returncode == 0, r.stderr
    return (json.loads((logs / "verifier" / "reward.json").read_text()),
            (logs / "verifier" / "prediction.json").read_text())


@pytest.mark.parametrize("answer", [None, b"nonsense", b'{"schema_version": "regmech.answer.v1", "episode_id": "%s", '
                                                          b'"predictions": [{"target_id": "target_y11", "point": 0.6}]}'
                                    % EP.encode()])
def test_verifier_matches_host(tmp_path, answer):
    g = b_missing_gold()
    reward, pred = run_verifier(tmp_path, g, answer)
    host = S.score_record(answer, g)
    assert reward == S.reward_fields(host)
    sandbox = json.loads(pred)
    for k in ("answer_sha256", "gold_sha256", "scorer_sha256"):
        sandbox.pop(k)
    assert S.canonical(sandbox) == S.canonical(host)
