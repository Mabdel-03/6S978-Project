"""DR-059 section 5: the judged-answer report."""

from __future__ import annotations

import json

import pytest

from perturb_eval.analysis import judge_report as jr
from perturb_eval.review.judge import load_config


def _row(i, status, v=None, system="s", fam="I01", view=None, draw=0, **kw):
    d = {"process_correctness": v, "unsupported_specificity": v, "membership_grounding": v}
    r = {"system": system, "family": fam, "view": view, "draw": draw, "episode_id": f"e{i}", "cluster_id": f"c{i}",
         "parent_episode_id": f"p{i}", "status": status, **kw}
    if status == "judged":
        r["combined"] = {m: {"0": dict(d)} for m in jr.MODES}
    return r


def test_invalid_output_counts_zero_and_unassessable_is_left_out():
    rows = [_row(0, "judged", 2), _row(1, "judged", "unassessable"), _row(2, "invalid_output"), _row(3, "judged", 1)]
    s = jr.dim_summary(rows, "process_correctness", "adjudicated")
    assert s["mean"] == {"value": 1.0, "n": 3, "n_clusters": 3}  # (2 + 0 + 1) / 3; fewer than 10 clusters: no interval
    assert s["mean_judged_only"]["value"] == 1.5
    assert s["unassessable_rate"] == pytest.approx(1 / 3, abs=1e-6)
    assert "ci95" in jr.dim_summary([_row(i, "judged", i % 3) for i in range(12)], "process_correctness",
                                    "adjudicated")["mean"]


def test_direction_check_flips_for_a_knockdown():
    claims = [{"subject": "undisclosed_gene", "relation": "activates", "object": "MT-CO1 expression"},   # down: right
              {"subject": "undisclosed gene", "relation": "negatively_regulates", "object": "MT-CO1"},   # wants up: wrong
              {"subject": "undisclosed_gene", "relation": "inhibits", "object": "RPS6"},                 # up: right
              {"subject": "undisclosed_gene", "relation": "activates", "object": "ribosome biogenesis"},  # not a gene
              {"subject": "MYC", "relation": "activates", "object": "RPS6"}]                             # other subject
    r = _row(0, "judged", 1, fam="I02", view="evidence_only", precheck={"scored_claims": claims})
    out = jr.direction_check([r], {"e0": {"HGNC:1": "down", "HGNC:2": "up"}},
                             {"e0": {"mt co1": "HGNC:1", "rps6": "HGNC:2"}}, {"e0": {"undisclosed gene"}})
    assert (out["n_claims"], out["n_checkable_claims"], out["n_right"]) == (5, 3, 2)
    assert out["n_right_as_effect"] == 1 and out["explicit_knockdown"] == {"n": 0, "n_right": 0}


def test_claims_about_the_knockdown_itself_have_one_reading():
    claims = [{"subject": "Knockdown of the undisclosed gene", "relation": "inhibits", "object": "MT-CO1"},   # down: right
              {"subject": "undisclosed_gene knockdown", "relation": "activates", "object": "MT-CO1"},         # wrong
              {"subject": "knockdown of MYC", "relation": "activates", "object": "RPS6"}]                     # not the target
    r = _row(0, "judged", 1, fam="I02", view="evidence_only", precheck={"scored_claims": claims})
    out = jr.direction_check([r], {"e0": {"HGNC:1": "down", "HGNC:2": "up"}},
                             {"e0": {"mt co1": "HGNC:1", "rps6": "HGNC:2"}}, {"e0": {"undisclosed gene"}})
    assert out["n_checkable_claims"] == 0 and out["explicit_knockdown"] == {"n": 2, "n_right": 1}


def test_feature_directions_do_not_apply_without_a_shown_response():
    assert not jr.applies("feature_direction_grounding", "full", "name_only")
    assert jr.applies("feature_direction_grounding", "full", "evidence_only")
    assert jr.applies("independent_support", "name_only")


def test_paired_difference_uses_the_same_questions_only():
    a = [_row(i, "judged", 2, "a") for i in range(12)]
    b = [_row(i, "judged", 1, "b") for i in range(2, 12)] + [_row(50, "judged", 0, "b")]
    d = jr.paired(a, b, lambda r: r["episode_id"], "process_correctness")
    assert d["difference"] == 1.0 and d["n_pairs"] == 10 and d["ci95"] == [1.0, 1.0]


def test_joint_success_needs_outcome_claim_and_prediction():
    def r(i, st, diag):
        u = {"0": {"support_status": st, **{d: 2 for d in jr.MECH_DIMS}}}
        return {"system": "s", "family": "M01", "draw": 0, "episode_id": f"e{i}", "status": "judged",
                "precheck": {"diagnostic_scores": [diag]}, "combined": {m: u for m in jr.MODES}}

    rows = [r(0, "supported", 2), r(1, "supported", 0), r(2, "supported", None), r(3, "contradicted", 2),
            {"system": "s", "family": "M01", "draw": 0, "episode_id": "e4", "status": "invalid_output"}]
    ok = {("s", 0, f"e{i}"): i != 2 for i in range(4)}
    m = jr.mechanism_cell(rows, ok, "adjudicated")
    assert m["joint_success"] == "1/5" and m["n_claims"] == 4 and m["status_counts"]["supported"] == 3


def test_build_accounts_for_every_answer(tmp_path, monkeypatch):
    items = tmp_path / "items"
    rd = tmp_path / "r"
    (items / "tier1").mkdir(parents=True)
    (items / "tier2").mkdir()
    rd.mkdir()
    meta = [{"item_id": f"i{k}", "system": "s", "family": "I01", "view": None, "draw": 0, "episode_id": f"e{k}",
             "cluster_id": f"c{k}", "parent_episode_id": f"p{k}", "precheck": {"scored_claims": []}} for k in range(3)]
    (items / "tier1" / "items.private.jsonl").write_text("".join(json.dumps(m) + "\n" for m in meta[:2]))
    (items / "tier2" / "items.private.jsonl").write_text(json.dumps(meta[2]) + "\n")
    (items / "closed_without_judge.private.jsonl").write_text(json.dumps(
        {"system": "s", "family": "I01", "view": None, "draw": 0, "episode_id": "e9", "cluster_id": "c9",
         "status": "invalid_output", "parent_episode_id": "p9"}) + "\n")
    v = {"process_correctness": 2, "unsupported_specificity": 1, "membership_grounding": 2,
         "feature_direction_grounding": "not_applicable", "independent_support": "not_applicable"}
    comb = {f"i{k}": {"judges": "both", **{m: v for m in jr.MODES}} for k in range(2)}
    (rd / "combined.json").write_text(json.dumps(comb))
    for role in ("primary", "second"):
        (rd / f"verdicts_{role}_r0.jsonl").write_text("".join(
            json.dumps({"item_id": f"i{k}", "status": "ok", "verdict": v}) + "\n" for k in range(2)))
    monkeypatch.setattr(jr, "gold_context", lambda *a: ({}, {}, {}))
    rep = jr.build(tmp_path, items, {1: rd}, load_config())
    assert rep["status"] == {"invalid_output": 1, "judged": 2, "not_judged": 1}
    assert rep["cells"]["s|I01|-"]["dimensions"]["process_correctness"]["adjudicated"]["mean"]["value"] == 1.333333
    assert jr.markdown(rep) == jr.markdown(json.loads(json.dumps(rep)))
    del comb["i1"]
    (rd / "combined.json").write_text(json.dumps(comb))
    with pytest.raises(ValueError, match="not in the round"):
        jr.build(tmp_path, items, {1: rd}, load_config())
