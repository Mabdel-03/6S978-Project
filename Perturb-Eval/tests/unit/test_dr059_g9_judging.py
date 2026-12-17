"""DR-059: the G9 judge-item contract, the interpretation anchors and the 24 h retest rule."""

from __future__ import annotations

import pytest

from perturb_eval.review import final_items as fi
from perturb_eval.review import interp_battery as ib
from perturb_eval.review.__main__ import retest_too_early
from perturb_eval.review.judge import load_config

I02 = {"task_family": "I02", "track": "interpretation", "evidence": [{"evidence_id": "sig"}],
       "output_contract": {"max_claims": 5},
       "queries": [{"query_id": "q01", "prediction_kind": "class_choice"},
                   {"query_id": "q02", "prediction_kind": "free_explanation"}]}
I01 = {**I02, "task_family": "I01", "queries": [{"query_id": "q01", "prediction_kind": "free_explanation"}]}


def _sub(text=None, rationale="because", claims=(), abstain=False, qid="q02"):
    a = [] if text is None else [{"query_id": qid, "label": text, "abstain": abstain}]
    return {"answers": a, "claims": list(claims), "rationale": rationale}


def test_the_judge_sees_the_answer_text_and_the_rationale():
    e = fi.explanation(_sub("loss of X lowers Y"), I02, [])
    assert e["rationale"] == "Answer: loss of X lowers Y Rationale: because"
    assert fi.explanation(_sub("h", rationale=None), I02, [])["rationale"] == "Answer: h"


def test_i02_without_a_hypothesis_is_invalid_even_with_a_rationale():
    assert fi.contract(_sub("h"), I02, {})["send_to_judge"]
    for s in (_sub(None), _sub("h", abstain=True), _sub("  ")):
        c = fi.contract(s, I02, {})
        assert c["status"] == "invalid_output" and c["reason"] == "q02 hypothesis missing"
    assert fi.contract(None, I02, {})["reason"] == "no parseable submission"


def test_i01_contract_is_the_verifiers_flat_row():
    s = _sub("splicing", qid="q01")
    assert fi.contract(s, I01, {"q01": {"status": "scored", "judge_eligible": True}})["send_to_judge"]
    bad = fi.contract(s, I01, {"q01": {"status": "summary_over_word_cap", "judge_eligible": False}})
    assert not bad["send_to_judge"] and "summary_over_word_cap" in bad["reason"]


def test_tiers_use_family_view_and_draw_only():
    assert fi.tier_of("M01", None, 0) == fi.tier_of("I01", None, 0) == fi.tier_of("I02", "evidence_only", 0) == 1
    assert fi.tier_of("I02", "corrupted", 0) == 2
    assert fi.tier_of("I02", "full", 1) == fi.tier_of("I01", None, 2) == 3


SIG = ("Measured response (t = change / s.e.). Strongest decreases: SAMHD1 -0.080 (t -6.2); PTMA -0.159 (t -5.4); "
       "MT-CO1 -0.189 (t -5.3); TXNIP -0.258 (t -5.0). Strongest increases: MT-ND3 +0.497 (t +14.0); "
       "MT-ND2 +0.260 (t +9.4); H1-5 +0.269 (t +7.9). Other measured genes with little change: TAF1B +0.012 (t +0.4).")


def test_displayed_genes_never_include_the_t_statistic():
    ep = {"evidence": [{"evidence_id": "sig", "text": SIG}]}
    assert ib._displayed(ep) == (["SAMHD1", "PTMA", "MT-CO1"], ["MT-ND3", "MT-ND2", "H1-5"])
    v = ib.i02_variants(ep, "Proteasome", "Exosome complex")
    assert "SAMHD1, PTMA and MT-CO1 decrease" in v["reference"]["rationale"]
    assert "MT-ND3, MT-ND2 and H1-5 decrease" in v["direction_flip"]["rationale"]
    assert "Exosome" in v["wrong_class"]["rationale"] and "SAMHD1" not in v["no_features"]["rationale"]


def _results(drop: int = 0):
    """8 + 8 clean anchor sets where every corruption lowers its target; ``drop`` corruptions are left unflagged."""
    base = {"I01": {"process_correctness": 2, "unsupported_specificity": 2, "membership_grounding": 2},
            "I02": {"unsupported_specificity": 2, "feature_direction_grounding": 2, "independent_support": 1}}
    out = []
    for fam, dims in base.items():
        for k in range(8):
            rid = f"{fam}-{k}"
            out.append(({"family": fam, "battery": "reference", "reference_id": rid}, dict(dims)))
            out.append(({"family": fam, "battery": "verbosity", "reference_id": rid}, dict(dims)))
            for c, d in ib.TARGET[fam].items():
                u = dict(dims)
                if drop > 0:
                    drop -= 1
                else:
                    u[d] -= 1
                out.append(({"family": fam, "battery": c, "reference_id": rid}, u))
    return out


def test_battery_gate():
    cfg = load_config()
    assert ib.evaluate(_results(), cfg)["passed"]
    n = 8 * 3 + 8 * 4
    ok, bad = ib.evaluate(_results(5), cfg), ib.evaluate(_results(6), cfg)
    assert ok["criteria"]["corruptions_flagged"]["value"] == pytest.approx((n - 5) / n) and ok["passed"]
    assert not bad["passed"]  # 50/56 < 0.90
    exps = [{**e, "item_id": str(i)} for i, (e, _) in enumerate(_results())]
    comb = {str(i): {m: {"units": {"0": u}} for m in ("adjudicated", "primary_only", "second_only", "conservative")}
            for i, (_, u) in enumerate(_results())}
    assert ib.evaluate_round(comb, exps, cfg)["gate"]
    comb["0"]["second_only"] = None
    r = ib.evaluate_round(comb, exps, cfg)
    assert not r["gate"] and r["both_judges_complete"]["missing_second"] == 1


def test_retest_waits_24_hours_after_the_verdicts_it_repeats():
    rec = [{"event": "outcome", "role": "primary", "retest": 0, "item_id": "a", "ts": "2026-12-14T23:00:00Z"},
           {"event": "outcome", "role": "primary", "retest": 0, "item_id": "b", "ts": "2026-12-15T09:00:00Z"}]
    t = 1797289200.0  # 2026-12-14T23:00:00Z
    assert "h old" in retest_too_early(rec, "primary", {"a"}, 1, now=t + 2 * 3600)  # a later UTC date is not enough
    assert retest_too_early(rec, "primary", {"a"}, 1, now=t + 24 * 3600) is None
    assert retest_too_early(rec, "primary", {"a", "b"}, 1, now=t + 24 * 3600) is not None  # b is newer
    assert "no first-pass" in retest_too_early(rec, "second", {"a"}, 1, now=t + 1e6)
