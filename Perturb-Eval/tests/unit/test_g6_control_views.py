"""G6 control views (DR-021): ineligible-by-design control queries are never scored, but what the model answered
there is parsed with the scorer's own rules and summarised (failures in the denominator), including name- versus
signature-following on conflicting-metadata episodes."""

from __future__ import annotations

from perturb_eval.analysis import aggregate as A

CLASSES = ["Mediator complex", "Nucleoporins", "Exosome complex"]


def _q(qid="q01"):
    return {"query_id": qid, "prediction_kind": "class_choice", "candidates": CLASSES}


def _a(probs=None, label=None, **kw):
    return {"query_id": "q01", "prediction_kind": "class_choice", "effect_scale": "categorical",
            "probabilities": probs, "label": label, **kw}


def test_control_answer_uses_scorer_rules():
    ok = _a({"Mediator complex": 0.2, "Nucleoporins": 0.7, "Exosome complex": 0.1})
    assert A.control_answer(_q(), ok, "ok") == ("answered", "Nucleoporins")
    # frozen tie rule: earliest class in the declared order
    tie = _a({"Mediator complex": 0.4, "Nucleoporins": 0.4, "Exosome complex": 0.2})
    assert A.control_answer(_q(), tie, "ok") == ("answered", "Mediator complex")
    assert A.control_answer(_q(), _a({"Mediator complex": 1.0}), "ok")[0] == "probability_keys_mismatch"
    bad = _a({"Mediator complex": 0.2, "Nucleoporins": 0.7, "Exosome complex": 0.1}, label="Mediator complex")
    assert A.control_answer(_q(), bad, "ok")[0] == "internally_inconsistent"
    assert A.control_answer(_q(), _a({"Mediator complex": 0.9, "Nucleoporins": 0.9, "Exosome complex": 0.1}),
                            "ok")[0] == "invalid_answer"  # sum outside the schema tolerance
    assert A.control_answer(_q(), None, "ok") == ("missing_answer", None)
    assert A.control_answer(_q(), ok, "invalid_output") == ("episode_invalid_output", None)
    assert A.control_answer(_q(), _a(label="Golgi"), "ok")[0] == "label_not_in_classes"


def _gold(eligible, reason=None, strata=None):
    return {"queries": [{"query_id": "q01", "eligible": eligible, "ineligibility_reason": reason,
                         "categorical_label": None if not eligible else "Mediator complex", "cluster_id": "c",
                         "strata": {"view": "conflicting_metadata", **(strata or {})}}],
            "provenance": {"partition": "dev"}}


def test_control_summary_name_vs_signature():
    ep = {"episode_id": "e", "task_family": "I02", "queries": [_q()]}
    st = {"name_class": "Mediator complex", "signature_class": "Nucleoporins"}
    rows = []
    for i, probs in enumerate([{"Mediator complex": 0.8, "Nucleoporins": 0.1, "Exosome complex": 0.1},
                               {"Mediator complex": 0.6, "Nucleoporins": 0.3, "Exosome complex": 0.1},
                               {"Mediator complex": 0.1, "Nucleoporins": 0.8, "Exosome complex": 0.1},
                               {"Mediator complex": 0.1, "Nucleoporins": 0.1, "Exosome complex": 0.8},
                               None]):
        e = {**ep, "episode_id": f"e{i}"}
        g = _gold(False, "conflicting_metadata_control (no guaranteed class; DR-021)", st)
        per = {"q01": {"query_id": "q01", "status": "ineligible", "reason": g["queries"][0]["ineligibility_reason"]}}
        ans = {} if probs is None else {"q01": _a(probs)}
        rows += A.episode_rows("s", 0, e, g, "ok", per, ans)
    c = A.summarize_cell(rows)
    assert c["n_eligible"] == 0 and "mean_correct" not in c  # never scored
    ctl = c["control"]
    assert ctl["n"] == 5 and ctl["status"] == {"answered": 4, "missing_answer": 1}
    cf = ctl["conflict"]
    assert cf["name_class_rate"] == 0.4 and cf["signature_class_rate"] == 0.2
    assert cf["other_class_rate"] == 0.2 and cf["no_valid_answer_rate"] == 0.2
    lo, hi = cf["name_class_ci95"]
    assert 0.0 < lo < 0.4 < hi < 1.0


def test_eligible_rows_carry_no_control_fields():
    ep = {"episode_id": "e", "task_family": "I02", "queries": [_q()]}
    g = _gold(True)
    per = {"q01": {"query_id": "q01", "status": "scored", "correct": 1.0, "label": "Mediator complex"}}
    rows = A.episode_rows("s", 0, ep, g, "ok", per, {"q01": _a({"Mediator complex": 1.0, "Nucleoporins": 0.0,
                                                                "Exosome complex": 0.0})})
    assert "control_status" not in rows[0].detail and "control" not in A.summarize_cell(rows)
    assert A.wilson_ci(0, 0) == [None, None]
