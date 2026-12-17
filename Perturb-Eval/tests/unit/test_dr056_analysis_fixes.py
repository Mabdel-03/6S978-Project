"""DR-056: host-analysis fixes C1-C7 of the 2026-12-09 audit. Expected values are computed by hand (most are the
audit's scripted examples), independently of the code under test."""

from __future__ import annotations

import json

import pytest
from test_g4_p04 import _bundle
from test_g6_aggregate import _w

from perturb_eval.analysis import aggregate as A
from perturb_eval.analysis import dgn_matrix as X
from perturb_eval.analysis import direction_readout as D
from perturb_eval.analysis import primary as P
from perturb_eval.analysis.aggregate import QRow, cells_of, episode_rows, summarize_cell
from perturb_eval.schemas.episode import Episode
from perturb_eval.schemas.gold import Gold
from perturb_eval.scoring.episode_scorer import score_episode

D3 = ["up", "down", "equivalent_mean"]
SHAPE = ["monotone_increasing", "monotone_decreasing", "nonmonotone", "flat"]


def row(i, fam, kind, gold, label, *, classes=D3, correct=None, strata=None, view="baseline_profile", status=None,
        detail=None, probs=None, sources=("D02",), ep=None, cluster=None, **kw):
    ok = label is not None or kind in ("numeric_delta", "signed_rank") and correct is not None
    return QRow(system="s", draw=0, family=fam, view=view, partition="test", episode_id=ep or f"e{i}",
                query_id=f"q{i:02d}", kind=kind, readout=f"g{i}", cluster=cluster or f"c{i}", strata=strata or {},
                eligible=True, qstatus=status or ("scored" if ok else "missing_answer"),
                estatus="ok" if ok else "invalid_output",
                correct=correct if correct is not None else float(label is not None and label == gold), label=label,
                gold=gold, probs=probs, classes=list(classes), detail=detail or {}, sources=sources, **kw)


# ------------------------------------------------------------------------------------------------------ C1 view
def _p03(eid, inputs):
    ep = {"episode_id": eid, "task_family": "P03", "parent_episode_id": f"p-{eid}", "baseline_inputs": inputs,
          "queries": [{"query_id": "q01", "prediction_kind": "direction3", "classes": D3,
                       "readout": {"kind": "gene", "id": "G1"}}]}
    g = {"episode_id": eid, "provenance": {"partition": "dev", "split_profile": "G02", "source_ids": ["D02"]},
         "queries": [{"query_id": "q01", "eligible": True, "cluster_id": "T1", "categorical_label": "up",
                      "experimental_units": ["D02:T1"], "strata": {"profile": "G02"}}]}
    return ep, g


def _receipt(root, rel, eid, ep, g, view, label):
    r = root / "releases" / rel
    _w(r / "public" / "P03" / "episodes.jsonl", json.dumps(ep) + "\n")
    _w(r / "private" / "P03" / "gold.jsonl", json.dumps(g) + "\n")
    if view is not None:
        _w(r / "index" / "P03" / "meta.jsonl", json.dumps({"episode_id": eid, "family": "P03", "view": view}) + "\n")
    sub = root / "harbor" / rel / "s1"
    _w(sub / "subset.json", {"release": rel, "tasks": {"pe-t1": eid}})
    rd = root / "runs" / "r" / "harbor" / "sysA" / rel
    _w(rd / "classification.json", {"pe-t1": {"class": "packaged", "family": "P03", "episode_id": eid}})
    _w(rd / "receipt.json", {"system": "sysA", "draw": 0, "view": "full", "subset": str(sub), "n_trials": 1,
                             "classes": {"packaged": 1}, "passed": True, "complete": True})
    t = rd / "jobs" / "package" / "pe-t1__x"
    _w(t / "result.json", {"task_name": "pe-t1", "config": {"agent": {"name": "pe"}},
                           "verifier_environment_mode": "separate"})
    _w(t / "verifier" / "metrics.json", {"status": "ok"})
    _w(t / "verifier" / "reward.json", {"reward": 1.0})
    _w(t / "verifier" / "per_query.jsonl", json.dumps(
        {"query_id": "q01", "eligible": True, "scored": True, "status": "scored", "label": label, "gold": "up",
         "correct": float(label == "up")}) + "\n")
    _w(t / "artifacts" / "logs" / "artifacts" / "submission.json",
       {"answers": [{"query_id": "q01", "probabilities": {"up": 0.8, "down": 0.1, "equivalent_mean": 0.1}}]})
    return rd


def test_c1_metadata_only_p03_takes_its_view_from_the_release_and_pairs_for_dgn01(tmp_path):
    root = tmp_path / "pe"
    (e1, g1), (e2, g2) = _p03("pe-full", [{"asset": "x"}]), _p03("pe-meta", [])
    rd1 = _receipt(root, "core", "pe-full", e1, g1, "baseline_profile", "up")
    rd2 = _receipt(root, "dgn", "pe-meta", e2, g2, "metadata_only", "down")
    rep = A.aggregate([rd1, rd2], root)
    assert sorted(rep["cells"]) == ["sysA|0|P03|baseline_profile", "sysA|0|P03|metadata_only"]
    cache: dict = {}
    rows = A.rows_from_receipt(rd1, root, cache)[0] + A.rows_from_receipt(rd2, root, cache)[0]
    c = X.system_dgn(rows, 0, 50, 1)["DGN01"]["P03:baseline_profile-metadata_only"]
    assert c["status"] == "estimated" and c["n_pairs"] == 1 and c["unpaired"] == {"only_first": 0, "only_second": 0}


def test_c1_an_unknown_view_is_an_error_not_no_baseline_input(tmp_path):
    root = tmp_path / "pe"
    ep, g = _p03("pe-meta", [])
    rd = _receipt(root, "dgn", "pe-meta", ep, g, None, "down")  # the release index does not say which view it is
    with pytest.raises(ValueError, match="without a view"):
        A.rows_from_receipt(rd, root)
    g["queries"][0]["strata"]["view"] = "baseline_profile"
    with pytest.raises(ValueError, match="release index view"):
        episode_rows("s", 0, ep, g, "ok", {}, {}, "metadata_only")
    # families that legitimately have no baseline input keep their view
    assert A._view({"episode_id": "x", "task_family": "M04", "baseline_inputs": []}, {}) == "no_baseline_input"
    assert A._view({"episode_id": "x", "task_family": "S01"}, {}) == "no_baseline_input"
    bad = [row(1, "P03", "direction3", "up", "up", view="no_baseline_input")]
    with pytest.raises(ValueError, match="DGN01 knows only"):
        X.system_dgn(bad, 0, 10, 1)


def test_c1_release_index_views_of_other_families_are_not_input_views(tmp_path):
    d = tmp_path / "releases" / "r" / "index"
    _w(d / "M04" / "meta.jsonl", json.dumps({"episode_id": "m", "view": "no_path"}) + "\n")
    _w(d / "P03" / "meta.jsonl", json.dumps({"episode_id": "p", "view": "metadata_only"}) + "\n")
    _w(d / "S01" / "meta.jsonl", json.dumps({"episode_id": "s"}) + "\n")
    assert A.release_views(tmp_path, "r") == {"p": "metadata_only"}


PC7 = {"id": "PC7", "claim": "c", "family": "P03", "profile": "G02", "metric": "balanced_accuracy", "system": "s",
       "paired_views": {"full": "baseline_profile", "ablated": "metadata_only"}}
TEST = {"interval": {"B": 50, "seed": 1}}


def test_c1_c2_primary_comparisons_refuse_rows_outside_the_registered_scope():
    full = [row(i, "P03", "direction3", D3[i % 2], "up", pair_key=f"u{i}") for i in range(40)]
    ablated = [row(i, "P03", "direction3", D3[i % 2], "up", pair_key=f"u{i}", view="metadata_only", ep=f"m{i}")
               for i in range(40)]
    ok = P.run_comparison(PC7, full, ablated, TEST)
    assert ok["estimable"] and ok["estimate"] == 0.0 and ok["n_queries"] == 40
    old = [QRow(**{**r.__dict__, "view": "no_baseline_input"}) for r in ablated]  # the C1 symptom
    with pytest.raises(ValueError, match="registered 'metadata_only'"):
        P.run_comparison(PC7, full, old, TEST)
    for s, c, absent in ((full, [], "metadata_only"), ([], ablated, "baseline_profile")):
        with pytest.raises(ValueError, match=f"no rows for the registered view '{absent}'"):
            P.run_comparison(PC7, s, c, TEST)
    assert P.run_comparison(PC7, [], [], TEST)["estimable"] is False  # nothing supported: p = 1, not an error
    pc6 = {"id": "PC6", "claim": "c", "family": "P07", "profile": "G06", "metric": "balanced_accuracy", "system": "s",
           "comparator": "additive", "view": "baseline_profile", "variant": "components_hidden"}
    mixed = [row(i, "P07", "direction3", "up", "up",
                 strata={"variant": "single_support" if i else "components_hidden"}) for i in range(2)]
    with pytest.raises(ValueError, match="variants"):
        P.run_comparison(pc6, mixed, mixed, TEST)


# --------------------------------------------------------------------------------------------------- C2 variants
def test_c2_variants_are_separate_cells_and_keys_round_trip():
    rows = [row(i, "M04", "class_choice", "up", "up" if v == "reference_path_conditioned" else "down",
                classes=["up", "down", "unchanged"], strata={"variant": v}, view="no_baseline_input", ep=f"{v}{i}")
            for v in ("no_path", "reference_path_conditioned") for i in range(3)]
    rows += [row(9, "P03", "direction3", "up", "up")]
    c = cells_of(rows)
    assert list(c) == ["s|0|M04|no_baseline_input|no_path", "s|0|M04|no_baseline_input|reference_path_conditioned",
                       "s|0|P03|baseline_profile"]  # a family without variants keeps its four-part key
    assert c["s|0|M04|no_baseline_input|no_path"]["mean_correct"] == 0.0
    assert c["s|0|M04|no_baseline_input|reference_path_conditioned"]["mean_correct"] == 1.0
    assert A.split_cell_key("s|0|M04|no_baseline_input|no_path") == ("s", "0", "M04", "no_baseline_input", "no_path")
    assert A.split_cell_key("s|0|P03|baseline_profile") == ("s", "0", "P03", "baseline_profile", "")
    with pytest.raises(ValueError):
        A.split_cell_key("s|0|P03")
    md = A.markdown({"cells": c, "receipts": []})
    assert "| no_baseline_input / no_path |" in md and "| P03 | baseline_profile |" in md


def test_c2_matrix_counts_a_family_once_over_its_variants():
    from perturb_eval.analysis.g6_matrix import _measured

    m = _measured({"s|0|P07|baseline_profile|components_hidden": {"n_episodes": 3, "episode_status": {"ok": 3}},
                   "s|0|P07|baseline_profile|single_support": {"n_episodes": 2, "episode_status": {"ok": 2}},
                   "s|0|P03|baseline_profile": {"n_episodes": 4, "episode_status": {"ok": 4}}})
    assert m[("P07", 0)]["n"] == 5 and m[("P07", 0)]["status"]["ok"] == 5 and m[("P03", 0)]["n"] == 4


def test_c2_direction_readout_splits_variants():
    rows = [row(i, "P09", "direction3", ("up", "down")[i % 2], ("up", "down")[i % 2], strata={"variant": v},
                probs={"up": 1.0 - i % 2, "down": float(i % 2), "equivalent_mean": 0.0}, sources=("D09",), ep=f"{v}{i}")
            for v in ("hidden", "dose_support") for i in range(4)]
    sec = D.by_cell(rows, None, None, b=0)
    assert list(sec["cells"]) == ["s|0|P09|baseline_profile|dose_support|P09t/D09",
                                  "s|0|P09|baseline_profile|hidden|P09t/D09"]
    assert {c["variant"] for c in sec["cells"].values()} == {"hidden", "dose_support"}
    assert "| baseline_profile / hidden | P09t/D09 |" in "\n".join(D.markdown(sec))


# ----------------------------------------------------------------------------------------- C3 P04 q02 denominator
def _p04_rows(tmp_path, status):
    """Rows of one real P04 episode whose submission failed, through the real (frozen) scorer."""
    tmp_path.mkdir()
    ep, _, tests = _bundle(tmp_path)
    epd, gd = ep.model_dump(mode="json"), json.loads((tests / "gold.json").read_text())
    res = score_episode(Episode.model_validate(epd), Gold.model_validate(gd), status, None)
    per = {r.query_id: r.row() for r in res.queries}
    return epd, per, episode_rows("s", 0, epd, gd, status, per, {})


def test_c3_failed_p04_episode_counts_q02_as_missing(tmp_path):
    for status in ("missing_submission", "invalid_output", "length_limit"):
        ep, per, rows = _p04_rows(tmp_path / status, status)
        kinds = {q["query_id"]: q["prediction_kind"] for q in ep["queries"]}
        (q02,) = [r for r in rows if r.kind == "signed_rank"]
        assert q02.eligible and per[q02.query_id]["status"] == "protocol_only"  # what the frozen scorer says
        assert (q02.qstatus, q02.correct) == ("missing_answer", 0.0)  # how the host counts it
        c = summarize_cell(rows)
        assert c["mean_correct"] == 0.0 and c["query_status"] == {"missing_answer": len(kinds)}


def test_c3_audit_example():
    ep = {"episode_id": "e", "task_family": "P04", "baseline_inputs": [{"asset": "x"}],
          "queries": [{"query_id": "q01", "prediction_kind": "numeric_delta", "readout": {}},
                      {"query_id": "q02", "prediction_kind": "signed_rank", "readout": {}}]}

    def gold(elig2=True):
        return {"provenance": {"partition": "dev"}, "queries": [
            {"query_id": "q01", "eligible": True, "cluster_id": "T"},
            {"query_id": "q02", "eligible": elig2, "cluster_id": "T", "ineligibility_reason": "no affected genes"}]}
    failed = {"q01": {"status": "missing_answer", "correct": 0.0}, "q02": {"status": "protocol_only", "correct": None}}
    good = {"q01": {"status": "scored", "correct": 0.8}, "q02": {"status": "scored", "correct": 0.6}}
    a = episode_rows("s", 0, ep, gold(), "invalid_output", failed, {})
    b = episode_rows("s", 0, {**ep, "episode_id": "f"}, gold(), "ok", good, {})
    assert summarize_cell(a + b)["mean_correct"] == pytest.approx(0.35)  # (0 + 0 + 0.8 + 0.6) / 4, not 1.4 / 3
    # an ineligible q02 stays out of the denominator, failed episode or not
    a2 = episode_rows("s", 0, ep, gold(False), "invalid_output",
                      {**failed, "q02": {"status": "ineligible", "correct": None}}, {})
    assert summarize_cell(a2 + b)["mean_correct"] == pytest.approx(1.4 / 3, abs=1e-6)
    # any other protocol_only query (free text waiting for a judge) is still unscored
    ep2 = {**ep, "task_family": "M01", "queries": [{"query_id": "q01", "prediction_kind": "free_explanation"}]}
    (r,) = episode_rows("s", 0, ep2, gold(), "invalid_output", {"q01": {"status": "protocol_only", "correct": None}}, {})
    assert r.qstatus == "protocol_only" and r.correct is None


# ---------------------------------------------------------------------------- C4 alternatives and opaque options
ARMS = ["arm1", "arm2", "arm3", "arm4", "not_identifiable_from_candidates"]


def test_c4_accepted_alternatives_are_correct_and_opaque_options_get_accuracy_only():
    rows = [row(i, "M02", "class_choice", "arm1", "arm4", classes=ARMS, correct=1.0, strata={"role": "selection"})
            for i in range(10)]  # every answer is the accepted alternative
    c = summarize_cell(rows)
    assert c["mean_correct"] == c["accuracy"] == 1.0
    assert "balanced_accuracy" not in c and "macro_f1" not in c and "majority_gold_class_rate" not in c
    k = c["by_kind"]["class_choice:selection"]
    assert k["options"] == "opaque" and k["accuracy"] == 1.0
    assert c["predicted_class_distribution"] == {"arm4": 10}  # shown as answered, not as counted
    assert "class_choice:selection acc 1.0" in A.markdown({"cells": {"s|0|M02|no_baseline_input": c}, "receipts": []})
    wrong = [row(i, "M02", "class_choice", "arm1", "arm2", classes=ARMS, correct=0.0) for i in range(10)]
    assert summarize_cell(wrong)["accuracy"] == 0.0


def test_c4_alternatives_count_in_named_class_metrics():
    rows = [row(0, "I02", "class_choice", "a", "b", classes=["a", "b", "c"], correct=1.0),  # accepted alternative
            row(1, "I02", "class_choice", "a", "c", classes=["a", "b", "c"], correct=0.0),
            row(2, "I02", "class_choice", "b", "b", classes=["a", "b", "c"]),
            row(3, "I02", "class_choice", "b", None, classes=["a", "b", "c"])]  # a failure stays incorrect
    c = summarize_cell(rows)
    assert c["accuracy"] == 0.5 and c["balanced_accuracy"] == 0.5
    # counted labels a, c, b, failed: F1(a) = 2/3, F1(b) = 2/3, F1(c) = 0
    assert c["macro_f1"] == pytest.approx(4 / 9, abs=1e-6)


@pytest.mark.parametrize("classes,opaque", [
    (ARMS, True), (["x1", "x2", "x3", "no_experiment_needed"], True), (["[0, 0]", "[0, 1]", "[1, 1]"], True),
    (D3, False), (SHAPE, False), (["identifiable", "not_identifiable"], False), (["0", "1"], False),
    (["Mediator complex", "Nucleoporins", "insufficient_evidence"], False), (["up", "down", "unchanged"], False)])
def test_c4_opaque_option_names(classes, opaque):
    assert A.opaque_options(classes) is opaque


# ------------------------------------------------------------------------------------------- C5 one kind at a time
def test_c5_class_metrics_are_per_query_kind():
    """Audit example: perfect direction answers and 'flat' for every shape."""
    rows = [row(i, "P09", "direction3", D3[i % 3], D3[i % 3], strata={"variant": "hidden"}) for i in range(30)]
    rows += [row(100 + i, "P09", "dose_shape", SHAPE[i % 4], "flat", classes=SHAPE, strata={"variant": "hidden"})
             for i in range(8)]
    c = summarize_cell(rows)
    assert c["by_kind"]["direction3"]["balanced_accuracy"] == c["by_kind"]["direction3"]["macro_f1"] == 1.0
    s = c["by_kind"]["dose_shape"]
    assert s["balanced_accuracy"] == 0.25 and s["accuracy"] == 0.25 and s["n"] == 8
    assert s["macro_f1"] == pytest.approx(0.1)  # F1(flat) = 2*2/(4+6) = 0.4; the other three are 0
    assert "balanced_accuracy" not in c and "accuracy" not in c  # no pooled number over two questions
    assert c["mean_correct"] == pytest.approx(32 / 38, abs=1e-6)
    assert "direction3 1.0; dose_shape 0.25" in A.markdown({"cells": {"s|0|P09|baseline_profile|hidden": c},
                                                            "receipts": []})


def test_c5_different_choices_of_one_family_are_different_questions():
    rows = [row(1, "S03", "synthetic_choice", "identifiable", "identifiable",
                classes=["identifiable", "not_identifiable"], strata={"role": "identifiability"}),
            row(2, "S03", "synthetic_choice", "x1", "x2", classes=["x1", "x2", "x3", "no_experiment_needed"],
                correct=1.0, strata={"role": "experiment"}),
            row(3, "S03", "synthetic_choice", "[0, 1]", "[0, 0]", classes=["[0, 0]", "[0, 1]", "[1, 1]"],
                strata={"role": "range"})]
    k = summarize_cell(rows)["by_kind"]
    assert {n: (v["options"], v["accuracy"]) for n, v in k.items()} == {
        "synthetic_choice:experiment": ("opaque", 1.0), "synthetic_choice:identifiability": ("named", 1.0),
        "synthetic_choice:range": ("opaque", 0.0)}


# -------------------------------------------------------------------------------------------------- C6 P04 means
def _num(i, pearson, *, skill=None, scored=True, numeric=True):
    d = {"all.pearson": pearson, "gold_top50.pearson": pearson, "all.coverage": 1.0, "gold_top50.coverage": 1.0,
         "all.skill_vs_no_change": skill, "numeric_scale": numeric} if scored else {}
    return row(i, "P04", "numeric_delta", None, None, classes=[], correct=max(0.0, pearson or 0.0), detail=d,
               status="scored" if scored else "missing_answer")


def test_c6_failed_and_constant_profiles_count_zero():
    c = summarize_cell([_num(0, 0.6, skill=0.3), _num(1, None, skill=0.0), _num(2, None, scored=False)])
    assert c["p04_mean_all.pearson"] == c["p04_mean_gold_top50.pearson"] == pytest.approx(0.2)  # not 0.6
    assert c["p04_mean_all.skill_vs_no_change"] == pytest.approx(0.1)  # the failure is the no-change prediction: 0
    assert c["p04_mean_all.coverage"] == pytest.approx(2 / 3, abs=1e-6)
    assert (c["p04_n"], c["p04_n_failed"], c["p04_n_undefined_all.pearson"]) == (3, 1, 1)
    assert c["p04_numeric_scale_rate"] == 1.0
    # the same convention as the primary endpoint
    rows = [_num(0, 0.6), _num(1, None), _num(2, None, scored=False)]
    assert P.metric_fn("pearson_gain_vs_mean_shift")([(r, r) for r in rows])[0] == pytest.approx(0.2)


def test_c6_native_scale_has_no_skill_and_an_all_failed_cell_is_zero():
    native = summarize_cell([_num(0, 0.4, numeric=False), _num(1, None, scored=False)])
    assert native["p04_mean_all.skill_vs_no_change"] is None and native["p04_mean_all.pearson"] == 0.2
    dead = summarize_cell([_num(0, None, scored=False), _num(1, None, scored=False)])
    assert dead["p04_mean_all.pearson"] == 0.0 and dead["p04_numeric_scale_rate"] is None
    assert dead["p04_mean_all.skill_vs_no_change"] is None


# ----------------------------------------------------------------------------------------------- C7 P06 contrast
def test_c7_p06_direction_readout_keeps_the_contrast_only():
    up = {"up": 0.9, "down": 0.05, "equivalent_mean": 0.05}
    rows = [row(i, "P06", "direction3", "up", "up", probs=up, strata={"component": comp, "variant": "both_hidden"},
                sources=("D11",)) for i, comp in enumerate("abcabc")]
    rows += [row(9, "P03", "direction3", "up", "up", probs=up)]  # other families need no component
    pop, excl = D.population(rows)
    assert [(r.family, r.strata.get("component")) for r in pop] == [("P06", "c"), ("P06", "c"), ("P03", None)]
    assert excl == {"P06_not_contrast": 4}
