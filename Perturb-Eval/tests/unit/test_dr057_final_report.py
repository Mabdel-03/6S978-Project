"""DR-057: tied answers in every predicted-class distribution (audit C8, DR-049) and the per-cohort G9 report with
the registered-comparison driver (audit C10). Expected values are written out by hand."""

from __future__ import annotations

import json

import pytest
from test_dr056_analysis_fixes import row
from test_g6_aggregate import _w

from perturb_eval.analysis import aggregate as A
from perturb_eval.analysis import final_report as F
from perturb_eval.analysis import primary as P

U = {"up": 1 / 3, "down": 1 / 3, "equivalent_mean": 1 / 3}


def p3(u, d, e):
    return {"up": u, "down": d, "equivalent_mean": e}


# --------------------------------------------------------------------------------------------------------- C8 ties
@pytest.mark.parametrize("probs,tied", [
    (p3(0.5, 0.5, 0.0), True), (p3(0.2, 0.4, 0.4), True), (U, True), (p3(0.33, 0.33, 0.33), True),
    (p3(0.34, 0.33, 0.33), False), (p3(1.0, 0.0, 0.0), False), ({"de": 0.5, "not_de": 0.5}, True),
    (None, False), ({}, False), ({"up": 1.0}, False)])
def test_c8_a_tie_is_a_shared_maximum(probs, tied):
    assert A.tied_probabilities(probs) is tied


def _tie_rows():
    """10 answers: 4 uniform (scored as 'up', the first declared class), 3 committed 'down', 1 committed 'up', 1 label
    without probabilities, 1 failure. Gold is 'up' for 5 and 'down' for 5."""
    r = [row(i, "P03", "direction3", "up" if i < 2 else "down", "up", probs=U) for i in range(4)]
    r += [row(i, "P03", "direction3", "down", "down", probs=p3(0.1, 0.8, 0.1)) for i in (4, 5, 6)]
    r += [row(7, "P03", "direction3", "up", "up", probs=p3(0.8, 0.1, 0.1)), row(8, "P03", "direction3", "up", "down"),
          row(9, "P03", "direction3", "up", None)]
    return r


def test_c8_ties_are_shown_as_ties_and_no_metric_moves():
    rows = _tie_rows()
    c = A.summarize_cell(rows)
    assert c["predicted_class_distribution"] == {"<failed>": 1, "<tied>": 4, "down": 4, "up": 1}
    assert c["n_tied"] == 4 and c["tie_share"] == round(4 / 9, 6)  # over the nine valid answers
    # the frozen tie rule still scores the uniform answers as 'up': up recall 3/5, down recall 3/5
    assert c["accuracy"] == 0.6 and c["balanced_accuracy"] == 0.6
    untied = [r if r.probs != U else row(i, "P03", "direction3", r.gold, "up", probs=p3(0.8, 0.1, 0.1))
              for i, r in enumerate(rows)]
    d = A.summarize_cell(untied)
    for k in ("accuracy", "balanced_accuracy", "macro_f1", "mean_correct", "mean_correct_ci95"):
        assert c[k] == d[k]
    assert d["n_tied"] == 0 and d["predicted_class_distribution"] == {"<failed>": 1, "down": 4, "up": 5}


def test_c8_verdict_collapse_is_read_on_committed_answers_only():
    gold = ["up", "down"] * 10
    mostly = [row(i, "P03", "direction3", g, "up", probs=U) for i, g in enumerate(gold)]
    assert A.answer_reading(mostly) == {"reading": "mostly_tied", "n_committed": 0, "top_committed_class": None,
                                        "top_committed_share": None}
    coll = [row(i, "P03", "direction3", g, "down", probs=p3(0.1, 0.8, 0.1)) for i, g in enumerate(gold)]
    assert A.answer_reading(coll)["reading"] == "collapsed"
    same_gold = [row(i, "P03", "direction3", "down", "down", probs=p3(0.1, 0.8, 0.1)) for i in range(10)]
    assert A.answer_reading(same_gold)["reading"] == "varied"  # gold itself is one class: nothing to flag
    assert A.answer_reading([row(0, "P03", "direction3", "up", None)])["reading"] == "no_valid_answers"


def test_c8_registered_comparison_reports_ties_of_both_arms():
    reg, _ = P.load_registry()
    comp = next(c for c in reg["comparisons"] if c["id"] == "PC2")
    gold = [("up", "down", "equivalent_mean")[i % 3] for i in range(36)]
    s = [row(i, "P03", "direction3", g, "up", probs=U) for i, g in enumerate(gold)]
    c = [row(i, "P03", "direction3", g, g, probs={k: float(k == g) for k in U}) for i, g in enumerate(gold)]
    r = P.run_comparison(comp, s, c, reg["test"])
    assert r["predicted_class_distribution"] == {"<tied>": 36}
    assert r["comparator_predicted_class_distribution"] == {"down": 12, "equivalent_mean": 12, "up": 12}
    assert r["ties"] == {"system": {"n_tied": 36, "tie_share": 1.0}, "comparator": {"n_tied": 0, "tie_share": 0.0}}
    assert r["value_system"] == pytest.approx(1 / 3) and r["value_comparator"] == 1.0  # metric unchanged by ties
    assert r["cluster_registered"] == "target" and r["cluster_resampled"] == "gold cluster_id"


def test_c8_control_views_count_ties_per_category():
    cl = ["Mediator complex", "Nucleoporins", "Exosome complex"]
    ep = {"task_family": "I02", "queries": [{"query_id": "q01", "prediction_kind": "class_choice", "candidates": cl}]}
    st = {"view": "conflicting_metadata", "name_class": cl[0], "signature_class": cl[1]}
    rows = []
    for i, v in enumerate([(0.4, 0.4, 0.2), (0.8, 0.1, 0.1), (0.1, 0.8, 0.1)]):
        g = {"provenance": {"partition": "test"}, "queries": [
            {"query_id": "q01", "eligible": False, "cluster_id": "c", "strata": st,
             "ineligibility_reason": "conflicting_metadata_control"}]}
        a = {"query_id": "q01", "prediction_kind": "class_choice", "effect_scale": "categorical", "label": None,
             "probabilities": dict(zip(cl, v))}
        rows += A.episode_rows("s", 0, {**ep, "episode_id": f"e{i}"}, g, "ok", {}, {"q01": a})
    ctl = A.summarize_cell(rows)["control"]
    assert ctl["predicted_class_distribution"] == {"<tied>": 1, cl[0]: 1, cl[1]: 1} and ctl["n_tied"] == 1
    assert ctl["conflict"]["name_class_rate"] == round(2 / 3, 6)  # the rate keeps the frozen tie rule ...
    assert ctl["conflict"]["tied"] == {"name_class": 1, "signature_class": 0, "other_class": 0}  # ... and says so


def test_p06_arm_and_contrast_questions_get_their_own_metrics():
    a = [row(i, "P06", "direction3", g, g, strata={"component": "a"}) for i, g in enumerate(["up", "down"])]
    c = [row(i + 5, "P06", "direction3", g, "up", strata={"component": "c"}) for i, g in enumerate(["up", "down"])]
    cell = A.summarize_cell(a + c)
    assert {k: v["balanced_accuracy"] for k, v in cell["by_kind"].items()} == {"direction3:a": 1.0, "direction3:c": 0.5}
    assert "balanced_accuracy" not in cell  # two questions, no pooled value


# -------------------------------------------------------------------------------------------------- the G9 tables
MO = F.METADATA_TASK_SET
CFG = {"plan_name": "t", "cohorts": {
    "P03.G02": {"caps": {"primary": None, "grid": 1}}, "P04.G02": {"caps": {"grid": 1}},
    "P04.G04": {"caps": {"grid": 1}}, "P07.G06": {"caps": {"grid": None}}, "P07.all": {"caps": {"grid": None}},
    "P06.G04": {"caps": {"grid": 1}}},
    "stages": {"primary": {"systems": ["chat"], "cohorts": ["P03.G02"]},
               "grid": {"systems": "all_unblocked", "cohorts": "all"}}}
REG = {"chat": {"class": "qwen"}, "prof": {"class": "c2s_original"},
       "ad": {"class": "c2s_original", "split_profile": "G02"}}


def _coh(cid, stages, stratum=False):
    fam, prof = cid.split(".")
    return {"cohort": cid, "family": fam, "profile": None if prof == "all" else prof, "exposure_stratum": stratum,
            "stages": {s: {"n_units": len(next(iter(x[0].values()))), "episode_ids": x[0],
                           "multi_draw_episode_ids": x[1]} for s, x in stages.items()}}


def _plan():
    v = "v0.1.0"
    co = {"P03.G02": _coh("P03.G02", {"primary": ({v: ["a1", "a2"], MO: ["m1", "m2"]}, {v: ["a1"], MO: ["m1"]}),
                                      "grid": ({v: ["a1"], MO: ["m1"]}, {v: ["a1"], MO: ["m1"]})}),
          "P04.G02": _coh("P04.G02", {"grid": ({v: ["d1", "d2"]}, {v: []})}),
          "P04.G04": _coh("P04.G04", {"grid": ({v: ["d2", "d3"]}, {v: []})}),
          "P07.G06": _coh("P07.G06", {"grid": ({v: ["c6"]}, {v: []})}),
          "P07.all": _coh("P07.all", {"grid": ({v: ["c1", "c6", "c9"]}, {v: ["c1"]})}),
          "P06.G04": _coh("P06.G04", {"grid": ({v: []}, {v: []})})}
    metas = {"a1": {"view": "baseline_profile", "profile": "G02"}, "a2": {"view": "baseline_profile", "profile": "G02"},
             "m1": {"view": "metadata_only", "profile": "G02"}, "m2": {"view": "metadata_only", "profile": "G02"},
             "d1": {}, "d2": {}, "d3": {}, "c1": {"profile": "G01"}, "c6": {"profile": "G06"}, "c9": {"profile": "G09a"}}
    return F.Plan(CFG, co, metas)


def test_c10_one_table_per_cohort_and_split_profile():
    t = {x.id: x for x in F.tables_of(_plan())}
    assert sorted(t) == ["grid/P03.G02", "grid/P04.G02", "grid/P04.G04", "grid/P06.G04", "grid/P07.G06",
                         "grid/P07.all[G01]", "grid/P07.all[G09a]", "primary/P03.G02"]  # G06 has its own cohort
    assert t["grid/P07.all[G01]"].ids == {"v0.1.0": {"c1"}} and t["grid/P07.all[G01]"].multi == {"v0.1.0": {"c1"}}
    # d2 is test under two profiles, so it belongs to both P04 tables
    assert "d2" in t["grid/P04.G02"].all_ids() and "d2" in t["grid/P04.G04"].all_ids()


def test_c10_no_planned_request_is_outside_every_table():
    """P07.G06 and P07.all hold the same G06 episode but drew their repeat samples separately (found in the dry run on
    the real plan: 16 draws of P07 G06 episodes were in no table)."""
    plan = _plan()
    plan.cohorts["P07.all"]["stages"]["grid"]["multi_draw_episode_ids"]["v0.1.0"] = ["c1", "c6"]
    t = {x.id: x for x in F.tables_of(plan)}
    assert t["grid/P07.G06"].multi == {"v0.1.0": {"c6"}}
    plan.metas["c9"] = {"profile": None}  # an episode without a profile in a pooled cohort would fall out
    with pytest.raises(F.ReportRefusal, match="planned requests"):
        F.tables_of(plan)


def _rows(system="chat"):
    def mk(e, gold, label, fam="P03", view="baseline_profile", draw=0, **kw):
        r = row(0, fam, "direction3", gold, label, ep=e, view=view, cluster=f"T{e}", **kw)
        r.system, r.draw = system, draw
        return r
    out = [mk("a1", "up", "up"), mk("a2", "down", "up"), mk("m1", "up", "down", view="metadata_only"),
           mk("m2", "down", "down", view="metadata_only"), mk("a1", "up", "up", draw=1), mk("a1", "up", "down", draw=2),
           mk("m1", "up", "down", view="metadata_only", draw=1), mk("m1", "up", "down", view="metadata_only", draw=2)]
    out += [mk(e, "up", "up", fam="P07") for e in ("c1", "c6", "c9")] + [mk("c1", "up", "up", fam="P07", draw=d)
                                                                         for d in (1, 2)]
    for e, v in (("d1", 0.2), ("d2", 0.4), ("d3", 0.9)):
        r = row(0, "P04", "numeric_delta", None, None, classes=[], correct=v, ep=e, cluster=e,
                detail={"all.pearson": v})
        r.system = system
        out.append(r)
    return out


def _ev(rows):
    return F.Evidence(rows, {(r.draw, r.episode_id): "scored" for r in rows})


def test_c10_tables_use_the_cohort_ids_and_draws_compare_the_same_episodes():
    plan, ev = _plan(), _ev(_rows())
    res = {t.id: F.table_result(t, "chat", REG["chat"], CFG, ev, (None, None)) for t in F.tables_of(plan)}
    k = "chat|0|P03|baseline_profile"
    assert res["primary/P03.G02"]["cells"][k]["accuracy"] == 0.5  # a1 right, a2 wrong
    assert res["grid/P03.G02"]["cells"][k]["accuracy"] == 1.0  # the grid table holds a1 only
    assert res["grid/P04.G02"]["cells"]["chat|0|P04|baseline_profile"]["p04_mean_all.pearson"] == 0.3
    assert res["grid/P04.G04"]["cells"]["chat|0|P04|baseline_profile"]["p04_mean_all.pearson"] == 0.65
    assert res["grid/P07.all[G01]"]["cells"]["chat|0|P07|baseline_profile"]["n_episodes"] == 1
    d = res["primary/P03.G02"]["draws"]["baseline_profile"]  # a1 only: a2 has no second draw
    assert d["n_queries"] == 1 and d["mean_correct_by_draw"] == {"0": 1.0, "1": 1.0, "2": 0.0}
    assert d["same_answer_all_draws"] == 0.0
    assert res["primary/P03.G02"]["draws"]["metadata_only"]["same_answer_all_draws"] == 1.0
    assert all(r["coverage"]["closed"] for r in res.values()) and res["grid/P06.G04"]["coverage"]["status"] == "empty"


def test_c10_every_expected_cell_is_accounted_for():
    t = {x.id: x for x in F.tables_of(_plan())}
    st = {(0, "a1"): "scored", (1, "a1"): "scored", (2, "a1"): "trial_failed", (0, "a2"): "context_overflow"}
    c = F.coverage(t["primary/P03.G02"], "chat", REG["chat"], CFG, st)
    assert not c["closed"] and c["status"] == "incomplete"
    assert c["task_sets"]["v0.1.0"]["draws"] == {
        "0": {"expected": 2, "scored": 1, "context_overflow": 1}, "1": {"expected": 1, "scored": 1},
        "2": {"expected": 1, "trial_failed": 1}}
    assert c["task_sets"][MO]["draws"]["0"] == {"expected": 2, "absent": 2}
    assert F.coverage(t["primary/P03.G02"], "prof", REG["prof"], CFG, {})["status"] == "not_in_stage"
    g = F.coverage(t["grid/P03.G02"], "prof", REG["prof"], CFG, {(d, "a1"): "scored" for d in (0, 1, 2)})
    assert g["closed"] and g["status"] == "complete" and g["task_sets"][MO] == {"scope": "view_absent"}
    assert F.coverage(t["grid/P04.G04"], "ad", REG["ad"], CFG, {})["status"] == "out_of_scope"
    u = F.coverage(t["grid/P04.G02"], "ad", REG["ad"], CFG, {(0, e): "declared_unsupported" for e in ("d1", "d2")})
    assert u["closed"] and u["status"] == "unsupported"
    assert F.coverage(t["grid/P04.G02"], "ad", REG["ad"], CFG, {})["status"] == "missing"


def test_headline_needs_the_label_rule_the_cohort_clusters_and_a_clean_cohort():
    gold = ["up", "down", "equivalent_mean"] * 30
    rows = [row(i, "P03", "direction3", g, g if i % 2 else "up", cluster=f"c{i}") for i, g in enumerate(gold)]
    el = {"cells": {"P03/D02": {"headline_eligible": True, "class_balance": {"balanced": False}}}}
    b = F.by_source(rows, False, el)["baseline_profile||P03/D02"]
    assert b["status"] == "headline" and b["class_balanced"] is False
    # odd rows are right, even rows answer 'up': up 30/30, the other classes 15/30
    assert {k: v["recall"] for k, v in b["recall"].items()} == {"up": 1.0, "down": 0.5, "equivalent_mean": 0.5}
    assert b["balanced_accuracy"] == round(2 / 3, 6) and b["recall"]["up"]["ci95"] == [1.0, 1.0]
    lo, hi = b["recall"]["down"]["ci95"]
    assert 0.25 < lo < 0.5 < hi < 0.75
    assert F.by_source(rows, True, el)["baseline_profile||P03/D02"]["status"] == "descriptive"
    assert F.by_source(rows[:-3], False, el)["baseline_profile||P03/D02"]["status_reason"].startswith("cohort: 29 < 30")
    assert F.by_source(rows, False, None)["baseline_profile||P03/D02"]["status"] == "not_assessed"


def test_baselines_sit_in_the_same_tables_and_must_cover_them():
    t = {x.id: x for x in F.tables_of(_plan())}["primary/P03.G02"]
    base = [r for r in _rows("gene_prior") if r.view == "baseline_profile" and r.draw == 0 and r.family == "P03"]
    out = F.baseline_tables(t, ["gene_prior"], lambda f, p, b: base, None)
    assert out["gene_prior"]["cells"]["gene_prior|0|P03|baseline_profile"]["accuracy"] == 0.5
    assert list(out["gene_prior"]["by_source"]) == ["baseline_profile||P03/D02"]
    with pytest.raises(F.ReportRefusal, match="covers 1 of 2"):
        F.baseline_tables(t, ["gene_prior"], lambda f, p, b: base[:1], None)


def test_m02_tables_show_what_the_option_count_gives_away():
    ni = "not_identifiable_from_candidates"

    def ep(opts):
        return {"queries": [{"query_id": "q01", "prediction_kind": "class_choice", "candidates": opts}]}

    def gold(label, alt=()):
        return {"queries": [{"query_id": "q01", "eligible": True, "categorical_label": label,
                             "accepted_alternatives": list(alt)}]}
    four, two = ["arm1", "arm2", "arm3", "arm4", ni], ["arm1", "arm2", ni]
    eps = {"a": ep(four), "b": ep(four), "c": ep(two), "d": ep(two)}
    golds = {"a": gold("arm1", ["arm4"]), "b": gold("arm2", ["arm3"]), "c": gold(ni), "d": gold(ni)}
    # first arm: a right, b wrong; both 2-arm panels right -> 3/4. Random arm: (1/2 + 1/2 + 1 + 1) / 4
    # uniform option: (2/5 + 2/5 + 1/3 + 1/3) / 4
    assert F.option_count_rule(eps, eps, golds) == {"n": 4, "rule": 0.75, "rule_random_arm": 0.75, "uniform": 0.366667}


def test_tables_state_their_composition_and_limits():
    t = F.Table("grid/P03.G03", "grid", "P03.G03", "P03", "G03", {"v0.1.0": {"a", "b"}, MO: {"c"}}, {}, False)
    m = {"a": {"source_id": "D06", "context_key": "cell_line=A549|plate=1"},
         "b": {"source_id": "D02", "context_key": "cell_line=RPE1|screen=x"}, "c": {}}
    comp = F.composition(t, m)
    assert comp == {"D02 RPE1": 1, "D06 A549": 1} and "single compounds" in F.notes_of(t, comp)[0]
    assert F.notes_of(t, {"D02 RPE1": 1}) == []
    t.family, t.profile = "P09", "G08e"
    assert "public training support" in F.notes_of(t, {})[0]


# ------------------------------------------------------------------------------------- the registered comparisons
def _pc_world(n=36):
    v = "v0.1.0"
    full, meta = [f"f{i}" for i in range(n)], [f"m{i}" for i in range(n)]
    co = {"P03.G02": _coh("P03.G02", {"primary": ({v: full, MO: meta}, {v: [], MO: []})})}
    metas = {**{e: {"view": "baseline_profile", "profile": "G02"} for e in full},
             **{e: {"view": "metadata_only", "profile": "G02"} for e in meta}}
    cfg = {"plan_name": "t", "cohorts": {"P03.G02": {"caps": {"primary": None}}},
           "stages": {"primary": {"systems": ["chat"], "cohorts": ["P03.G02"]}}}
    gold = [("up", "down", "equivalent_mean")[i % 3] for i in range(n)]

    def mk(e, i, label, view):
        r = row(0, "P03", "direction3", gold[i], label, ep=e, view=view, cluster=f"T{i}", pair_key=f"u{i}")
        r.system = "chat"
        return r
    rows = [mk(e, i, gold[i], "baseline_profile") for i, e in enumerate(full)]
    rows += [mk(e, i, "up", "metadata_only") for i, e in enumerate(meta)]
    base = [mk(e, i, "down", "baseline_profile") for i, e in enumerate(full)]
    reg, _ = P.load_registry()
    comps = {c["id"]: {**c, "system": "chat"} for c in reg["comparisons"]}
    return F.Plan(cfg, co, metas), rows, base, comps, reg


FROZEN = {"comparators": {"B*_P03_G02": {"best": "gene_prior"}}}


def test_driver_selects_the_registered_rows_and_the_frozen_comparator():
    plan, rows, base, comps, reg = _pc_world()
    asked = []
    a, b, info = F.comparison_rows(comps["PC2"], plan, _ev(rows), lambda *k: asked.append(k) or base, FROZEN)
    assert asked == [("P03", "G02", "gene_prior")] and info["comparator_baseline"] == "gene_prior"
    assert {r.view for r in a} == {"baseline_profile"} and len(a) == len(b) == 36
    r = P.run_comparison(comps["PC2"], a, b, reg["test"])
    assert r["value_system"] == 1.0 and r["value_comparator"] == pytest.approx(1 / 3)
    a, b, info = F.comparison_rows(comps["PC7"], plan, _ev(rows), None, FROZEN)
    assert info["n_episodes"] == {"baseline_profile": 36, "metadata_only": 36}
    r = P.run_comparison(comps["PC7"], a, b, reg["test"])
    assert r["estimate"] == pytest.approx(2 / 3) and r["n_clusters"] == 36


def test_driver_refuses_partial_exposed_or_mislabelled_rows():
    plan, rows, base, comps, reg = _pc_world()
    get = lambda *k: base  # noqa: E731
    with pytest.raises(F.ReportRefusal, match="system side is incomplete"):
        F.comparison_rows(comps["PC2"], plan, _ev(rows[1:]), get, FROZEN)
    with pytest.raises(F.ReportRefusal, match="comparator gene_prior side is incomplete"):
        F.comparison_rows(comps["PC2"], plan, _ev(rows), lambda *k: base[1:], FROZEN)
    rows[0].strata = {"exposure": "development_exposed:prior"}
    with pytest.raises(F.ReportRefusal, match="development-exposed"):
        F.comparison_rows(comps["PC2"], plan, _ev(rows), get, FROZEN)
    rows[0].strata = {}
    rows[0].view = "no_baseline_input"  # the audit C1 fault: the release index knows better than the row
    a, b, _ = F.comparison_rows(comps["PC2"], plan, _ev(rows), get, FROZEN)
    with pytest.raises(ValueError, match="views"):
        P.run_comparison(comps["PC2"], a, b, reg["test"])


def test_driver_declared_gaps_are_counted_and_never_drop_pairs_silently():
    plan, rows, base, comps, _ = _pc_world()
    ev = _ev(rows[1:])
    ev.state[(0, "f0")] = "context_overflow"
    a, b, info = F.comparison_rows(comps["PC2"], plan, ev, lambda *k: base, FROZEN)
    assert len(a) == 35 and len(b) == 36 and info["gaps"] == {"context_overflow": 1}
    with pytest.raises(F.ReportRefusal, match="recorded decision"):
        F.comparison_rows(comps["PC7"], plan, ev, None, FROZEN)
    none = F.Evidence([], {(0, e): "declared_unsupported" for e in plan.episode_ids()})
    a, b, info = F.comparison_rows(comps["PC2"], plan, none, lambda *k: base, FROZEN)
    assert a == b == [] and info["gaps"] == {"declared_unsupported": 36}  # -> "not estimable", p = 1


# ------------------------------------------------------------------------------------------------------- receipts
FZ = {"system_config_sha256": "c" * 64, "model_manifest_sha256": "m" * 64}


def test_only_frozen_complete_passed_receipts_count():
    ok = {**FZ, "complete": True, "passed": True, "n_trial_exceptions": 0, "classes": {"packaged": 3}}
    assert F.usable(ok, FZ, {"r2"}, "r2") is None
    assert "frozen system_config" in F.usable({**ok, "system_config_sha256": "x"}, FZ, {"r2"}, "r2")
    assert "not frozen" in F.usable(ok, FZ, {"r2"}, "r1")
    assert F.usable({**ok, "complete": False}, FZ, {"r2"}, "r2") == "incomplete"
    assert F.usable({**ok, "passed": False}, FZ, {"r2"}, "r2") == "not_passed"
    gap = {**FZ, "complete": True, "passed": False, "classes": {"declared_unsupported": 2, "context_overflow": 1}}
    assert F.usable(gap, FZ, {"r2"}, "r2") is None


def _world(root):
    """Two episodes (one scored, one declared unsupported) packaged twice, and a receipt of another config."""
    import test_dr056_analysis_fixes as T

    ep, g = T._p03("a1", [{"asset": "x"}])
    rd = T._receipt(root, "r2", "a1", ep, g, "baseline_profile", "up")
    sub = root / "harbor" / "r2" / "s1"
    _w(sub / "subset.json", {"release": "r2", "tasks": {"pe-t1": "a1", "pe-t2": "a2"}})
    cls = {"pe-t1": {"class": "packaged", "family": "P03", "episode_id": "a1"},
           "pe-t2": {"class": "declared_unsupported", "family": "P03", "episode_id": "a2"}}
    rec = {**json.loads((rd / "receipt.json").read_text()), **FZ, "classes": {"packaged": 1, "declared_unsupported": 1}}
    base = root / "runs" / "r" / "harbor" / "sysA"
    import shutil
    for name, x in (("20261213T01", {}), ("20261213T02", {}), ("20261213T03", {"system_config_sha256": "old"})):
        shutil.copytree(rd, base / name)
        _w(base / name / "classification.json", cls)
        _w(base / name / "receipt.json", {**rec, **x})
    shutil.rmtree(rd)
    return base


def test_collect_counts_an_episode_once_and_lists_what_it_left_out(tmp_path):
    _world(tmp_path)
    ev = F.collect(tmp_path, "r", "sysA", FZ, {"r2"}, {})
    assert ev.state == {(0, "a1"): "scored", (0, "a2"): "declared_unsupported"} and len(ev.rows) == 1
    assert ev.used == ["20261213T02"] and ev.n_superseded_episodes == 2
    assert [x["reason"] for x in ev.excluded] == ["superseded by newer receipts", "not the frozen system_config_sha256"]


def test_collect_flags_a_packaged_episode_without_verifier_output(tmp_path):
    base = _world(tmp_path)
    (base / "20261213T02" / "jobs" / "package" / "pe-t1__x" / "verifier" / "metrics.json").unlink()
    assert F.collect(tmp_path, "r", "sysA", FZ, {"r2"}, {}).state[(0, "a1")] == "trial_failed"


def test_build_is_deterministic_and_renders(tmp_path):
    _world(tmp_path)
    _w(tmp_path / "releases" / "r2" / "index" / "P03" / "meta.jsonl", "".join(json.dumps(
        {"episode_id": e, "family": "P03", "view": "baseline_profile", "profile": "G02"}) + "\n" for e in ("a1", "a2")))
    cfg = {"plan_name": "t", "cohorts": {"P03.G02": {"caps": {"grid": None}}},
           "stages": {"grid": {"systems": "all_unblocked", "cohorts": "all"}}}

    def once():
        plan = F.Plan(cfg, {"P03.G02": _coh("P03.G02", {"grid": ({"v0.1.0": ["a1", "a2"]}, {"v0.1.0": []})})})
        return F.build(tmp_path, "r", plan=plan, freeze={"systems": {"sysA": FZ}, "releases": {"r2": "x"}},
                       classes={"sysA": {"class": "qwen"}}, log=lambda m: None)
    a, b = once(), once()
    assert json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)  # T-A09
    v = a["tables"]["grid/P03.G02"]["systems"]["sysA"]
    assert v["coverage"]["status"] == "complete" and v["cells"]["sysA|0|P03|baseline_profile"]["accuracy"] == 1.0
    assert a["ledger"] == {"closed": True, "n_open_cells": 0, "open_cells": []}
    assert a["primary"]["status"] == "not_run"
    md = F.markdown(a)
    assert "## grid/P03.G02" in md and "| sysA | baseline_profile | direction3 | 1 | 1 | ok 1 | 1.000" in md
    with pytest.raises(F.ReportRefusal, match="in no frozen release"):
        F.load_metas(tmp_path, ["r2"], {"a1", "zz"})
