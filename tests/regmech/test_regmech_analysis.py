"""RegMech analysis statistics (T-STATS-01..03) and the collapse / validity logic, on hand-built trial frames."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from dnaharness.bm.regmech import analysis as A

REPO = Path(__file__).resolve().parents[2]
THR = yaml.safe_load((REPO / "configs" / "regmech" / "gates.yaml").read_text())["collapse"]

COLS = dict(execution_status="completed", parse_status="valid", finish_reason="stop", cut_in_think=False,
            output_tokens=100, gold=None, additive_copy=False, correct=None, item_id=None, day=0, subtask=None,
            variant=None, high_precision=True, y11_measured=None, eps_disp=0.0, c=2.05, c_set_id=None,
            c_member=None, c_holdout_class=None, c_depth=None, c_decisive=None, c_prior=None, c_episode=None)


def _row(**kw) -> dict:
    r = dict(COLS)
    r.update(kw)
    r.setdefault("item_id", r.get("query_id"))
    return r


def _b_rows(model, cond, losses, attempts=1, points=None) -> list:
    """losses: {component: {family: loss}} -> one query per family (day 0), `attempts` identical attempts."""
    out, i = [], 0
    for comp, fams in losses.items():
        for fam, loss in fams.items():
            for a in range(attempts):
                pt = points[i] if points is not None else float(i)
                out.append(_row(model=model, condition=cond, track="B_missing", attempt=a, reward=1.0 - loss,
                                point=pt, query_id=f"{fam}|0", family_id=fam, component_id=comp))
            i += 1
    return out


# -------------------------------------------------------------------------------------------------- T-STATS-01

def test_component_weighting_and_attempt_duplication():
    # component X: three families at loss 0; component Y: one family at loss 1 -> equal component weight = 0.5
    losses = {"X": {"f1": 0.0, "f2": 0.0, "f3": 0.0}, "Y": {"f4": 1.0}}
    T1 = pd.DataFrame(_b_rows("m", "b_missing_raw", losses, attempts=1))
    s1 = A.b_component_loss(T1, "m", "b_missing_raw")
    assert s1.to_dict() == {"X": 0.0, "Y": 1.0} and s1.mean() == 0.5
    # duplicating attempts (or prompts of the same query) neither adds groups nor shrinks the interval
    T3 = pd.DataFrame(_b_rows("m", "b_missing_raw", losses, attempts=3))
    s3 = A.b_component_loss(T3, "m", "b_missing_raw")
    pd.testing.assert_series_equal(s1, s3)
    b1, b3 = A.boot_mean(s1.to_numpy()), A.boot_mean(s3.to_numpy())
    assert b1 == b3 and b1["n"] == 2


def test_query_level_attempt_mean_before_family():
    # one family, two days (two queries); attempts differ only within a query
    rows = [_row(model="m", condition="c", track="B_missing", attempt=a, reward=r, point=0.0,
                 query_id=f"f|{d}", family_id="f", component_id="K", day=d)
            for d, rs in ((0, (1.0, 0.0)), (3, (1.0, 1.0))) for a, r in enumerate(rs)]
    s = A.b_component_loss(pd.DataFrame(rows), "m", "c")
    assert s["K"] == pytest.approx((0.5 + 0.0) / 2)


# -------------------------------------------------------------------------------------------------- T-STATS-02

def test_paired_bootstrap_preserves_pairing():
    rng = np.random.default_rng(0)
    base = pd.Series(rng.uniform(0.0, 0.9, size=40), index=[f"k{i}" for i in range(40)])
    worse = base + 0.1                      # every component exactly 0.1 worse
    r = A.paired(base, worse)
    assert r["mean"] == pytest.approx(0.1) and r["lo"] == pytest.approx(0.1) and r["hi"] == pytest.approx(0.1)
    assert r["p_le_0"] == 0.0 and r["n"] == 40
    # an unpaired resample of the same numbers would be wide; the paired one must not depend on base spread
    assert r["sd_diff"] == pytest.approx(0.0, abs=1e-12)
    # misaligned indices: only common components are paired
    r2 = A.paired(base.iloc[:10], worse.iloc[5:20])
    assert r2["n"] == 5


def test_paired_hand_fixture_and_sign():
    a = pd.Series({"A": 0.2, "B": 0.4})
    b = pd.Series({"A": 0.3, "B": 0.7})
    r = A.paired(a, b)                      # b - a: positive = a has the lower loss
    assert r["mean"] == pytest.approx(0.2) and r["loss_a"] == pytest.approx(0.3) and r["loss_b"] == pytest.approx(0.5)
    assert 0.1 - 1e-12 <= r["lo"] <= r["hi"] <= 0.3 + 1e-12
    # bootstrap is seeded: identical calls agree
    assert A.paired(a, b) == r


def test_holm_step_down():
    h = A.holm({"a": 0.01, "b": 0.02, "c": 0.04})
    assert all(h[k]["reject"] for k in "abc")
    h = A.holm({"a": 0.01, "b": 0.03, "c": 0.04})
    assert h["a"]["reject"] and not h["b"]["reject"] and not h["c"]["reject"]     # stops at the first failure
    assert h["a"]["holm_threshold"] == pytest.approx(0.05 / 3)
    assert A.holm({"a": None, "b": 0.001})["b"]["reject"]


# -------------------------------------------------------------------------------------------------- T-STATS-03

def test_constants_match_registered_plan():
    plan = yaml.safe_load((REPO / "configs" / "regmech" / "analysis_plan.yaml").read_text())
    gates = yaml.safe_load((REPO / "configs" / "regmech" / "gates.yaml").read_text())
    assert plan["aggregation"]["bootstrap"]["n"] == A.N_BOOT == gates["G9"]["n_boot"]
    assert plan["aggregation"]["bootstrap"]["seed"] == A.BOOT_SEED == gates["G9"]["boot_seed"]
    assert plan["endpoints"]["B_primary"]["delta_log2"] == A.DELTA_LOG2 == gates["G9"]["delta_log2"]
    assert plan["endpoints"]["C_primary"]["chance"] == 0.5
    pc = plan["collapse_preconditions"]
    assert pc["B"] == {k: gates["collapse"][k] for k in pc["B"]}
    assert pc["C"]["accept_share_range"] == gates["collapse"]["c_accept_share"]
    assert plan["aggregation"]["missing_or_invalid"] == "score_as_scorer"


def test_missing_answer_scores_loss_one():
    rows = _b_rows("m", "c", {"K": {"f": 0.0}})
    rows.append(_row(model="m", condition="c", track="B_missing", attempt=1, reward=0.0, point=None,
                     parse_status="absent", query_id="f|0", family_id="f", component_id="K"))
    s = A.b_component_loss(pd.DataFrame(rows), "m", "c")
    assert s["K"] == pytest.approx(0.5)     # (0 + 1) / 2 -- never dropped


# ------------------------------------------------------------------------------------------------- collapse

def test_b_collapse_constant_answerer():
    losses = {f"k{i}": {f"f{i}": 0.5} for i in range(10)}
    T = pd.DataFrame(_b_rows("m", "b_missing_raw", losses, points=[0.0] * 10) +
                     _b_rows("m", "b_missing_annotations", losses, points=[0.0] * 10))
    r = A.b_collapse(T, "m", "b_missing_raw", THR)
    assert r["modal_share"] == 1.0 and r["flags"]["modal"] and r["collapsed"]
    assert r["identity"]["b_missing_annotations"] == 1.0 and r["flags"]["cross_condition_identity"]


def test_b_collapse_varied_answerer():
    losses = {f"k{i}": {f"f{i}": 0.5} for i in range(10)}
    T = pd.DataFrame(_b_rows("m", "b_missing_raw", losses, points=[i * 0.1 for i in range(10)]) +
                     _b_rows("m", "b_missing_annotations", losses, points=[1 + i * 0.1 for i in range(10)]))
    r = A.b_collapse(T, "m", "b_missing_raw", THR)
    assert not r["collapsed"] and r["modal_share"] == pytest.approx(0.1)


# ------------------------------------------------------------------------------------------------------ C

def _c_frame(answer, n_sets=40, cond="c_raw", model="m") -> pd.DataFrame:
    """Matched sets: E0 gold g; E1 (DNA edit) and E2 (sibling graph) flip it; E3 / E4 keep it. answer(member, g,
    gold) -> point."""
    rows = []
    for s in range(n_sets):
        g = s % 2
        golds = {"E0": g, "E1": 1 - g, "E2": 1 - g, "E3": g, "E4": g}
        for mem, gold in golds.items():
            pt = answer(mem, g, gold)
            rows.append(_row(model=model, condition=cond, track="C_grounded", attempt=0,
                             reward=float(pt == gold), point=float(pt), gold=gold, query_id=f"s{s}{mem}",
                             item_id=f"s{s}{mem}", c_set_id=f"s{s}", c_member=mem, c_holdout_class=(s % 4 == 0),
                             c_depth=1 + s % 4, c_prior="real/named/pro", c_episode=f"s{s}{mem}"))
    return pd.DataFrame(rows)


def test_c_constant_answerer_is_collapsed_and_fails_pairs():
    r = A.c_analysis(_c_frame(lambda m, g, gold: 1), THR)["cells"]["m|c_raw"]
    assert r["accuracy"] == pytest.approx(0.5) and r["accept_share"] == 1.0 and r["collapsed"]
    assert r["pair_E0E1"] == 0.0 and r["pair_E0E2"] == 0.0


def test_c_perfect_answerer():
    r = A.c_analysis(_c_frame(lambda m, g, gold: gold), THR)["cells"]["m|c_raw"]
    assert r["accuracy"] == 1.0 and r["pair_E0E1"] == 1.0 and r["pair_E0E2"] == 1.0
    assert r["invariance_E3"] == 1.0 and r["invariance_E4"] == 1.0 and not r["collapsed"]
    assert r["accuracy_heldout"] == 1.0 and r["heldout_ci_vs_065"]["lo"] > 0


def test_c_dna_blind_and_graph_blind_answerers():
    # DNA-blind: reads the graph/context but not the edit -> E1 answered like E0 (pair_E0E1 = 0)
    blind_dna = lambda m, g, gold: g if m in ("E0", "E1", "E3", "E4") else 1 - g
    r = A.c_analysis(_c_frame(blind_dna), THR)["cells"]["m|c_raw"]
    assert r["pair_E0E1"] == 0.0 and r["pair_E0E2"] == 1.0
    # graph-blind: reads the DNA but not the graph -> E2 answered like E0 (pair_E0E2 = 0)
    blind_graph = lambda m, g, gold: g if m in ("E0", "E2", "E3", "E4") else 1 - g
    r = A.c_analysis(_c_frame(blind_graph), THR)["cells"]["m|c_raw"]
    assert r["pair_E0E2"] == 0.0 and r["pair_E0E1"] == 1.0


def test_c_extraction_gap_paired_by_episode():
    T = pd.concat([_c_frame(lambda m, g, gold: gold, cond="c_symbolic"),
                   _c_frame(lambda m, g, gold: 1, cond="c_raw")])
    gap = A.c_analysis(T, THR)["extraction_gap"]["m|c_raw"]
    assert gap["mean"] == pytest.approx(0.5) and gap["n"] == 40


# ----------------------------------------------------------------------------------------------- validity

def _validity(g6, g9=None, collapsed=False):
    B = {"m": {"collapse": {"b_missing_raw": {"collapsed": collapsed}}}}
    Cres = {"cells": {"m|c_raw": {"collapsed": False}}}
    simple = {"m|a_premise": {}, "m|atomic_raw": {}}
    return A.validity(B, Cres, simple, {"m": g6}, g9)["m"]


def test_validity_reasons():
    ok = {"strict_json_parse": 0.95, "minimal_parse": 1.0, "strict_supported": True, "minimal_supported": True}
    bad = {"strict_json_parse": 0.0, "minimal_parse": 0.2, "strict_supported": False, "minimal_supported": False}
    unmeasured = {"strict_json_parse": None, "minimal_parse": None, "strict_supported": False,
                  "minimal_supported": False}
    assert _validity(ok, "pass:validated")["B_missing"] == {"status": "TESTS", "reason": None}
    assert _validity(ok, "inconclusive:exploratory")["B_missing"]["reason"] == "exploratory"
    assert _validity(ok, "fail:noise_dominated")["B_missing"] == {"status": "DOES_NOT_TEST",
                                                                  "reason": "noise_dominated"}
    assert _validity(ok, "fail:no_headroom")["B_missing"]["reason"] == "no_signal"
    assert _validity(ok, "pass:validated", collapsed=True)["B_missing"]["reason"] == "collapsed"
    assert _validity(bad)["C_grounded"] == {"status": "DOES_NOT_TEST", "reason": "interface_invalid"}
    # sanity not run is "unmeasured", never "interface_invalid"
    assert _validity(unmeasured)["C_grounded"]["status"] == "TESTS"


def test_c_depth_keys_are_integral_strings():
    """A trial frame that mixes B rows (no depth) with C rows makes pandas store depth as float; strata must still
    key "4" (G10 reads by_depth["4"])."""
    # built like analysis.load(): one frame from a list of row dicts (ints and None -> float64)
    T = pd.DataFrame(_c_frame(lambda m, g, gold: gold).to_dict("records") +
                     _b_rows("m", "b_missing_raw", {"K": {"f": 0.1}}))
    assert T["c_depth"].dtype.kind == "f"
    r = A.c_analysis(T, THR)["cells"]["m|c_raw"]
    assert set(r["by_depth"]) == {"1", "2", "3", "4"} and set(r["accept_share_by_depth"]) == {"1", "2", "3", "4"}
