"""Family D's pre-registered gate and its step-0 feasibility check.

The test that matters most is `test_cluster_concentration_fails_the_family_T_shape`: family T's
design died because matched pairs yielded 68 items over ONE domain, and every item-count threshold it
carried would have passed that. `max_cluster_share` is the threshold written to catch it, so it needs
a test that the condition actually fires on the shape that killed T.

Hermetic throughout: synthetic triples, no disk, no network. `tests/conftest.py` points DNAH_ROOT at
a temp dir, so nothing here may read the real corpus.
"""
import math

import pytest

from dnaharness.bm.families.addcomp import common as G
from dnaharness.bm.families.addcomp import step0 as S0


def triple(domain="D1", pos_a=10, pos_b=30, ddg_d=2.0, add=2.0, err=0.1, *,
           designed=False, unsaturated=True, resolvable=True, dom_len=60):
    """One triple with every field `step0` reads. `add` is the law's prediction, `ddg_d` the measurement."""
    return {"domain": domain, "designed": designed, "dom_len": dom_len,
            "mut": f"A{pos_a}G:A{pos_b}G", "sub_a": f"A{pos_a}G", "sub_b": f"A{pos_b}G",
            "pos_a": pos_a, "pos_b": pos_b, "wt_a": "V", "mt_a": "A", "wt_b": "V", "mt_b": "A",
            "seq_sep": abs(pos_b - pos_a), "d3": 6.0, "burial_a": 20, "burial_b": 20,
            "ddg_a": add / 2, "ddg_b": add / 2, "ddg_d": ddg_d, "add": add,
            "coup": ddg_d - add, "err": err, "g_wt": 5.0, "g_d": 5.0 - ddg_d,
            "headroom": 2.0, "unsaturated": unsaturated, "resolvable": resolvable}


SPLIT = {"train_clusters": ["T1"], "eval_clusters": ["E1", "E2"],
         "member_to_cluster": {"TrainDom": "T1", "EvalDom": "E1", "EvalDom2": "E2",
                               "SatDom": "E1", "Designed": "Designed"}}


# ---- the pools -----------------------------------------------------------------------------------

def test_pools_are_disjoint_and_route_by_design_not_by_cluster():
    """A designed domain goes to the de novo arm whatever cluster it lands in, so no item is credited
    to a natural-homology cluster and no item appears in two arms."""
    ts = [triple("TrainDom"), triple("EvalDom"), triple("SatDom", unsaturated=False),
          triple("Designed", designed=True),
          triple("Designed", designed=True, unsaturated=False)]
    p = S0.pools(ts, SPLIT)
    assert len(p["pairs-id"]) == 1 and len(p["pairs-ood"]) == 1
    assert len(p["pairs-saturated"]) == 1
    assert len(p["pairs-denovo"]) == 2, "a designed domain routes to denovo even when saturated"
    seen = [id(t) for v in p.values() for t in v]
    assert len(seen) == len(set(seen)), "arms must be disjoint"


def test_unresolvable_triples_are_dropped():
    assert sum(len(v) for v in S0.pools([triple("EvalDom", resolvable=False)], SPLIT).values()) == 0


def test_saturated_arm_takes_eval_clusters_only():
    """A saturated double on a TRAIN cluster is not an eval item; it would make the arm's held-out
    claim false."""
    p = S0.pools([triple("TrainDom", unsaturated=False)], SPLIT)
    assert sum(len(v) for v in p.values()) == 0


# ---- the matched-pair sampler --------------------------------------------------------------------

def test_match_enforces_the_resolvable_gold_margin():
    """Two doubles whose measured difference is inside the propagated error carry no usable gold."""
    pool = [triple("D", pos_a=1, ddg_d=2.00, err=0.5), triple("D", pos_a=2, ddg_d=2.01, err=0.5)]
    assert S0.match(pool) == []
    far = [triple("D", pos_a=1, ddg_d=1.0, err=0.1), triple("D", pos_a=2, ddg_d=4.0, err=0.1)]
    assert len(S0.match(far)) == 1


def test_match_never_pairs_across_domains():
    pool = [triple("D1", ddg_d=1.0), triple("D2", ddg_d=5.0)]
    assert S0.match(pool) == [], "a cross-domain pair would not share a sequence, so the item changes"


def test_match_respects_max_uses():
    pool = [triple("D", pos_a=i, ddg_d=float(i)) for i in range(1, 9)]
    items = S0.match(pool, max_uses=1)
    used = [id(it[s]) for it in items for s in ("a", "b")]
    assert len(used) == len(set(used)), "max_uses=1 must give each double at most one appearance"


def test_match_balances_the_gold_position():
    """Alternating assignment is exact up to the parity of the item count, so the guarantee to pin is
    that the two positions differ by at most one item -- not a tolerance that silently passes a
    sampler which is merely close."""
    pool = [triple("D", pos_a=i, ddg_d=float(i)) for i in range(1, 21)]
    items = S0.match(pool)
    first = sum(it["gold_first"] for it in items)
    assert abs(first - (len(items) - first)) <= 1
    assert abs(first / len(items) - 0.5) <= 1 / len(items)


def test_match_caps_without_changing_the_balance():
    pool = [triple("D", pos_a=i, ddg_d=float(i)) for i in range(1, 41)]
    items = S0.match(pool, cap=10)
    assert len(items) == 10
    assert abs(sum(it["gold_first"] for it in items) / 10 - 0.5) <= G.GATE["balance_tol"]


# ---- strategies ----------------------------------------------------------------------------------

def test_equal_k_is_a_tie_on_every_item():
    """Both candidates carry k=2 by construction. mutcomp's count_rule_acc has the same job: prove
    the claim about our own code rather than assert it."""
    items = S0.match([triple("D", pos_a=i, ddg_d=float(i)) for i in range(1, 11)])
    assert S0._acc(items, S0.STRATEGIES["more_substitutions"]) == pytest.approx(0.5)


def test_additive_oracle_is_perfect_when_the_law_holds_and_chance_when_it_is_shuffled():
    """`add` ordering matches `ddg_d` ordering -> 1.0. Invert `add` -> 0.0, which is the same
    information and proves the metric reads the law rather than the measurement."""
    agree = [triple("D", pos_a=i, ddg_d=float(i), add=float(i)) for i in range(1, 11)]
    assert S0._acc(S0.match(agree), S0.STRATEGIES["additive_oracle"]) == pytest.approx(1.0)
    # A fresh pool, not an in-place negation: `match` holds references to the pool's triples and a
    # triple may serve two items, so mutating through an item would negate some of them twice.
    oppose = [triple("D", pos_a=i, ddg_d=float(i), add=-float(i)) for i in range(1, 11)]
    assert S0._acc(S0.match(oppose), S0.STRATEGIES["additive_oracle"]) == pytest.approx(0.0)


def test_acc_scores_a_tie_as_half_not_zero():
    """A strategy that cannot choose scores chance, matching the suite's unmapped=0.5 convention. The
    other convention would report an abstaining shortcut as sub-chance and hide it."""
    items = S0.match([triple("D", pos_a=1, ddg_d=1.0), triple("D", pos_a=2, ddg_d=5.0)])
    assert S0._acc(items, lambda it: None) == pytest.approx(0.5)


def test_hydropathy_rule_uses_the_substitution_not_the_position():
    a = triple("D", pos_a=1, ddg_d=5.0)
    b = triple("D", pos_a=2, ddg_d=1.0)
    a["wt_a"] = a["wt_b"] = "I"      # I -> A loses more hydropathy than V -> A
    assert S0._hydropathy_loss(a) > S0._hydropathy_loss(b)
    assert S0._larger({"a": a, "b": b}, S0._hydropathy_loss) == "a"


# ---- the conditions ------------------------------------------------------------------------------

def _c(rec):
    """{label: passed} for a condition report, which `conditions` returns as (label, ok, detail)."""
    return {label: ok for label, ok, _ in S0.conditions(rec)}


def _rec(**over):
    base = {"split": "pairs-ood", "items": 2000, "domains": 40, "clusters": 20,
            "max_cluster_share": 0.10, "top_cluster": "E1", "median_items_per_domain": 40,
            "additive_oracle": 0.85, "deviation_share": 0.15, "gold_at_pos0": 0.5,
            "more_substitutions": 0.5, "max_signrule": 0.55,
            "larger_single": 0.70, "comp_margin": 0.15}
    base.update({k: 0.5 for k in S0.SIGN_RULES})
    base.update(over)
    return base


def test_a_healthy_split_passes_every_condition():
    assert all(_c(_rec()).values())


def test_cluster_concentration_fails_the_family_T_shape():
    """THE guard. 68 items over one domain: the item count is small but the fatal property is that one
    cluster supplies everything. Both conditions must fire, and concentration must fire even when the
    item count is healthy -- that is the case family T's thresholds could not see."""
    t_shape = _c(_rec(items=68, domains=1, clusters=1, max_cluster_share=1.0))
    assert t_shape["usable items"] is False
    assert t_shape["cluster concentration"] is False
    big_but_concentrated = _c(_rec(items=5000, domains=30, clusters=12,
                                                   max_cluster_share=0.60))
    assert big_but_concentrated["usable items"] is True
    assert big_but_concentrated["cluster concentration"] is False, \
        "a large split fed by one cluster is the failure the raw count cannot show"


def test_a_law_that_does_not_answer_the_item_fails():
    """Requirement 2 is falsifiable: if summing the TRUE singles cannot order the pair, additivity is
    not the operative rule and there is nothing to compose."""
    assert _c(_rec(additive_oracle=0.55, deviation_share=0.45))[
        "law answers the item"] is False


def test_a_law_that_never_deviates_fails_too():
    """Requirement 2's other edge. An oracle at 1.000 means additivity is exact on every item, so the
    deviation -- the biology -- is not a measurable phenomenon and only the composition is tested."""
    assert _c(_rec(additive_oracle=1.0, deviation_share=0.0))[
        "deviation is measurable"] is False


def test_an_unfitted_sign_rule_above_the_bar_fails():
    """Family T's Finding 1: 'is the double less destabilising than the sum?' is answered by one word
    in 87-96% of triples. A sign rule near that would mean the item form is hackable."""
    assert _c(_rec(max_signrule=0.90))["no unfitted sign rule"] is False


def test_conditions_read_thresholds_from_the_config_not_from_literals():
    """The gate's value is that nothing is rewritten, so the conditions must move when STEP0 moves."""
    strict = dict(G.STEP0)
    try:
        G.STEP0["min_clusters"] = 999
        assert _c(_rec())["held-out clusters"] is False
    finally:
        G.STEP0.clear()
        G.STEP0.update(strict)
    assert _c(_rec())["held-out clusters"] is True


# ---- the gate's own shape ------------------------------------------------------------------------

def test_every_registered_threshold_is_a_number_and_in_range():
    for name, v in list(G.GATE.items()) + list(G.STEP0.items()):
        assert isinstance(v, (int, float)) and not isinstance(v, bool), name
        assert not math.isnan(float(v)), name
        counts = ("n_min", "min_items", "min_clusters", "min_domains", "min_clusters_denovo")
        if name not in counts and name.endswith(("_min", "_max", "_share", "_tol")):
            assert 0.0 <= float(v) <= 1.0, f"{name}={v} should be a rate"
        if name in counts:
            assert float(v).is_integer() and v > 0, f"{name}={v} should be a positive count"


def test_the_three_requirements_each_have_a_registered_threshold():
    """The family exists to answer three stated requirements; each must be a number, not a hope."""
    assert "atom_probe_min" in G.GATE and "no_bio_max" in G.GATE          # biological signal
    assert "additive_oracle_min" in G.GATE                                # composition is science
    assert "harness_premium_min" in G.GATE                                # OOD via harnessing


def test_harness_premium_follows_family_A_rather_than_family_T():
    """T required S <= W + 0.03, which section 13 showed is unsatisfiable for a law whose premise is
    geometry. A replaced it with a resolvable window of 0.05. This family must use A's bar."""
    assert G.GATE["harness_premium_min"] == 0.05
    assert "statistics_floor" not in G.GATE


def test_describe_and_conditions_agree_on_the_gate_split_name():
    assert G.GATE_SPLIT in G.EVAL_SPLITS
    assert set(G.MAX_ITEMS) >= set(G.EVAL_SPLITS)


def test_exit_codes_match_the_house_convention():
    """`bm.gate` exits 0 GO / 2 NO-GO / 3 INCONCLUSIVE and shell chains depend on it."""
    assert G.EXIT == {"GO": 0, "NO-GO": 2, "INCONCLUSIVE": 3}
    assert set(G.VERDICTS) == set(G.EXIT)


# ---- `pairs-comp`, the composition-decisive split ------------------------------------------------
# Added with the split itself. The degeneracy it fixes was missed by the original step 0: on the full
# `pairs-ood` split, reading only the LARGER of a candidate's two singles -- no composition at all --
# scores 0.765 against the law's 0.823, so most items never required composing.

def _pair(ddg_a, ddg_b, ddg_d, **over):
    """A double whose two singles are set independently of its measured total."""
    t = triple(add=ddg_a + ddg_b, ddg_d=ddg_d, **over)
    t["ddg_a"], t["ddg_b"] = ddg_a, ddg_b
    t["add"] = ddg_a + ddg_b
    return t


def test_composition_decisive_keeps_only_the_disagreements():
    """A: singles (3, 0) -> sum 3, max 3.  B: singles (2, 2) -> sum 4, max 2.
    The sum rule prefers B, the larger-single rule prefers A, so the item is decisive."""
    decisive = {"domain": "D", "a": _pair(3.0, 0.0, 1.0), "b": _pair(2.0, 2.0, 9.0),
                "gold_first": True}
    # Both rules prefer B here, so it is not decisive.
    agreeing = {"domain": "D", "a": _pair(1.0, 1.0, 1.0), "b": _pair(5.0, 5.0, 9.0),
                "gold_first": True}
    assert S0.composition_decisive([decisive, agreeing]) == [decisive]


def test_the_filter_reads_the_singles_and_never_the_gold():
    """THE guard on the selection's validity. Selecting on the gold double would filter items by
    whether a route answers them, which would make every accuracy on this split circular."""
    items = [{"domain": "D", "a": _pair(3.0, 0.0, 1.0), "b": _pair(2.0, 2.0, 9.0),
              "gold_first": True}]
    before = len(S0.composition_decisive(items))
    for side in ("a", "b"):                      # invert the measurement, keep the atoms
        items[0][side]["ddg_d"] = -items[0][side]["ddg_d"]
    assert len(S0.composition_decisive(items)) == before


def test_items_for_caps_after_filtering_not_before():
    """Capping the base arm first would shrink the derived split by whatever fraction the filter
    keeps, making its item count an artefact of the base's cap rather than of the data."""
    pool = {"pairs-ood": [_pair(float(i), 0.0, float(i), pos_a=i) for i in range(1, 41)]
            + [_pair(1.0, 1.0, float(50 + i), pos_a=i, pos_b=i + 20) for i in range(1, 41)]}
    big = S0.items_for("pairs-ood", pool, cap=10)
    assert len(big) == 10
    derived = S0.items_for("pairs-comp", pool, cap=10)
    assert all(S0.composition_decisive([it]) for it in derived)
    assert len(S0.items_for("pairs-comp", pool, cap=None)) >= len(derived)


def test_items_for_rebalances_the_gold_position_after_filtering():
    """The base arm's alternation does not survive an arbitrary subset, so the derived split must
    re-balance or its `gold_at_pos0` check becomes meaningless."""
    pool = {"pairs-ood": [_pair(float(i), 0.0, float(i), pos_a=i) for i in range(1, 31)]
            + [_pair(1.0, 1.0, float(40 + i), pos_a=i, pos_b=i + 20) for i in range(1, 31)]}
    out = S0.items_for("pairs-comp", pool)
    if out:
        first = sum(it["gold_first"] for it in out)
        assert abs(first - (len(out) - first)) <= 1


def test_the_one_atom_route_is_not_counted_as_a_sign_rule():
    """`larger_single` uses the MEASURED singles, so it is a legitimate route rather than a leak. In
    `max_signrule` it would read 0.765 on the full split and fail the 0.60 shortcut bar, conflating
    'a shortcut leaks' with 'the split does not need composition' -- two different verdicts."""
    assert "larger_single" in S0.STRATEGIES
    assert "larger_single" not in S0.SIGN_RULES


def test_derived_splits_swap_the_oracle_check_for_the_margin_check():
    """On a subset selected so a non-compositional route fails, the law's ABSOLUTE accuracy drops
    mechanically; the quantity that matters is its margin over that route."""
    assert "min_oracle" in S0.thresholds_for("pairs-ood")
    assert "min_oracle" not in S0.thresholds_for("pairs-comp")
    assert "min_comp_margin" in S0.thresholds_for("pairs-comp")
    labels = [l for l, _, _ in S0.conditions(_rec(split="pairs-comp", comp_margin=0.30,
                                                  larger_single=0.37))]
    assert "composition is necessary" in labels and "law answers the item" not in labels


def test_the_registered_oracle_bar_is_not_quietly_relaxed():
    """`pairs-comp`'s oracle (0.667) fails the registered 0.70. The threshold must stay where it was
    registered; the split earns its place on a different metric or not at all."""
    assert G.STEP0["min_oracle"] == 0.70
    assert G.STEP0_COMP["min_comp_margin"] == 0.15


def test_full_split_conditions_still_require_the_oracle():
    assert _c(_rec(comp_margin=0.05, larger_single=0.77))["law answers the item"] is True
    assert _c(_rec(additive_oracle=0.60, deviation_share=0.40,
                   comp_margin=0.05, larger_single=0.55))["law answers the item"] is False
