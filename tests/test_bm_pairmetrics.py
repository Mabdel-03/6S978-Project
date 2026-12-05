"""`dnaharness.bm.pairmetrics`: the quantities configs/bm_gate.yaml decides on.

Each test here fixes a number that a gate threshold is compared against, so a silent change in one
of these functions would move a GO/NO-GO verdict without changing any threshold. Where a value is
hand-computable it is written out rather than captured from a run.
"""
from __future__ import annotations

import numpy as np
import pytest

from dnaharness.bm import pairmetrics as M

# ------------------------------------------------------------------------------ pair differences


def test_pair_difference_is_antisymmetric():
    a, b = np.array([[1.0, 2.0], [3.0, 4.0]]), np.array([[0.5, 0.0], [1.0, 1.0]])
    assert np.allclose(M.pair_difference(a, b), -M.pair_difference(b, a))


def test_pair_difference_rejects_mismatched_shapes():
    with pytest.raises(ValueError, match="shapes differ"):
        M.pair_difference(np.zeros((3, 2)), np.zeros((3, 4)))


def test_identical_candidates_give_the_zero_vector():
    a = np.random.default_rng(0).normal(size=(8, 3))
    assert np.allclose(M.pair_difference(a, a), 0.0)


# ------------------------------------------------------------------------------- the pairwise probe

def _separable(n=200, d=4, seed=0):
    """A bio channel that carries the answer, a text channel that does not."""
    rng = np.random.default_rng(seed)
    y = np.tile([1, 0], n // 2)
    gap = np.where(y == 1, 1.0, -1.0)[:, None]
    Fa = rng.normal(size=(n, d)) + gap            # slot 0 is "stronger" exactly when it wins
    Fb = rng.normal(size=(n, d))
    Ta = Tb = rng.normal(size=(n, 2))             # same text both sides -> difference is zero
    return Fa, Fb, Ta, Tb, y, np.arange(n) % 10


def test_pair_residual_finds_signal_in_the_bio_channel_and_none_in_the_text():
    pytest.importorskip("sklearn")          # the probe path lives in the analysis envs, not R/envs/main
    Fa, Fb, Ta, Tb, y, g = _separable()
    r = M.pair_residual(Fa, Fb, Ta, Tb, y, groups=g)
    assert r["bio"]["acc"] > 0.75
    assert 0.4 < r["text"]["acc"] < 0.6
    assert r["resid_acc"][0] > 0.15 and r["resid_acc"][1] > 0.0
    assert r["n"] == len(y) and r["slot0_win_rate"] == pytest.approx(0.5)


def test_pair_residual_flags_a_text_channel_that_is_constant_rather_than_uninformative():
    """A text arm that is accidentally empty scores 0.5 and looks like an honest baseline. The flag
    is what distinguishes 'the text carries nothing' from 'we forgot to build text features'."""
    pytest.importorskip("sklearn")
    Fa, Fb, Ta, Tb, y, g = _separable()
    assert M.pair_residual(Fa, Fb, Ta, Tb, y, groups=g)["text_constant"] is True
    rng = np.random.default_rng(1)
    r2 = M.pair_residual(Fa, Fb, rng.normal(size=(len(y), 2)), rng.normal(size=(len(y), 2)), y, groups=g)
    assert r2["text_constant"] is False and r2["n_text_features"] == 2


def test_pair_residual_refuses_an_unbalanced_label():
    """An 80/20 label makes a difference probe score 0.8 from the intercept alone, which would be
    reported as bio signal. The guard exists because that failure is invisible in the output."""
    Fa, Fb, Ta, Tb, _y, g = _separable()
    y = np.array([1] * 160 + [0] * 40)
    with pytest.raises(ValueError, match="positional prior"):
        M.pair_residual(Fa, Fb, Ta, Tb, y, groups=g)


def test_pair_residual_accepts_a_small_imbalance_within_tolerance():
    pytest.importorskip("sklearn")
    Fa, Fb, Ta, Tb, _y, g = _separable()
    y = np.array([1] * 104 + [0] * 96)
    assert M.pair_residual(Fa, Fb, Ta, Tb, y, groups=g, balance_tol=0.05)["n"] == 200


# ------------------------------------------------------------------- balanced cuts, chance by design


def test_balanced_cuts_split_into_exactly_equal_thirds():
    x = np.arange(300.0)
    labels = M.label_by_cuts(x, M.balanced_cuts(x, 3))
    assert sorted(np.bincount(labels).tolist()) == [100, 100, 100]


def test_balanced_cuts_make_chance_one_over_k():
    x = np.random.default_rng(0).normal(size=9000)
    for k in (2, 3, 4):
        bal = M.class_balance(M.label_by_cuts(x, M.balanced_cuts(x, k)), k)
        for v in bal.values():
            assert abs(v - 1 / k) < 0.01, (k, bal)


def test_balanced_cuts_reject_k_below_two():
    with pytest.raises(ValueError):
        M.balanced_cuts(np.arange(10.0), 1)


def test_balanced_cuts_ignore_nans():
    x = np.array([1.0, 2.0, np.nan, 3.0, 4.0, 5.0, 6.0])
    assert np.all(np.isfinite(M.balanced_cuts(x, 3)))


# --------------------------------------------------------------------------- A3: the additive null


def test_the_additive_null_is_exactly_one_third_when_labels_are_balanced():
    """`configs/bm_gate.yaml` gates `epi` on additive_max 0.40 against chance 1/3. That check only
    means something if the balancing really puts the additive answer at 1/3 -- here it is asserted,
    not assumed, because the additive model is this family's real adversary."""
    rng = np.random.default_rng(0)
    n = 900
    d1, d2 = rng.normal(size=n), rng.normal(size=n)
    dd = d1 + d2 + rng.normal(scale=0.5, size=n)          # genuine non-additivity, both signs
    out = M.epistasis_labels(d1, d2, dd)
    assert out["additive_acc"] == pytest.approx(1 / 3, abs=0.01)
    for v in out["balance"].values():
        assert abs(v - 1 / 3) < 0.01


def test_epistasis_delta_sign_convention_is_fitness_like():
    """delta < 0 means the double is MORE deleterious than the singles predict, so it must land in
    the first class. An inverted convention would relabel the whole family without failing anything."""
    d1 = np.array([-1.0] * 3)
    d2 = np.array([-1.0] * 3)
    dd = np.array([-5.0, -2.0, 0.5])                      # much worse / as predicted / much better
    out = M.epistasis_labels(d1, d2, dd)
    assert np.allclose(out["delta"], [-3.0, 0.0, 2.5])
    assert out["label"].tolist() == [0, 1, 2]
    assert out["classes"] == ("more_deleterious", "as_predicted", "less_deleterious")


def test_epistasis_labels_are_cut_within_groups():
    """Assays have incommensurate units, so pooled cuts would put a whole low-variance assay in one
    class and make the additive null beat chance on it."""
    rng = np.random.default_rng(3)
    n = 600
    g = np.array(["loud"] * (n // 2) + ["quiet"] * (n // 2))
    d1, d2 = rng.normal(size=n), rng.normal(size=n)
    scale = np.where(g == "loud", 10.0, 0.01)
    dd = d1 + d2 + rng.normal(size=n) * scale
    per_group = M.epistasis_labels(d1, d2, dd, groups=g)
    pooled = M.epistasis_labels(d1, d2, dd)
    for u in ("loud", "quiet"):
        bal = M.class_balance(per_group["label"][g == u], 3)
        assert max(abs(v - 1 / 3) for v in bal.values()) < 0.05, (u, bal)
    quiet_pooled = M.class_balance(pooled["label"][g == "quiet"], 3)
    assert max(quiet_pooled.values()) > 0.5, "pooled cuts should collapse the quiet assay"


# ------------------------------------------------------------------------- within-group Spearman


def test_within_group_spearman_is_perfect_for_a_monotone_prediction():
    y = np.tile(np.arange(10.0), 3)
    g = np.repeat(["a", "b", "c"], 10)
    out = M.within_group_spearman(y, y * 2 + 1, g)
    assert out["rho_mean"] == pytest.approx(1.0) and out["n_groups"] == 3


def test_within_group_spearman_averages_over_groups_not_items():
    """A pooled correlation would be dominated by the big group; the published numbers are per-assay."""
    y_small, g_small = np.arange(10.0), ["small"] * 10
    y_big = np.arange(1000.0)
    y = np.concatenate([y_small, y_big])
    pred = np.concatenate([-y_small, y_big])              # small group perfectly anti-correlated
    g = np.array(g_small + ["big"] * 1000)
    out = M.within_group_spearman(y, pred, g)
    assert out["rho_mean"] == pytest.approx(0.0, abs=1e-9)
    assert set(out["per_group"]) == {"small", "big"}
    assert out["per_group"]["small"] == pytest.approx(-1.0)
    assert out["per_group"]["big"] == pytest.approx(1.0)


def test_within_group_spearman_drops_tiny_and_degenerate_groups():
    y = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0])
    g = np.array(["ok"] * 6 + ["flat"] * 6)
    out = M.within_group_spearman(y, y, g, min_n=5)
    assert out["n_groups"] == 1 and out["n_dropped"] == 1


def test_within_group_spearman_survives_having_no_usable_group():
    out = M.within_group_spearman([1.0, 2.0], [1.0, 2.0], ["a", "a"], min_n=5)
    assert out["n_groups"] == 0 and np.isnan(out["rho_mean"])


# -------------------------------------------------------------------- family B: oracle composition


def _and_rule(i, props):
    return bool(props[0] and not props[1])


def test_oracle_composition_is_exact_when_the_extractor_is_perfect():
    T = np.array([[True, False], [True, True], [False, False], [False, True]])
    out = M.oracle_composition(T.astype(float), _and_rule, T)
    assert out["ceiling"] == 1.0 and out["prop_acc"] == 1.0
    assert out["answer_rate"] == 0.25


def test_oracle_composition_degrades_with_extraction_error_not_with_the_rule():
    """The ceiling is 'perfect reasoner, imperfect extractor'. With one property flipped on half the
    items the rule is still applied exactly, so the loss is attributable to extraction alone."""
    T = np.tile(np.array([[True, False], [True, True]]), (50, 1))
    P = T.astype(float).copy()
    P[::2, 1] = 1.0 - P[::2, 1]                            # flip property 1 on half the items
    out = M.oracle_composition(P, _and_rule, T)
    assert out["ceiling"] == pytest.approx(0.5)
    assert out["per_prop_acc"] == [1.0, 0.5]


def test_oracle_composition_thresholds_probabilities():
    T = np.array([[True, False], [True, False]])
    assert M.oracle_composition(np.array([[0.49, 0.1], [0.51, 0.1]]), _and_rule, T)["ceiling"] == 0.5


def test_oracle_composition_rejects_a_shape_mismatch():
    with pytest.raises(ValueError, match="must match"):
        M.oracle_composition(np.zeros((3, 2)), _and_rule, np.zeros((3, 3), bool))


# ------------------------------------------------------------------------------- Bradley-Terry


def test_bradley_terry_recovers_a_hand_computable_ratio():
    """i beat j three times out of four, so the MM fixed point is p_i / p_j = 3 exactly."""
    p = M.bradley_terry(np.array([[0.0, 3.0], [1.0, 0.0]]))
    assert p[0] / p[1] == pytest.approx(3.0, rel=1e-6)
    assert p.sum() == pytest.approx(1.0)


def test_bradley_terry_is_uniform_on_a_perfect_tie():
    p = M.bradley_terry(np.array([[0.0, 5.0], [5.0, 0.0]]))
    assert p[0] == pytest.approx(p[1])


def test_bradley_terry_orders_a_transitive_chain():
    W = np.zeros((4, 4))
    for i in range(4):
        for j in range(i + 1, 4):
            W[i, j] = 9.0                                  # lower index always wins
            W[j, i] = 1.0
    p = M.bradley_terry(W)
    assert list(np.argsort(-p)) == [0, 1, 2, 3]


def test_bradley_terry_gives_unplayed_items_the_uniform_value():
    W = np.array([[0.0, 2.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
    p = M.bradley_terry(W)
    assert p[2] == pytest.approx(1 / 3, rel=0.5) and np.all(p > 0)


def test_bradley_terry_rejects_a_non_square_matrix():
    with pytest.raises(ValueError, match="square"):
        M.bradley_terry(np.zeros((2, 3)))


def test_bt_pair_accuracy_is_one_for_a_consistent_set():
    W = np.array([[0.0, 4.0], [0.0, 0.0]])
    p = M.bradley_terry(W)
    assert M.bt_pair_accuracy(p, [(0, 1)] * 4, [0, 0, 0, 0]) == 1.0


def test_bt_pair_accuracy_detects_an_intransitive_triple():
    """0>1, 1>2, 2>0 cannot be explained by one latent strength each: accuracy must fall below 1."""
    W = np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]])
    p = M.bradley_terry(W)
    acc = M.bt_pair_accuracy(p, [(0, 1), (1, 2), (2, 0)], [0, 1, 2])
    assert acc < 1.0
