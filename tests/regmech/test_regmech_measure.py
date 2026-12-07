"""RegMech measurement (T-MEAS-01..07, 09, 10) on hand-built counts, plus T-DATA-06 and the affine audit."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from dnaharness.bm.regmech import normalization as N
from dnaharness.bm.regmech import targets as TG
from dnaharness.bm.regmech import uncertainty as U


def _agg(R: dict, D: dict) -> pd.DataFrame:
    """R: construct -> {column -> count} over RNA_COLS (missing = 0); D: construct -> plasmid count."""
    rows = []
    for cid in D:
        r = {"construct_id": cid, "n_bc_total": 3, "n_bc_kept": 3, "D": float(D[cid])}
        for c in N.RNA_COLS:
            r[f"R_{c}"] = float(R.get(cid, {}).get(c, 0.0))
        rows.append(r)
    return pd.DataFrame(rows)


TOT = {**{c: 1000.0 for c in N.RNA_COLS}, "plasmid": 2000.0}


# ---------------------------------------------------------------------------------------------- T-MEAS-01/02

def test_log_ratio_matches_hand_calculation():
    agg = _agg({"s": {c: 10.0 for c in N.RNA_COLS}}, {"s": 20})
    t = N.log_ratio_table(agg, TOT, N.NormConfig())
    row = t[(t["construct_id"] == "s") & (t["day"] == 0)].iloc[0]
    hand = np.log2(10.5 / 1000.0) - np.log2(20.5 / 2000.0)       # pseudocount once per pooled construct
    assert row["y_b1"] == pytest.approx(hand, abs=1e-12) and row["y"] == pytest.approx(hand, abs=1e-12)
    assert N.y_value(10, 20, 1000, 2000) == pytest.approx(hand, abs=1e-12)
    assert row["d"] == pytest.approx(np.log2(20.5))               # DNA term stored separately


def test_day_value_is_mean_of_replicate_log_ratios():
    R = {"s": {"d0_b1": 10.0, "d0_b2": 70.0, "d0_b3": 10.0, "d0_b4": 70.0}}
    t = N.log_ratio_table(_agg(R, {"s": 20}), TOT, N.NormConfig())
    y = t[(t["construct_id"] == "s") & (t["day"] == 0)].iloc[0]["y"]
    per_rep = [N.y_value(r, 20, 1000, 2000) for r in (10, 70, 10, 70)]
    assert y == pytest.approx(np.mean(per_rep), abs=1e-12)
    pooled = N.y_value(np.mean([10, 70, 10, 70]), 20, 1000, 2000)    # log of pooled counts: NOT the estimator
    assert abs(y - pooled) > 0.1


def test_replicate_subset_and_author_pipeline_id():
    R = {"s": {"d0_b1": 10.0, "d0_b2": 10.0, "d0_b3": 10.0, "d0_b4": 1000.0}}
    t = N.log_ratio_table(_agg(R, {"s": 20}), TOT, N.NormConfig(), reps_included={0: [1, 2, 3], 3: [1, 2, 3, 4],
                                                                                   6: [1, 2, 3, 4]})
    r0 = t[(t["construct_id"] == "s") & (t["day"] == 0)].iloc[0]
    assert r0["y"] == pytest.approx(N.y_value(10, 20, 1000, 2000)) and r0["reps_included"] == "b1,b2,b3"
    with pytest.raises(ValueError):                                  # T-MEAS-03: IDs never mix
        N.NormConfig(normalization_id="author_reproduction")


# ---------------------------------------------------------------------------------------------- T-MEAS-04

def test_barcode_bootstrap_reuses_one_dna_draw():
    """RNA == DNA on every barcode and column: with the shared draw every construct's y is exactly 0 in every
    resample (so epsilon is exactly 0); an independent DNA draw would make it vary."""
    rng = np.random.default_rng(3)
    n_cons, max_bc = 4, 6
    dna = rng.integers(5, 200, size=(n_cons, max_bc)).astype(float)
    counts = np.repeat(dna[:, :, None], 13, axis=2)
    mask = np.ones((n_cons, max_bc), bool)
    mask[1, 4:] = False                                              # unequal K_s
    eps = U.barcode_joint_boot(counts, mask, np.array([[0, 1, 2, 3]]), n_boot=200, seed=1)
    assert eps.shape == (200, 1, 3) and np.abs(eps).max() < 1e-12


# ---------------------------------------------------------------------------------------------- T-MEAS-05

def test_crossday_contrast_cancels_dna():
    R = {s: {c: float(10 * (i + 1) + 7 * j) for j, c in enumerate(N.RNA_COLS)} for i, s in enumerate("abcd")}
    t1 = N.log_ratio_table(_agg(R, {"a": 50, "b": 80, "c": 120, "d": 300}), TOT, N.NormConfig())
    t2 = N.log_ratio_table(_agg(R, {"a": 900, "b": 15, "c": 60, "d": 33}), TOT, N.NormConfig())

    def eps(t, day):
        y = t[t["day"] == day].set_index("construct_id")["y"]
        return TG.epsilon(y["a"], y["b"], y["c"], y["d"])
    d1 = TG.delta_epsilon(eps(t1, 0), eps(t1, 6))
    d2 = TG.delta_epsilon(eps(t2, 0), eps(t2, 6))
    assert d1 == pytest.approx(d2, abs=1e-12)                       # DNA changed, cross-day contrast did not
    assert eps(t1, 0) != pytest.approx(eps(t2, 0))                  # ...but within-day epsilon does depend on d
    # unpaired cross-day estimator works on RNA-term contrasts only
    p, se = U.crossday_unpaired([0.1, 0.3, 0.2, 0.2], [0.5, 0.7, 0.6, 0.6])
    assert p == pytest.approx(0.4) and se > 0


# ---------------------------------------------------------------------------------------------- T-MEAS-06/10

def test_interval_classes_and_continuous_only_release():
    with pytest.raises(ValueError):
        TG.classify_interval(0.1, 0.2, None)                         # equivalence margin null -> no classes
    assert TG.classify_interval(0.2, 0.5, 0.1) == "positive"
    assert TG.classify_interval(-0.5, -0.2, 0.1) == "negative"
    assert TG.classify_interval(-0.05, 0.05, 0.1) == "equivalent_to_null"
    assert TG.classify_interval(-0.1, 0.1, 0.1) == "equivalent_to_null"   # boundary is inside the margin
    assert TG.classify_interval(0.1, 0.3, 0.1) == "unresolved"            # lower == delta is not > delta
    assert TG.classify_interval(-0.3, 0.3, 0.1) == "unresolved"
    with pytest.raises(ValueError):
        TG.classify_interval(0.3, 0.1, 0.1)


# ---------------------------------------------------------------------------------------------- T-MEAS-07

def test_zero_rna_with_adequate_dna_is_valid_inactive():
    t = N.log_ratio_table(_agg({}, {"s": 500}), TOT, N.NormConfig())
    r = t[(t["construct_id"] == "s") & (t["day"] == 3)].iloc[0]
    assert np.isfinite(r["y"]) and r["rna_zero_reps"] == 4
    assert r["y"] == pytest.approx(N.y_value(0, 500, 1000, 2000))


# ---------------------------------------------------------------------------------------------- T-MEAS-09

def test_covariance_propagation_matches_direct_calculation():
    rng = np.random.default_rng(7)
    y_reps = {d: rng.normal(size=(4, 4)) for d in (0, 3, 6)}
    var_d = np.array([0.01, 0.02, 0.03, 0.04])
    sig = U.family_covariance(y_reps, var_d)
    c_eps = U.contrast_vector("epsilon", 1)
    direct = float(U.EPS_COEF @ (np.cov(y_reps[3], ddof=1) / 4) @ U.EPS_COEF) + var_d.sum()   # (+-1)^2 var_d
    assert U.propagate(c_eps, sig) == pytest.approx(direct, rel=1e-12)
    # cross-day delta epsilon: the shared DNA variance cancels exactly; unpaired RNA blocks add
    c_de = U.contrast_vector("delta_epsilon", 0, other_day_index=2)
    sig_c = U.family_covariance(y_reps, var_d, unconditional=False)
    assert U.propagate(c_de, sig) == pytest.approx(U.propagate(c_de, sig_c), rel=1e-12)
    want = sum(float(U.EPS_COEF @ (np.cov(y_reps[d], ddof=1) / 4) @ U.EPS_COEF) for d in (0, 6))
    assert U.propagate(c_de, sig) == pytest.approx(want, rel=1e-12)


# ---------------------------------------------------------------------------------------------- T-DATA-06

def test_factorial_audit_hand_quartets():
    s00 = "AAAACCCCGGGGTTTT"
    s10 = "TTAACCCCGGGGTTTT"           # D_A = {0, 1}
    s01 = "AAAACCCCGGGGTTAA"           # D_B = {14, 15}
    s11 = "TTAACCCCGGGGTTAA"
    st, why, diffs = TG.factorial_audit(s00, s10, s01, s11)
    assert st == "strict_nucleotide_factorial" and not why and diffs["D_A"] == [0, 1]
    st, why, _ = TG.factorial_audit(s00, s10, s01, "TTAACCCCGGCGTTAA")      # double scramble changed elsewhere
    assert st == "motif_state_panel_only" and "S11_changes_outside_D_A_union_D_B" in why
    st, why, _ = TG.factorial_audit(s00, s10, s01, "TAAACCCCGGGGTTAA")      # double differs from S10 on D_A
    assert "S11_differs_from_S10_on_D_A" in why
    assert TG.factorial_audit(s00, s10, s01, s11[:-1])[0] == "invalid_mapping"
    assert TG.factorial_audit(s00, s10, "", s11)[0] == "incomplete"


def test_affine_audit_b_hidden_a_visible():
    # one day, 4 primitives (y00, y10, y01, y11): B_missing shows the three non-double states only
    rows = TG.b_missing_visible_rows(1)
    assert not TG.affine_reconstructable(rows, [0, 0, 0, 1])             # y11 hidden
    assert not TG.affine_reconstructable(rows, [1, -1, -1, 1])           # epsilon hidden
    assert TG.affine_reconstructable(rows, [-1, 1, 1, 0])                # additive forecast is visible
    full = rows + [[0, 0, 0, 1]]
    assert TG.affine_reconstructable(full, [1, -1, -1, 1])               # A: every state shown
