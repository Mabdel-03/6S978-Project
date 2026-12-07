"""P06 contrast intervals: components equal the P03 intervals of each arm on the same panel (same Philox keys);
a pure baseline-expression difference with identical responses is invariant, never 'changing'; a non-significant
contrast is unresolved, not invariant."""

from __future__ import annotations

import numpy as np

from perturb_eval.data.contrast import ArmInput, contrast_intervals, contrast_rows
from perturb_eval.data.effects import ControlDraws, LabelPolicy, panel_intervals

POL = LabelPolicy(bootstrap_draws=400)


def _ctx(rng, base, n=600, src="S", ctx="A"):
    z0 = np.log1p(rng.poisson(base, (n, len(base))).astype(np.float32))
    return ControlDraws.build(z0, POL, src, ctx)


def test_components_match_p03_and_baseline_shift_is_invariant():
    rng = np.random.default_rng(3)
    base_a = np.array([5.0, 8.0, 12.0, 20.0, 6.0])
    base_b = base_a * np.array([3.0, 0.5, 1.0, 2.0, 1.0])  # big baseline differences between contexts
    ca, cb = _ctx(rng, base_a, ctx="A"), _ctx(rng, base_b, ctx="B")
    # identical relative response in both: gene 2 down 4x, others unchanged
    fa = base_a * np.array([1, 1, 0.25, 1, 1])
    fb = base_b * np.array([1, 1, 0.25, 1, 1])
    za = np.log1p(rng.poisson(fa, (2000, 5)).astype(np.float32))
    zb = np.log1p(rng.poisson(fb, (2000, 5)).astype(np.float32))
    panel = [0, 1, 3, 4]
    res = contrast_intervals(ArmInput(za, ca, "x", panel), ArmInput(zb, cb, "y", panel), POL)
    p3 = panel_intervals(za, ca, panel, POL, "x")
    np.testing.assert_allclose(res.lower_a, p3.lower)
    np.testing.assert_allclose(res.upper_a, p3.upper)
    rows = contrast_rows(res, ["g0", "g1", "g3", "g4"], POL)
    assert {r["label_c015"] for r in rows} == {"equivalent_mean"}  # baseline shift alone is not a response change


def test_changing_and_unresolved_contrasts():
    rng = np.random.default_rng(4)
    base = np.array([10.0, 10.0, 10.0])
    ca, cb = _ctx(rng, base, ctx="A"), _ctx(rng, base, ctx="B")
    za = np.log1p(rng.poisson(base * np.array([0.3, 1, 1]), (1500, 3)).astype(np.float32))
    zb = np.log1p(rng.poisson(base * np.array([1.0, 1, 1]), (1500, 3)).astype(np.float32))
    res = contrast_intervals(ArmInput(za, ca, "a", [0, 1]), ArmInput(zb, cb, "b", [0, 1]), POL)
    rows = contrast_rows(res, ["g0", "g1"], POL)
    assert rows[0]["label_a"] == "down" and rows[0]["label_c015"] == "up"  # knockdown effect lost in B
    zs = np.log1p(rng.poisson(base, (8, 3)).astype(np.float32))  # tiny arms: wide intervals
    res2 = contrast_intervals(ArmInput(zs, ca, "s1", [1]), ArmInput(zs[::-1].copy(), cb, "s2", [1]), POL)
    assert contrast_rows(res2, ["g1"], POL)[0]["label_c015"] == "unresolved"


def test_pair_orientation_and_matching():
    import pandas as pd

    from perturb_eval.data.contrast import matched_pairs, orientation

    assert orientation("test", "test") == ("both_hidden", False)
    assert orientation("dev", "test") is None  # mixed held-out partitions are not an item
    assert orientation("train", "test") == ("source_supported", False)
    assert orientation("dev", "train") == ("source_supported", True)  # contrast oriented train -> held out
    assert orientation("train", "train") is None and orientation(None, "test") is None
    pa = pd.DataFrame({"condition_id": ["a1", "a2", "a3"], "intervention_key": ["crispri:HGNC:1", "crispri:HGNC:2",
                                                                                 "crispri:HGNC:1+crispri:HGNC:3"],
                       "compound_id": [None] * 3, "dose_value": [None] * 3})
    pb = pd.DataFrame({"condition_id": ["b1", "b2"], "intervention_key": ["crispri:HGNC:2", "crispri:HGNC:1+crispri:HGNC:3"],
                       "compound_id": [None] * 2, "dose_value": [None] * 2})
    m = matched_pairs(pa, pb, "target")
    assert [(x.condition_id, y.condition_id) for x, y in m] == [("a2", "b1")]  # combinations never paired
    ca = pd.DataFrame({"condition_id": ["c1", "c2"], "intervention_key": ["chem:x", "chem:x"],
                       "compound_id": ["CHEM:x", "CHEM:x"], "dose_value": [10.0, 100.0]})
    cb = pd.DataFrame({"condition_id": ["d1"], "intervention_key": ["chem:x"], "compound_id": ["CHEM:x"],
                       "dose_value": [100.0000001]})
    assert [(x.condition_id, y.condition_id) for x, y in matched_pairs(ca, cb, "compound_dose")] == [("c2", "d1")]
