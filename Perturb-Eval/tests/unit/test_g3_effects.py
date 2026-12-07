"""G3 effect engine on synthetic Poisson data: determinism, shared control, T-D05, NT-null calibration."""

from __future__ import annotations

import numpy as np
import pytest

from perturb_eval.data.effects import (ControlDraws, LabelPolicy, label_from_interval, nt_null_rate,
                                       panel_intervals)
from perturb_eval.data.normalize import log1p_tp10k

POL = LabelPolicy(bootstrap_draws=400)


def _cells(rng, n, mu):
    counts = rng.poisson(mu, size=(n, len(mu))).astype(np.float64)
    lib = counts.sum(1) + 2000  # unmeasured features contribute to the library
    return log1p_tp10k(counts, lib).astype(np.float32)


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(1)
    mu = rng.gamma(2.0, 2.0, size=60) + 0.2
    mu[:5] = 0.0  # undetected genes
    z0 = _cells(rng, 3000, mu)
    mu_p = mu.copy()
    mu_p[10] *= 3.0  # strong up
    mu_p[11] *= 0.2  # strong down
    zp = _cells(rng, 150, mu_p)
    return z0, zp


def test_deterministic_and_shared_control(data):
    z0, zp = data
    c1 = ControlDraws.build(z0, POL, "S", "K562")
    c2 = ControlDraws.build(z0, POL, "S", "K562")
    assert np.array_equal(c1.draws, c2.draws)  # byte-identical re-run
    r1 = panel_intervals(zp, c1, list(range(60)), POL, "armA")
    r2 = panel_intervals(zp, c2, list(range(60)), POL, "armA")
    assert np.array_equal(r1.lower, r2.lower) and r1.labels == r2.labels
    # the control draw does not depend on the panel: two panels see the same control means per draw
    assert np.array_equal(c1.draws[:, [10, 11]], c2.draws[:, [10, 11]])


def test_known_effects_and_ineligible(data):
    z0, zp = data
    ctrl = ControlDraws.build(z0, POL, "S", "K562")
    r = panel_intervals(zp, ctrl, list(range(60)), POL, "armA")
    lab = dict(zip(r.genes, r.labels))
    assert lab[10] == "up" and lab[11] == "down"
    assert all(lab[g] == "ineligible" for g in range(5))
    assert r.critical_value > 1.96  # simultaneous over the panel, wider than pointwise


def test_TD05_wide_interval_crossing_zero_is_unresolved():
    eps = 0.10
    assert label_from_interval(-0.5, 0.6, eps) == "unresolved"
    assert label_from_interval(-0.05, 0.09, eps) == "equivalent_mean"
    assert label_from_interval(-0.05, 0.11, eps) == "unresolved"  # not wholly inside the margin
    assert label_from_interval(0.11, 0.4, eps) == "up" and label_from_interval(-0.4, -0.2, eps) == "down"


def test_nt_null_rate_within_gate(data):
    z0, _ = data
    res = nt_null_rate(z0, [150, 100, 200], [list(range(5, 53))], POL, "S", "K562", n_pseudo=60)
    assert res["frac_panels_with_directional_call"] <= 0.10  # gate on real data is 5% with B=2000, 200 panels
    assert res["eligible_readouts"] > 0
