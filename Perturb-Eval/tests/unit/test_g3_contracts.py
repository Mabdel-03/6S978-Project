"""G3 contracts: support permissions (T-L04), train-only fit preflight (T-L07), replication scope (T-D06), measured
combination arithmetic with joint draws (T-D07), missingness/censoring (T-D10), and the outcome-trained baselines."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from perturb_eval.baselines.models import (CLASSES, Query, class_probs, fit_context, neighbour_similarity,
                                           normal_class_probs, pointwise_labels, predict)
from perturb_eval.baselines.support import FitManifest, ProhibitedSupport, SupportPolicy, SupportView, preflight
from perturb_eval.data.combination import BLOCKED_MISSING_SINGLE, interaction, interaction_intervals
from perturb_eval.data.design import replication_scope
from perturb_eval.data.effects import ControlDraws, LabelPolicy, panel_intervals
from perturb_eval.data.outcomes import Outcomes

GENES = [f"HGNC:{i}" for i in range(1, 9)]


def _outcomes(tmp_path, name, cids, delta, m0=None, det0=None, genes=GENES):
    C, U = delta.shape
    m0 = np.full(U, 1.0, np.float32) if m0 is None else np.asarray(m0, np.float32)
    det0 = np.full(U, 0.5, np.float32) if det0 is None else np.asarray(det0, np.float32)
    p = tmp_path / f"{name}.npz"
    np.savez(p, hgnc_ids=np.array(genes), m0=m0, det0=det0, condition_ids=np.array(cids),
             delta=delta.astype(np.float32), se_raw=np.full((C, U), 0.02, np.float32), m_p=np.zeros((C, U), np.float32),
             det_p=np.zeros((C, U), np.float32), n_cells=np.full(C, 100), self_idx=np.full(C, -1),
             primary=np.ones(C, bool))
    return Outcomes(p)


class _Kn:
    """Minimal knowledge: one leaf pathway per gene pair."""

    def __init__(self, groups):
        self.gene_pathways = {g: {p} for p, gs in groups.items() for g in gs}
        self.gene_groups = {}


# ---------------- T-L04 / T-L07 ----------------

def test_support_view_refuses_test_arm_present_in_file(tmp_path):
    o = _outcomes(tmp_path, "a", ["c1", "c2", "c3"], np.zeros((3, 8)))
    pol = SupportPolicy("G02", {"n1": "train", "n2": "dev", "n3": "test"})
    v = SupportView(o, {"c1": "n1", "c2": "n2", "c3": "n3"}, pol, "retrieve")
    assert v.condition_ids == ["c1"]
    assert v.delta("c1").shape == (8,)
    with pytest.raises(ProhibitedSupport):
        v.delta("c3")  # present in the same outcomes file, still unavailable (T-L04)
    with pytest.raises(ProhibitedSupport):
        v.delta("c2")  # dev is selection-only, never retrieval support
    sel = SupportView(o, {"c1": "n1", "c2": "n2", "c3": "n3"}, pol, "select")
    assert sel.condition_ids == ["c1", "c2"]


def test_preflight_fails_when_heldout_lineage_injected():
    pol = {"G02": SupportPolicy("G02", {"n1": "train", "n2": "train", "n3": "test"})}
    ok = FitManifest("calibrator", "G02", "fit", ("n1", "n2"))
    assert "calibrator/G02" in preflight([ok], pol)
    bad = FitManifest("calibrator", "G02", "fit", ("n1", "n3"))
    with pytest.raises(ProhibitedSupport, match="test"):
        preflight([ok, bad], pol)
    with pytest.raises(ProhibitedSupport):
        preflight([FitManifest("x", "G99", "fit", ("n1",))], pol)  # unknown profile fails closed


def test_baseline_fit_manifest_is_train_only_and_preflight_catches_injection(tmp_path):
    cids = [f"c{i}" for i in range(6)]
    o = _outcomes(tmp_path, "a", cids, np.random.default_rng(0).normal(0, 0.1, (6, 8)))
    assign = {f"n{i}": ("train" if i < 4 else "test") for i in range(6)}
    pol = SupportPolicy("G01", assign)
    v = SupportView(o, {c: f"n{i}" for i, c in enumerate(cids)}, pol, "fit")
    meta = {c: {"targets": (GENES[i],), "modality": "crispri", "context": "k"} for i, c in enumerate(cids)}
    fc = fit_context("G01", v, [], meta, None)
    assert set(fc.manifests[0].nodes) == {"n0", "n1", "n2", "n3"}
    preflight(fc.manifests, {"G01": pol})
    leaked = FitManifest(fc.manifests[0].model, "G01", "fit", fc.manifests[0].nodes + ("n5",))
    with pytest.raises(ProhibitedSupport):
        preflight([leaked], {"G01": pol})


# ---------------- T-D06 ----------------

def test_replication_scope_counts_declared_units_not_cells():
    cons = pd.DataFrame({"is_control": [True, False, False], "n_cells": [5000, 300, 300],
                         "intervention_key": [None, "a", "b"], "replicate": ["rep1", "rep1", "rep2"]})
    r = replication_scope(cons, {"replicate": "replicate"})  # technical replicate wells: not biological units
    assert r["inference_scope"] == "conditional_screen" and r["n_biological_units"] == 1
    big = cons.assign(n_cells=cons.n_cells * 100)  # more cells from the same culture changes nothing
    assert replication_scope(big, {})["inference_scope"] == "conditional_screen"
    donors = pd.DataFrame({"is_control": [False] * 6 + [True], "n_cells": [50] * 7,
                           "intervention_key": ["a"] * 3 + ["b"] * 3 + [None], "donor": ["d1", "d2", "d3"] * 2 + ["d1"]})
    rp = replication_scope(donors, {"biological_replicate": "donor"})
    assert rp["inference_scope"] == "replicate_population" and rp["min_units_per_arm"] == 3
    two = donors[donors.donor != "d3"]
    assert replication_scope(two, {"biological_replicate": "donor"})["inference_scope"] == "conditional_screen"


# ---------------- T-D07 ----------------

def test_combination_interaction_exact_and_blocked():
    a, b, ab = np.array([0.5, -0.2]), np.array([0.1, -0.3]), np.array([0.9, -0.5])
    assert np.allclose(interaction(ab, a, b), [0.3, 0.0])
    assert interaction(ab, None, b) == BLOCKED_MISSING_SINGLE


def test_interaction_intervals_joint_draws_recover_known_interaction():
    rng = np.random.default_rng(1)
    U, pol = 6, LabelPolicy(bootstrap_draws=400)
    mu0 = np.full(U, 2.0)
    da, db = np.array([1.0, 0, 0, 0.5, 0, 0]), np.array([0, 1.0, 0, 0.5, 0, 0])
    inter = np.array([0, 0, 1.5, 0, 0, 0])  # synergy only on gene 2

    def cells(mu, n):
        return rng.normal(mu, 0.3, (n, U)).astype(np.float32)

    z0 = cells(mu0, 3000)
    za, zb = cells(mu0 + da, 800), cells(mu0 + db, 800)
    zab = cells(mu0 + da + db + inter, 800)
    ctrl = ControlDraws.build(z0, pol, "SRC", "ctx")
    res = interaction_intervals(zab, za, zb, ctrl, list(range(U)), pol, ("ab", "a", "b"))
    assert abs(res.interaction[2] - 1.5) < 0.1 and np.all(np.abs(np.delete(res.interaction, 2)) < 0.1)
    assert res.labels[2] == "synergy_up"
    assert all(lab in ("additive", "unresolved") for i, lab in enumerate(res.labels) if i != 2)
    # point estimate equals the arithmetic on the same arms' panel means (joint keys = per-arm panel keys)
    pa = panel_intervals(za, ctrl, list(range(U)), pol, "a")
    pb = panel_intervals(zb, ctrl, list(range(U)), pol, "b")
    pab = panel_intervals(zab, ctrl, list(range(U)), pol, "ab")
    assert np.allclose(res.interaction, pab.delta - pa.delta - pb.delta, atol=1e-9)
    assert interaction_intervals(zab, None, zb, ctrl, [0], pol, ("ab", "a", "b")) == BLOCKED_MISSING_SINGLE


# ---------------- T-D10 ----------------

def test_unmeasured_and_unexpressed_never_become_zero_or_negative(tmp_path):
    m0 = np.array([1.0, 0.01, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0])
    o = _outcomes(tmp_path, "a", ["c1"], np.zeros((1, 8)), m0=m0)
    assert o.value("c1", "HGNC:999") is None  # outside the mapped universe: missing, not 0
    assert o.value("c9", "HGNC:1") is None  # unmeasured condition
    assert o.value("c1", "HGNC:2")["eligible"] is False  # unexpressed in control: ineligible, not "no effect"
    pol = LabelPolicy(bootstrap_draws=200)
    rng = np.random.default_rng(2)
    z0 = rng.poisson(np.r_[5.0, 0.0, 5.0], (500, 3)).astype(np.float32)
    zp = rng.poisson(np.r_[5.0, 0.0, 5.0], (100, 3)).astype(np.float32)
    res = panel_intervals(zp, ControlDraws.build(z0, pol, "S", "c"), [0, 1, 2], pol, "arm")
    assert res.labels[1] == "ineligible" and res.labels[1] not in ("equivalent_mean", "down")


# ---------------- baselines ----------------

def test_pointwise_labels_and_normal_probs():
    lab = pointwise_labels(np.array([0.5, -0.5, 0.0, 0.05]), np.array([0.05, 0.05, 0.01, 0.2]), 3.0, 0.1, 0.005)
    assert lab.tolist() == [2, 0, 1, -1]
    p = normal_class_probs(np.array([1.0, -1.0, 0.0]), np.array([0.1, 0.1, 0.01]), 0.1)
    assert np.allclose(p.sum(1), 1) and p[0].argmax() == 2 and p[1].argmax() == 0 and p[2].argmax() == 1
    assert CLASSES == ("down", "equivalent_mean", "up")


def test_knn_transfers_same_target_from_other_context_and_respects_permissions(tmp_path):
    sig = {g: np.eye(8)[i] * 0.8 for i, g in enumerate(GENES)}
    # held-out context (G04-like): no TRAIN arms of its own
    own = _outcomes(tmp_path, "k562", ["q1"], sig["HGNC:3"][None, :])
    other = _outcomes(tmp_path, "rpe1", ["r1", "r2", "r3"], np.stack([sig["HGNC:3"], sig["HGNC:5"], sig["HGNC:6"]]))
    pol = SupportPolicy("G04", {"nq": "test", "nr1": "train", "nr2": "train", "nr3": "test"})
    vo = SupportView(own, {"q1": "nq"}, pol, "fit")
    vr = SupportView(other, {"r1": "nr1", "r2": "nr2", "r3": "nr3"}, pol, "fit")
    meta = {"q1": {"targets": ("HGNC:3",), "modality": "crispri", "context": "k562"},
            "r1": {"targets": ("HGNC:3",), "modality": "crispri", "context": "rpe1"},
            "r2": {"targets": ("HGNC:5",), "modality": "crispri", "context": "rpe1"},
            "r3": {"targets": ("HGNC:6",), "modality": "crispri", "context": "rpe1"}}
    fc = fit_context("G04", vo, [vr], meta, _Kn({"P1": ["HGNC:3", "HGNC:4"]}))
    assert [a.condition_id for a in fc.arms] == ["r1", "r2"]  # r3 is test: never support
    preds = predict(fc, Query("q1", ("HGNC:3",), "crispri"), _Kn({"P1": ["HGNC:3", "HGNC:4"]}))
    knn = preds["knn"]["delta"]
    assert knn.argmax() == 2 and knn[2] > 0.3  # same target transferred from RPE1
    assert preds["knn"]["flags"]["max_sim"] == 1.0
    assert np.allclose(preds["no_change"]["delta"], 0)
    p = class_probs(preds["knn"], [2, 0], 0.1)
    assert p[0].argmax() == 2


def test_additive_baseline_is_exact_on_additive_world_and_flags_partial(tmp_path):
    rng = np.random.default_rng(3)
    singles = {g: rng.normal(0, 0.3, 8) for g in GENES[:4]}
    cids = ["s1", "s2", "s3", "s4"]
    o = _outcomes(tmp_path, "norman", cids, np.stack([singles[g] for g in GENES[:4]]))
    pol = SupportPolicy("G06", {f"n{c}": "train" for c in cids})
    v = SupportView(o, {c: f"n{c}" for c in cids}, pol, "fit")
    meta = {c: {"targets": (g,), "modality": "crispra", "context": "k562"} for c, g in zip(cids, GENES[:4])}
    fc = fit_context("G06", v, [], meta, None)
    pr = predict(fc, Query("combo", ("HGNC:1", "HGNC:2"), "crispra"), None)
    assert np.allclose(pr["additive"]["delta"], singles["HGNC:1"] + singles["HGNC:2"], atol=1e-6)
    assert pr["additive"]["flags"]["partial"] is False
    assert predict(fc, Query("c2", ("HGNC:1", "HGNC:7"), "crispra"), None)["additive"]["flags"]["partial"] is True
    assert predict(fc, Query("one", ("HGNC:1",), "crispra"), None)["additive"]["status"] == "not_applicable"


def test_ridge_learns_term_effect_with_train_only_loo(tmp_path):
    rng = np.random.default_rng(4)
    genes = [f"HGNC:{i}" for i in range(1, 41)]
    paths = {f"P{k}": genes[k * 4:(k + 1) * 4] for k in range(10)}
    eff = {p: rng.normal(0, 0.5, 8) for p in paths}
    cids, rows, meta = [], [], {}
    for i, g in enumerate(genes):
        p = next(p for p, gs in paths.items() if g in gs)
        cids.append(f"c{i}")
        rows.append(eff[p] + rng.normal(0, 0.02, 8))
        meta[f"c{i}"] = {"targets": (g,), "modality": "crispri", "context": "x"}
    o = _outcomes(tmp_path, "x", cids, np.stack(rows))
    assign = {f"n{i}": ("test" if i % 4 == 0 else "train") for i in range(40)}
    pol = SupportPolicy("G02", assign)
    v = SupportView(o, {c: f"n{i}" for i, c in enumerate(cids)}, pol, "fit")
    kn = _Kn(paths)
    fc = fit_context("G02", v, [], meta, kn)
    assert fc.ridge is not None and fc.ridge["n"] == 30
    q = predict(fc, Query("c0", (genes[0],), "crispri"), kn)  # held-out gene of pathway P0
    assert np.corrcoef(q["ridge"]["delta"], eff["P0"])[0, 1] > 0.9
    assert neighbour_similarity(fc, Query("c0", (genes[0],), "crispri"), kn).max() > 0


def test_evaluate_refuses_test_partition_and_scores_dev(tmp_path):
    from perturb_eval.baselines.evaluate import evaluate

    with pytest.raises(PermissionError):
        evaluate([], {}, None, partition="test")
    rng = np.random.default_rng(5)
    cids = [f"c{i}" for i in range(30)]
    D = rng.normal(0, 0.3, (30, 8))
    o = _outcomes(tmp_path, "x", cids, D)
    parents = pd.DataFrame({"condition_id": cids, "node": [f"n{i}" for i in range(30)],
                            "intervention_key": [f"crispri:HGNC:{i % 8 + 1}" for i in range(30)],
                            "hgnc_id": [GENES[i % 8] for i in range(30)], "compound_id": None})
    splits = {"G01": {f"n{i}": ("dev" if i >= 24 else "train") for i in range(30)}}
    rows = []
    for i in range(24, 30):
        for j, g in enumerate(GENES):
            lab = "up" if D[i, j] > 0.2 else "down" if D[i, j] < -0.2 else "equivalent_mean"
            rows.append({"profile": "G01", "partition": "dev", "condition_id": cids[i], "gene": g, "eligible": True,
                         "delta": D[i, j], "label_e010": lab})
    labels = pd.DataFrame(rows)
    rep = evaluate([{"cid": "X/x/ctx", "outcomes": o, "parents": parents, "context_key": "ctx", "labels": labels}],
                   splits, None, partition="dev", log=lambda *_: None)
    res = rep["results"]["G01/X/x/ctx"]
    assert res["n_train_same_context"] == 24
    assert res["no_change"]["n"] == 48 and res["no_change"]["delta_mae"] == pytest.approx(np.abs(D[24:]).mean(), rel=1e-5)
    assert "predicted_class_distribution" in res["knn"]
    assert rep["fit_manifest_digests"]
