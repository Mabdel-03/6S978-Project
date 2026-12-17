"""DR-055 label fixes (audit 2026-12-09 B1-B3): readthrough constituents resolved to HGNC IDs, pooled-control
eligibility under plate matching, and an independent half-split per program-null pseudo-arm."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from perturb_eval.data.effects import ControlDraws, LabelPolicy, panel_intervals
from perturb_eval.data.hgnc import readthrough_ids
from perturb_eval.data.programs import EPS_NULL_PROCEDURE, eps_prog_from_null

POL = LabelPolicy(bootstrap_draws=200)


# ---------------------------------------------------------------------------------------------------------- B1
def test_readthrough_ids_resolves_symbols_and_refuses_unknowns():
    approved = {"RPS10": "HGNC:10383", "NUDT3": "HGNC:8050"}
    assert readthrough_ids("RPS10|NUDT3", approved) == ["HGNC:10383", "HGNC:8050"]
    assert readthrough_ids("", approved) == [] and readthrough_ids(None, approved) == []
    assert readthrough_ids(float("nan"), approved) == []
    with pytest.raises(ValueError):
        readthrough_ids("RPS10|NOTASYMBOL", approved)


def test_p03_panel_excludes_readthrough_constituents(tmp_path, weissman_writer, hgnc_mini):
    from perturb_eval.data.build import construct_table, load_field_maps, map_features
    from perturb_eval.data.csr_store import CSRStore, build_store
    from perturb_eval.data.labels import build_context_labels, parents_of, responsiveness_by_profile
    from perturb_eval.data.outcomes import Outcomes, compute_context

    class _Kn:
        def neighbours(self, hid):
            return {"HGNC:4", "HGNC:5"} - {hid}

    rng = np.random.default_rng(7)
    spec = [("ATF6", "1_ATF6_P1_ENSG00000118217", "ENSG00000118217", 120),
            ("KLF1", "3_KLF1_P1P2_ENSG00000105610", "ENSG00000105610", 100),
            ("non-targeting", "non-targeting_0001", "non-targeting", 500)]
    weissman_writer(tmp_path / "w.h5ad", spec, rng, mu=[40, 30, 0.5, 20, 30, 60], effects={"KLF1": {3: 3.0}})
    fmt = load_field_maps()["formats"]["weissman_author_raw"]
    build_store(tmp_path / "w.h5ad", tmp_path / "s", source_id="DX", source_sha256="a" * 64,
                sort_cols=list(fmt["sort_cols"]), scratch_root=tmp_path / "scr")
    st = CSRStore(tmp_path / "s")
    f = map_features(st.var, fmt, hgnc_mini, st.manifest["var_index"])
    c = construct_table(st, fmt, {"cell_line": "K562"}, "DX", "w.h5ad", hgnc_mini, f)
    ctx = c.context_key.iloc[0]
    compute_context(st, c, f, fmt, POL, tmp_path / "o.npz", source_id="DX", context_key=ctx)
    o = Outcomes(tmp_path / "o.npz")
    # pretend the ATF6 arm targets a readthrough locus whose constituents are XBP1 (HGNC:4) and CBLL1 (HGNC:5),
    # stored the way data.build stores them: approved symbols
    c = c.copy()
    c["readthrough_constituents"] = ["XBP1|CBLL1" if h == "HGNC:1" else "" for h in c.hgnc_id]
    par = parents_of(c, "DX", "w")
    splits = {"G01": {n: "test" for n in par.node}}
    resp = responsiveness_by_profile([{"cid": ctx, "outcomes": o, "parents": par}], splits, POL)
    resp = {p: v for (p, _), v in resp.items()}
    args = ("DX", "w", ctx, st, c, f, fmt, o, splits, resp, _Kn(), None, POL, "vtest")
    with pytest.raises(ValueError, match="approved map"):
        build_context_labels(*args, tmp_path / "x.parquet", nt_pseudo=20)
    build_context_labels(*args, tmp_path / "lab.parquet", nt_pseudo=20, approved=hgnc_mini.approved)
    df = pd.read_parquet(tmp_path / "lab.parquet")
    cid = dict(zip(par.hgnc_id, par.condition_id))
    atf6 = df[df.condition_id == cid["HGNC:1"]]
    klf1 = df[df.condition_id == cid["HGNC:6"]]
    assert len(atf6) and not set(atf6.gene) & {"HGNC:4", "HGNC:5"}  # constituents masked like the target
    assert {"HGNC:4", "HGNC:5"} & set(klf1.gene)  # other arms still query them


# ---------------------------------------------------------------------------------------------------------- B3
def _plate_world():
    rng = np.random.default_rng(3)
    n_pool, n_grp, n_genes = 2000, 300, 8
    z_pool = rng.gamma(2.0, 0.3, size=(n_pool, n_genes)).astype(np.float32)
    # gene 0: expressed in the pooled controls but absent on the arm's own plates
    z_grp = z_pool[:n_grp].copy()
    z_grp[:, 0] = 0.0
    z_pool[:n_grp] = z_grp
    zp = rng.gamma(2.0, 0.3, size=(150, n_genes)).astype(np.float32)
    pooled = (z_pool.mean(0) >= POL.min_control_mean) & ((z_pool > 0).mean(0) >= POL.min_control_detection)
    return z_pool, z_grp, zp, pooled


def test_plate_group_control_needs_the_pooled_eligibility():
    z_pool, z_grp, zp, pooled = _plate_world()
    grp = ControlDraws.build(z_grp, POL, "D06", "A549|24h|control_group=p1+p2")
    with pytest.raises(ValueError, match="DR-014"):
        panel_intervals(zp, grp, list(range(8)), POL, "arm")
    r = panel_intervals(zp, grp, list(range(8)), POL, "arm", eligible_base=pooled)
    assert pooled[0] and r.eligible[0]  # the pooled rule decides, not the 300 plate-group cells
    assert r.labels[0] != "ineligible"


def test_unplated_control_keeps_its_own_rule_bit_identically():
    z_pool, _, zp, pooled = _plate_world()
    ctrl = ControlDraws.build(z_pool, POL, "D02", "K562")
    a = panel_intervals(zp, ctrl, list(range(8)), POL, "arm")
    b = panel_intervals(zp, ctrl, list(range(8)), POL, "arm", eligible_base=pooled)
    assert np.array_equal(a.eligible, b.eligible) and np.array_equal(a.lower, b.lower) and a.labels == b.labels


def test_contrast_arm_uses_the_pooled_eligibility():
    from perturb_eval.data.contrast import ArmInput, contrast_intervals

    z_pool, z_grp, zp, pooled = _plate_world()
    ga = ControlDraws.build(z_grp, POL, "D06", "A549|24h|control_group=p1+p2")
    gb = ControlDraws.build(z_pool, POL, "D06", "K562|24h")
    with pytest.raises(ValueError, match="DR-014"):
        contrast_intervals(ArmInput(zp, ga, "a", list(range(8))), ArmInput(zp, gb, "b", list(range(8))), POL)
    res = contrast_intervals(ArmInput(zp, ga, "a", list(range(8)), pooled),
                             ArmInput(zp, gb, "b", list(range(8)), pooled), POL)
    assert res.eligible_a[0]


# ---------------------------------------------------------------------------------------------------------- B2
def test_program_null_margin_is_stable_when_arms_fill_half_the_controls():
    """Arms as large as half the controls (Adamson): each pseudo-arm now has its own split, so eps_prog estimates the
    95th percentile of |mean(h) − mean(h)| instead of repeating one draw. For N(0,1) activities and h = 100 that
    percentile is 1.96·sqrt(2/100) ≈ 0.277."""
    rng = np.random.default_rng(11)
    p_ctrl = rng.standard_normal((200, 3))
    eps = [eps_prog_from_null(p_ctrl, [100], POL, "D05", f"ctx{k}", n_pseudo=200)["eps_prog"] for k in range(5)]
    assert all(0.22 < e < 0.34 for e in eps), eps
    rep = eps_prog_from_null(p_ctrl, [100], POL, "D05", "ctx0", n_pseudo=200)
    assert rep["null_procedure"] == EPS_NULL_PROCEDURE and rep["calibration_cells"] == 100
    assert rep == eps_prog_from_null(p_ctrl, [100], POL, "D05", "ctx0", n_pseudo=200)  # deterministic
