"""G3 labels on a synthetic store: parity with stored outcomes, outcome-blind panels, pooled responsiveness."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from perturb_eval.data.build import construct_table, load_field_maps, map_features
from perturb_eval.data.csr_store import CSRStore, build_store
from perturb_eval.data.effects import LabelPolicy
from perturb_eval.data.labels import (build_context_labels, check_parity, parents_of, ranked_responsive,
                                      responsiveness_by_profile)
from perturb_eval.data.outcomes import Outcomes, compute_context

POL = LabelPolicy(bootstrap_draws=200)


class _Kn:
    def neighbours(self, hid):
        return {"HGNC:4", "HGNC:5"} - {hid}


@pytest.fixture()
def world(tmp_path, weissman_writer, hgnc_mini):
    rng = np.random.default_rng(7)
    spec = [("ATF6", "1_ATF6_P1_ENSG00000118217", "ENSG00000118217", 120),
            ("KLF1", "3_KLF1_P1P2_ENSG00000105610", "ENSG00000105610", 100),
            ("ERN1", "2_ERN1_P1_ENSG00000178607", "ENSG00000178607", 90),
            ("non-targeting", "non-targeting_0001", "non-targeting", 500)]
    eff = {"ATF6": {0: 0.2, 5: 1 / 3}, "KLF1": {3: 3.0}, "ERN1": {1: 0.3, 5: 0.5}}
    weissman_writer(tmp_path / "w.h5ad", spec, rng, mu=[40, 30, 0.5, 20, 30, 60], effects=eff)
    fmt = load_field_maps()["formats"]["weissman_author_raw"]
    build_store(tmp_path / "w.h5ad", tmp_path / "s", source_id="DX", source_sha256="a" * 64,
                sort_cols=list(fmt["sort_cols"]), scratch_root=tmp_path / "scr")
    st = CSRStore(tmp_path / "s")
    f = map_features(st.var, fmt, hgnc_mini, st.manifest["var_index"])
    c = construct_table(st, fmt, {"cell_line": "K562"}, "DX", "w.h5ad", hgnc_mini, f)
    ctx = c.context_key.iloc[0]
    compute_context(st, c, f, fmt, POL, tmp_path / "o.npz", source_id="DX", context_key=ctx)
    return st, f, c, fmt, ctx, Outcomes(tmp_path / "o.npz")


def test_labels_parity_and_partitions(world, tmp_path):
    st, f, c, fmt, ctx, o = world
    par = parents_of(c, "DX", "w")
    nodes = list(par.node)
    splits = {"G01": {nodes[0]: "train", nodes[1]: "train", nodes[2]: "test"}}
    resp = responsiveness_by_profile([{"cid": ctx, "outcomes": o, "parents": par}], splits, POL)
    rep = build_context_labels("DX", "w", ctx, st, c, f, fmt, o, splits, {p: v for (p, _), v in resp.items()},
                               _Kn(), None, POL, "vtest", tmp_path / "lab.parquet", nt_pseudo=20,
                               panels_path=tmp_path / "panels" / "lab.parquet")
    df = pd.read_parquet(tmp_path / "lab.parquet")
    pan = pd.read_parquet(tmp_path / "panels" / "lab.parquet")  # public-builder input: label-free
    assert not set(pan.columns) & {"delta", "se", "lower", "upper", "c", "eligible", "label_e005", "label_e010",
                                   "label_e020"}
    assert len(pan) == len(df) and rep["panels_sha256"]
    assert (pan.groupby(["profile", "condition_id"]).gene.apply(list).to_dict()
            == df.groupby(["profile", "condition_id"]).gene.apply(list).to_dict())
    assert set(df.partition) == {"train", "test"} and rep["n_parents"] == 3
    assert check_parity(df, o, POL)["passes"]
    atf6 = df[df.condition_id.str.contains("ATF6") & (df.gene == "HGNC:4")]
    assert (atf6.label_e010 == "down").all()  # XBP1 down 3x under ATF6 knockdown
    assert "frac_panels_with_directional_call" in rep["nt_null"]


def test_panels_ignore_the_parents_own_outcome(world, tmp_path):
    st, f, c, fmt, ctx, o = world
    par = parents_of(c, "DX", "w")
    nodes = list(par.node)
    splits = {"G01": {nodes[0]: "train", nodes[1]: "train", nodes[2]: "test"}}
    r1 = responsiveness_by_profile([{"cid": ctx, "outcomes": o, "parents": par}], splits, POL)
    o.delta[o.row[par.condition_id[2]]] *= -50.0  # tamper with the TEST parent's outcome only
    r2 = responsiveness_by_profile([{"cid": ctx, "outcomes": o, "parents": par}], splits, POL)
    np.testing.assert_array_equal(r1[("G01", ctx)]["frac"], r2[("G01", ctx)]["frac"])


def test_context_without_training_arms_pools_other_contexts(world):
    st, f, c, fmt, ctx, o = world
    par = parents_of(c, "DX", "w")
    nodes = list(par.node)
    other = {"cid": "other", "outcomes": o, "parents": par.assign(node=[n + "#o" for n in nodes])}
    splits = {"G04": {**{n: "test" for n in nodes}, **{n + "#o": "train" for n in nodes}}}
    r = responsiveness_by_profile([{"cid": ctx, "outcomes": o, "parents": par}, other], splits, POL)
    assert r[("G04", ctx)]["source"] == "pooled_other_context_train" and r[("G04", ctx)]["n_train"] == 3
    np.testing.assert_allclose(r[("G04", ctx)]["frac"], r[("G04", "other")]["frac"])
    elig = np.ones(len(o.hgnc_ids), bool)
    assert ranked_responsive(o.hgnc_ids, r[("G04", ctx)]["frac"], elig)


def test_program_labels_detect_coherent_shift_and_null_margin(world, tmp_path):
    from perturb_eval.data.programs import build_context_program_labels, program_matrix

    st, f, c, fmt, ctx, o = world
    ids = o.hgnc_ids
    # synthetic effects: KLF1 arm -> CBLL1 (HGNC:5) x3; ATF6 and ERN1 arms -> XBP1 (HGNC:4) down
    progs = {"CBLL1_PROG": {"source": "test", "members": ["HGNC:5"]},
             "XBP1_CBLL1": {"source": "test", "members": ["HGNC:4", "HGNC:5"]},
             "XBP1_PROG": {"source": "test", "members": ["HGNC:4"]},
             "TOO_SMALL": {"source": "test", "members": ["HGNC:99999"]}}
    assert {"HGNC:4", "HGNC:5"} <= set(ids)
    names, W, counts, dropped = program_matrix(ids, progs, min_members=1)
    assert "TOO_SMALL" in dropped and abs(W.sum(0) - 1).max() < 1e-6
    rep = build_context_program_labels("DX", "w", ctx, st, c, f, fmt, progs, POL, tmp_path / "prog.parquet",
                                       min_members=1, n_pseudo=50)
    df = pd.read_parquet(tmp_path / "prog.parquet")
    assert rep["eps"]["eps_prog"] > 0 and rep["n_programs"] == 3
    klf = df[df.condition_id.str.contains("KLF1") & (df.program == "CBLL1_PROG")]
    assert len(klf) == 1 and (klf.label_x100 == "up").all()  # 3x effect, far beyond the control-only null margin
    atf6 = df[df.condition_id.str.contains("ATF6") & (df.program == "XBP1_PROG")]
    assert (atf6.label_x100 == "down").all()
    assert set(df.label_x100) <= {"up", "down", "equivalent_mean", "unresolved", "ineligible"}
    # determinism: same Philox keys -> identical bytes
    rep2 = build_context_program_labels("DX", "w", ctx, st, c, f, fmt, progs, POL, tmp_path / "prog2.parquet",
                                        min_members=1, n_pseudo=50)
    assert rep2["program_labels_sha256"] == rep["program_labels_sha256"]


def test_public_program_asset_is_control_only_and_matches_label_margin(world, tmp_path):
    from perturb_eval.data.programs import build_context_program_labels, build_program_asset

    st, f, c, fmt, ctx, o = world
    progs = {"CBLL1_PROG": {"source": "test", "members": ["HGNC:5"]},
             "XBP1_PROG": {"source": "test", "members": ["HGNC:4", "HGNC:99999"]}}
    a1 = build_program_asset("DX", "w", ctx, st, c, f, fmt, progs, POL, tmp_path / "pub", min_members=1, n_pseudo=50)
    rep = build_context_program_labels("DX", "w", ctx, st, c, f, fmt, progs, POL, tmp_path / "l.parquet",
                                       min_members=1, n_pseudo=50)
    assert a1["eps"] == rep["eps"] and sorted(a1["programs"]) == sorted(rep["programs"])
    assert a1["members"]["XBP1_PROG"] == ["HGNC:4"]  # out-of-universe member excluded
    z = np.load(tmp_path / "pub" / a1["path"], allow_pickle=False)
    assert set(z.files) == {"hgnc_ids", "control_mean_log1p_tp10k", "control_sd_log1p_tp10k", "program_names",
                            "member_ptr", "member_idx", "eps_prog"}
    # control-only: scrambling every TREATED cell's counts leaves the public asset byte-identical
    nt = c[c.is_control]
    treated_rows = np.concatenate([np.arange(int(r.start), int(r.stop)) for r in c[~c.is_control].itertuples()])
    assert len(nt) and len(treated_rows)
    st.data = np.array(st.data)  # in-memory copy of the read-only memmap
    for r in c[~c.is_control].itertuples():
        st.data[st.indptr[int(r.start)]:st.indptr[int(r.stop)]] = 1
    a2 = build_program_asset("DX", "w", ctx, st, c, f, fmt, progs, POL, tmp_path / "pub2", min_members=1,
                             n_pseudo=50)
    assert a2["sha256"] == a1["sha256"] and a2["eps"] == a1["eps"]
