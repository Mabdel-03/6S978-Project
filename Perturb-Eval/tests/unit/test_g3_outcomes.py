"""G3 outcomes on a synthetic Weissman store: universe summing, planted effects, self-target, panel parity."""

from __future__ import annotations

import numpy as np
import pytest

from perturb_eval.data.build import construct_table, load_field_maps, map_features
from perturb_eval.data.csr_store import CSRStore, build_store
from perturb_eval.data.effects import ControlDraws, LabelPolicy, panel_intervals
from perturb_eval.data.outcomes import Outcomes, UniverseProjector, compute_context, universe, z_rows

POL = LabelPolicy(bootstrap_draws=300)


@pytest.fixture()
def world(tmp_path, weissman_writer, hgnc_mini):
    rng = np.random.default_rng(11)
    spec = [("ATF6", "1_ATF6_P1_ENSG00000118217", "ENSG00000118217", 120),
            ("KLF1", "3_KLF1_P1P2_ENSG00000105610", "ENSG00000105610", 90),
            ("non-targeting", "non-targeting_0001", "non-targeting", 400),
            ("non-targeting", "non-targeting_0002", "non-targeting", 300)]
    # ATF6 knockdown: its own feature (0) down 5x, XBP1 (5) down 3x; KLF1: CBLL1 (3) up 3x
    eff = {"ATF6": {0: 0.2, 5: 1 / 3}, "KLF1": {3: 3.0}}
    weissman_writer(tmp_path / "w.h5ad", spec, rng, mu=[4, 3, 0.05, 2, 3, 6], effects=eff)
    fmt = load_field_maps()["formats"]["weissman_author_raw"]
    build_store(tmp_path / "w.h5ad", tmp_path / "s", source_id="DX", source_sha256="a" * 64,
                sort_cols=list(fmt["sort_cols"]), scratch_root=tmp_path / "scr")
    st = CSRStore(tmp_path / "s")
    f = map_features(st.var, fmt, hgnc_mini, st.manifest["var_index"])
    c = construct_table(st, fmt, {"cell_line": "K562"}, "DX", "w.h5ad", hgnc_mini, f)
    return st, f, c, fmt


def test_universe_excludes_unmapped_and_sums_duplicates(world):
    st, f, *_ = world
    ids, cols = universe(f)
    assert "HGNC:4" in ids and len(ids) == 5  # NOVEL1 (unmapped Ensembl) excluded
    x = np.arange(12, dtype=np.float32).reshape(2, 6)
    proj = UniverseProjector(6, [[0], [1, 4]])  # a duplicated gene sums its raw columns
    assert proj(x).tolist() == [[0.0, 5.0], [6.0, 17.0]]


def test_planted_effects_self_target_and_panel_parity(world, tmp_path):
    st, f, c, fmt = world
    rep = compute_context(st, c, f, fmt, POL, tmp_path / "o.npz", source_id="DX", context_key=c.context_key.iloc[0])
    o = Outcomes(tmp_path / "o.npz")
    atf6 = o.row[c.loc[c.construct == "1_ATF6_P1_ENSG00000118217", "condition_id"].item()]
    klf1 = o.row[c.loc[c.construct == "3_KLF1_P1P2_ENSG00000105610", "condition_id"].item()]
    assert o.delta[atf6, o.pos["HGNC:4"]] < -0.3 and o.delta[klf1, o.pos["HGNC:5"]] > 0.3
    assert o.hgnc_ids[o.self_idx[atf6]] == "HGNC:1" and o.delta[atf6, o.self_idx[atf6]] < -0.5
    assert rep["self_target"]["frac_negative"] == 1.0
    # labels come from panel_intervals with the same Philox key: pointwise s.e. agree with the stored ones
    ids, cols = universe(f)
    proj = UniverseProjector(st.m, cols)
    lib = st.obs["UMI_count"].to_numpy(float)
    ctrl_rows = c[c.is_control]
    z0 = np.concatenate([z_rows(st, int(a), int(b), proj, lib) for a, b in zip(ctrl_rows.start, ctrl_rows.stop)])
    ctrl = ControlDraws.build(z0, POL, "DX", c.context_key.iloc[0])
    r = c[c.construct == "1_ATF6_P1_ENSG00000118217"].iloc[0]
    zp = z_rows(st, int(r.start), int(r.stop), proj, lib)
    panel = [o.pos["HGNC:4"], o.pos["HGNC:5"], o.pos["HGNC:2"]]
    res = panel_intervals(zp, ctrl, panel, POL, r.condition_id)
    np.testing.assert_allclose(res.se, np.maximum(o.se_raw[atf6, panel], POL.variance_floor), rtol=1e-4)
    assert res.labels[0] == "down"


def test_B7_direction_encoding_check(world, tmp_path, hgnc_mini):
    from perturb_eval.data.legacy_checks import b7_direction, de_separation

    st, f, c, fmt = world
    compute_context(st, c, f, fmt, POL, tmp_path / "o.npz", source_id="DX", context_key=c.context_key.iloc[0])
    o = Outcomes(tmp_path / "o.npz")
    hgnc = hgnc_mini
    d = tmp_path / "ds"
    d.mkdir()
    good = "pert,gene,label,split\nATF6,XBP1,0,train\nKLF1,CBLL1,1,train\nIRE1,XBP1,0,train\nATF6,XBP1,1,test\n"
    (d / "k562-dir.csv").write_text(good)
    (d / "k562-de.csv").write_text("pert,gene,label,split\nATF6,XBP1,1,train\nKLF1,ERN1,0,train\n"
                                   "KLF1,CBLL1,1,train\nATF6,ERN1,0,train\n")
    r = b7_direction(d, "k562", hgnc, o, c)
    assert r["passes"] and r["sign_agreement"] == 1.0 and r["n_compared"] == 2
    assert r["join"]["pert_condition_missing_or_failed_qc"] == 1  # IRE1->ERN1 was not perturbed in this screen
    (d / "k562-dir.csv").write_text(good.replace("XBP1,0,train", "XBP1,1,train").replace("CBLL1,1", "CBLL1,0"))
    assert not b7_direction(d, "k562", hgnc, o, c)["passes"]  # flipped encoding is caught
    assert de_separation(d, "k562", hgnc, o, c)["auroc_abs_t_vs_de_label"] == 1.0


def test_multi_context_files_get_one_outcome_file_per_context(world, tmp_path):
    from perturb_eval.data.outcomes import outcome_index, outcome_path

    st, f, c, fmt = world
    with pytest.raises(ValueError, match="exactly one context"):
        compute_context(st, c, f, fmt, POL, tmp_path / "o.npz", source_id="DX", context_key="other")
    two = c.copy()
    two.loc[two.index[::2], "context_key"] = "ctxB"  # a second context: each gets its own controls/outcomes file
    root = tmp_path / "root"
    for ctx in sorted(two.context_key.unique()):
        sub = two[two.context_key == ctx].reset_index(drop=True)
        if not sub.is_control.any():
            continue
        compute_context(st, sub, f, fmt, POL, outcome_path(root, "DX", "w", ctx, 2), source_id="DX", context_key=ctx)
    idx = outcome_index(root, "DX")
    assert set(idx) <= set(two.context_key) and len(idx) >= 1
    assert all(p.name.startswith("w.") and p.suffix == ".npz" for p in idx.values())
    assert outcome_path(root, "DX", "w", "x", 1).name == "w.npz"


def test_B7_set_level_direction_for_cluster_rows(world, tmp_path, hgnc_mini):
    import json as _json

    from perturb_eval.data.legacy_checks import b7_set_direction

    st, f, c, fmt = world
    compute_context(st, c, f, fmt, POL, tmp_path / "o.npz", source_id="DX", context_key=c.context_key.iloc[0])
    o = Outcomes(tmp_path / "o.npz")
    d = tmp_path / "ds"
    d.mkdir()
    # ATF6 knockdown lowers ATF6 (self) and XBP1; KLF1 raises CBLL1
    (d / "k562_set-mapping.json").write_text(_json.dumps({"1-upr": ["XBP1", "ATF6"], "2-cbll": ["CBLL1"],
                                                          "3-none": ["NOVEL_UNMAPPED"]}))
    (d / "k562_set-dir.csv").write_text("pert,gene,label,split\nATF6,1-upr,0,train\nKLF1,2-cbll,1,train\n"
                                        "ATF6,3-none,1,train\nKLF1,1-upr,1,test\n")
    r = b7_set_direction(d, hgnc_mini, o, c)
    assert r["passes"] and r["n_compared"] == 2 and r["join"]["set_unknown_or_empty"] == 1
    assert r["set_member_coverage"]["1-upr"] == "2/2" and r["set_member_coverage"]["3-none"] == "0/1"
    (d / "k562_set-dir.csv").write_text("pert,gene,label,split\nATF6,1-upr,1,train\nKLF1,2-cbll,0,train\n")
    assert not b7_set_direction(d, hgnc_mini, o, c)["passes"]


def test_npz_content_digest_is_container_independent(tmp_path):
    import numpy as np

    from perturb_eval.data.outcomes import npz_content_sha256

    a = {"delta": np.arange(6, dtype=np.float32).reshape(2, 3), "ids": np.array(["HGNC:1", "HGNC:2"])}
    np.savez(tmp_path / "a.npz", **a)
    np.savez_compressed(tmp_path / "b.npz", **a)  # different container bytes, same arrays
    assert (tmp_path / "a.npz").read_bytes() != (tmp_path / "b.npz").read_bytes()
    assert npz_content_sha256(tmp_path / "a.npz") == npz_content_sha256(tmp_path / "b.npz")
    np.savez(tmp_path / "c.npz", delta=a["delta"] + 1e-7, ids=a["ids"])
    assert npz_content_sha256(tmp_path / "c.npz") != npz_content_sha256(tmp_path / "a.npz")
