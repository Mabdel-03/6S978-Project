"""G2 per-source build on a synthetic Weissman-format file: features, constructs, QC, primary construct (C4)."""

from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
import pytest

from perturb_eval.data.build import (MIN_ARM_CELLS, construct_summary, construct_table, library_crosscheck,
                                     load_field_maps, map_features)
from perturb_eval.data.csr_store import CSRStore, build_store
from perturb_eval.data.hgnc import HGNC

FIX = Path(__file__).resolve().parents[1] / "fixtures"


def _legacy_cat(obs, name, values):
    cats, codes = np.unique(np.asarray(values, dtype=str), return_inverse=True)
    obs.create_dataset(name, data=codes.astype(np.int16))
    obs["__categories"].create_dataset(name, data=cats.astype("S"))


@pytest.fixture()
def store(tmp_path):
    rng = np.random.default_rng(3)
    # constructs: ATF6 has two transcripts (P1: 60 cells, P2: 55), ERN1 via alias IRE1 (52), KLF1 (20 -> fails),
    # UNKNOWNX (unresolved), non-targeting controls (2 constructs, 150 cells)
    spec = [("ATF6", "1_ATF6_P1_ENSG00000118217", "ENSG00000118217", 60),
            ("ATF6", "1_ATF6_P2_ENSG00000118217", "ENSG00000118217", 55),
            ("IRE1", "2_IRE1_P1P2_ENSGX", "", 52),
            ("KLF1", "3_KLF1_P1P2_ENSG00000105610", "ENSG00000105610", 20),
            ("UNKNOWNX", "4_UNKNOWNX_P1", "", 51),
            ("non-targeting", "non-targeting_0001", "non-targeting", 80),
            ("non-targeting", "non-targeting_0002", "non-targeting", 70)]
    genes, tr, gid, guides = [], [], [], []
    for g, t, e, k in spec:
        genes += [g] * k
        tr += [t] * k
        gid += [e] * k
        guides += [t + "|sgB"] * k
    n = len(genes)
    perm = rng.permutation(n)  # author files are not construct-sorted
    genes, tr, gid, guides = (list(np.asarray(x)[perm]) for x in (genes, tr, gid, guides))
    var_ids = ["ENSG00000118217", "ENSG00000178607", "ENSG00000105610", "ENSG00000105879", "ENSG99999999999",
               "ENSG00000100219"]
    var_sym = ["ATF6", "ERN1", "KLF1", "CBLL1", "NOVEL1", "XBP1"]
    X = rng.poisson(3.0, size=(n, len(var_ids))).astype(np.float32)
    umi = X.sum(1) + rng.integers(100, 500, size=n)
    src = tmp_path / "w.h5ad"
    with h5py.File(src, "w") as f:
        f.create_dataset("X", data=X)
        obs = f.create_group("obs")
        obs.attrs["_index"] = "cell_barcode"
        obs.create_dataset("cell_barcode", data=np.array([f"c{i}" for i in range(n)], dtype="S"))
        obs.create_group("__categories")
        _legacy_cat(obs, "gene", genes)
        _legacy_cat(obs, "gene_transcript", tr)
        _legacy_cat(obs, "gene_id", gid)
        _legacy_cat(obs, "sgID_AB", guides)
        obs.create_dataset("gem_group", data=(np.arange(n) % 3 + 1).astype(np.int64))
        obs.create_dataset("UMI_count", data=umi.astype(np.float64))
        obs.create_dataset("z_gemgroup_UMI", data=np.zeros(n))
        obs.create_dataset("core_scale_factor", data=np.ones(n))
        var = f.create_group("var")
        var.attrs["_index"] = "gene_id"
        var.create_dataset("gene_id", data=np.array(var_ids, dtype="S"))
        var.create_group("__categories")
        _legacy_cat(var, "gene_name", var_sym)
        var.create_dataset("mean", data=np.ones(len(var_ids)))
    fmt = load_field_maps()["formats"]["weissman_author_raw"]
    build_store(src, tmp_path / "store", source_id="DX", source_sha256="a" * 64, sort_cols=list(fmt["sort_cols"]),
                scratch_root=tmp_path / "scr")
    return CSRStore(tmp_path / "store"), fmt, X, umi


@pytest.fixture(scope="module")
def hgnc():
    return HGNC(FIX / "hgnc_mini.tsv")


def test_forbidden_fields_never_stored(store):
    st, *_ = store
    assert "z_gemgroup_UMI" in st.manifest["dropped_obs_all_lineage_derived"]
    assert "core_scale_factor" in st.manifest["dropped_obs_all_lineage_derived"]
    assert "z_gemgroup_UMI" not in st.obs.columns and "mean" not in st.var.columns


def test_TD11_features_align_with_matrix_columns(store, hgnc):
    st, fmt, X, _ = store
    f = map_features(st.var, fmt, hgnc, st.manifest["var_index"])
    assert list(f.feature_idx) == list(range(st.m))
    assert list(f.source_id) == list(st.var["gene_id"])
    assert not bool(f.loc[f.source_id == "ENSG99999999999", "in_mapped_universe"].item())
    assert f.loc[f.source_symbol == "ERN1", "hgnc_id"].item() == "HGNC:2"
    # matrix column j really is the feature named in row j: the stored counts equal the source columns
    dense = st.rows_dense(0, st.n)
    src_rows = st.obs["src_row"].to_numpy()
    assert np.array_equal(dense, X[src_rows])


def test_constructs_targets_controls_and_qc(store, hgnc):
    st, fmt, _, _ = store
    f = map_features(st.var, fmt, hgnc, st.manifest["var_index"])
    c = construct_table(st, fmt, {"cell_line": "K562", "screen": "essential"}, "DX", "w.h5ad", hgnc, f)
    by = c.set_index("construct")
    assert by.loc["2_IRE1_P1P2_ENSGX", "hgnc_id"] == "HGNC:2"  # alias resolved, recorded
    assert by.loc["2_IRE1_P1P2_ENSGX", "how"] == "alias"
    assert by.loc["4_UNKNOWNX_P1", "how"] == "unresolved" and not by.loc["4_UNKNOWNX_P1", "qc_pass"]
    assert by.loc["3_KLF1_P1P2_ENSG00000105610", "exclusion_reasons"] == f"lt_{MIN_ARM_CELLS}_cells"
    assert by.loc["non-targeting_0001", "is_control"] and not by.loc["non-targeting_0001", "qc_pass"]
    assert int(c.context_control_cells.iloc[0]) == 150
    # C4: primary construct = most cells (P1 60 > P2 55); both kept as rows
    assert by.loc["1_ATF6_P1_ENSG00000118217", "primary_construct"]
    assert not by.loc["1_ATF6_P2_ENSG00000118217", "primary_construct"]
    assert by.loc["1_ATF6_P1_ENSG00000118217", "intervention_key"] == "crispri:HGNC:1"
    assert by.loc["1_ATF6_P1_ENSG00000118217", "target_feature_idx"] == 0
    s = construct_summary(c)
    assert s["n_targets"] == 3 and s["n_unresolved_targets"] == 1 and s["n_control_cells"] == 150
    # row ranges partition the store
    assert sorted(zip(c.start, c.stop))[0][0] == 0 and int(c.n_cells.sum()) == st.n


def test_control_shortfall_fails_every_arm(store, hgnc, monkeypatch):
    import perturb_eval.data.build as b

    st, fmt, _, _ = store
    monkeypatch.setattr(b, "MIN_CONTROL_CELLS", 151)
    f = map_features(st.var, fmt, hgnc, st.manifest["var_index"])
    c = b.construct_table(st, fmt, {"cell_line": "K562"}, "DX", "w.h5ad", hgnc, f)
    assert not c.qc_pass.any()


def test_library_crosscheck(store):
    st, fmt, X, umi = store
    lib = library_crosscheck(st, fmt)
    assert lib["passes"] and lib["n_row_sum_gt_library"] == 0
    st.obs.loc[0, "UMI_count"] = st.row_sum[0] - 5  # a library smaller than the stored counts is caught
    bad = library_crosscheck(st, fmt)
    assert not bad["passes"] and bad["n_row_sum_gt_library"] == 1


def test_duplicate_features_summed_only_when_unambiguous(hgnc):
    import pandas as pd

    fmt = load_field_maps()["formats"]["weissman_author_raw"]
    var = pd.DataFrame({"gene_id": ["ENSG00000118217", "ENSG77777777777", "ENSG66666666666", "ENSG55555555555",
                                    "SYMONLY1", "SYMONLY2"],
                        "gene_name": ["ATF6", "ATF6", "KLF1", "KLF1", "XBP1", "XBP1"]})
    f = map_features(var, fmt, hgnc, "gene_id").set_index("feature_idx")
    # ATF6: Ensembl-matched feature kept; the symbol-fallback twin is dropped (recorded)
    assert f.loc[0, "in_mapped_universe"] and not f.loc[1, "in_mapped_universe"]
    assert f.loc[1, "drop_reason"] == "duplicate_of_ensembl_matched_feature"
    # KLF1: two unknown Ensembl IDs, same author symbol, same fallback -> summed into one gene
    assert f.loc[2, "in_mapped_universe"] and f.loc[3, "in_mapped_universe"]
    assert f.loc[2, "sum_group"] == f.loc[3, "sum_group"] == 2
    # identical non-Ensembl IDs that are symbols: summed too (same author symbol and rule)
    assert f.loc[4, "sum_group"] == f.loc[5, "sum_group"] == 4


def test_merged_construct_spans_merges_orientations_and_rejects_split_constructs():
    import pandas as pd

    from perturb_eval.data.build import merged_construct_spans

    obs = pd.DataFrame({"perturbation": ["BAK1"] * 5 + ["BAK1_FEV"] * 2 + ["control"] * 3,
                        "guide_id": ["BAK1_N"] * 2 + ["N_BAK1"] * 3 + ["BAK1_FEV"] * 2 + ["N_N"] * 3})
    groups = pd.DataFrame({"start": [0, 2, 5, 7], "stop": [2, 5, 7, 10]})
    assert merged_construct_spans(obs, groups, "perturbation", []) == [(0, 5), (5, 7), (7, 10)]
    assert merged_construct_spans(obs, groups, "guide_id", []) == [(0, 2), (2, 5), (5, 7), (7, 10)]
    bad = obs.copy()
    bad.loc[7:, "perturbation"] = "BAK1"  # same construct value again after a different one
    with pytest.raises(ValueError, match="not contiguous"):
        merged_construct_spans(bad, groups, "perturbation", [])
