"""WP2 canonical CSR store: one-pass build, sort order, integrality proof, overflow, dropped fields."""

from __future__ import annotations

import h5py
import numpy as np
import pytest

from perturb_eval.data.csr_store import CSRStore, build_store


def _write_frame(g, cols: dict, index: list[str]):
    g.attrs["encoding-type"] = "dataframe"
    g.attrs["encoding-version"] = "0.2.0"
    g.attrs["_index"] = "_index"
    g.attrs["column-order"] = np.array(list(cols), dtype=object).astype("S")
    g.create_dataset("_index", data=np.array(index, dtype="S"))
    for k, v in cols.items():
        v = np.asarray(v)
        if v.dtype.kind in "UO":
            cats, codes = np.unique(v.astype(str), return_inverse=True)
            sub = g.create_group(k)
            sub.attrs["encoding-type"] = "categorical"
            sub.create_dataset("categories", data=cats.astype("S"))
            sub.create_dataset("codes", data=codes.astype(np.int8))
        else:
            g.create_dataset(k, data=v)


def _fixture(path, X, sparse=False):
    n, m = X.shape
    with h5py.File(path, "w") as f:
        f.attrs["encoding-type"] = "anndata"
        if sparse:
            g = f.create_group("X")
            g.attrs["encoding-type"] = "csr_matrix"
            g.attrs["shape"] = np.array([n, m])
            rows, cols = np.nonzero(X)
            g.create_dataset("data", data=X[rows, cols].astype(np.float32))
            g.create_dataset("indices", data=cols.astype(np.int32))
            g.create_dataset("indptr", data=np.r_[0, np.cumsum(np.bincount(rows, minlength=n))].astype(np.int64))
        else:
            f.create_dataset("X", data=X.astype(np.float32))
        genes = np.array(["T1", "NT", "T2", "NT", "T1", "T2"])[:n]
        _write_frame(f.create_group("obs"), {"gene": genes, "gem_group": np.arange(n) % 2,
                                             "UMI_count": X.sum(1) + 5, "core_scale_factor": np.ones(n)},
                     [f"c{i}" for i in range(n)])
        _write_frame(f.create_group("var"), {"gene_name": [f"G{j}" for j in range(m)], "mean": np.ones(m)},
                     [f"ENSG{j:05d}" for j in range(m)])


@pytest.mark.parametrize("sparse", [False, True])
def test_store_roundtrip_sorted_and_proven(tmp_path, sparse):
    rng = np.random.default_rng(0)
    X = rng.poisson(2.0, size=(6, 9)).astype(np.float64)
    X[1, :] = 0  # an all-zero row
    src = tmp_path / "x.h5ad"
    _fixture(src, X, sparse)
    man = build_store(src, tmp_path / "store", source_id="DX", source_sha256="a" * 64, sort_cols=["gene"],
                      scratch_root=tmp_path / "scratch", block_rows=2)
    st = CSRStore(tmp_path / "store")
    assert man["integral_nonnegative_proven"] and man["data_dtype"] == "uint16"
    assert "core_scale_factor" in man["dropped_obs_all_lineage_derived"]
    assert "core_scale_factor" not in st.obs.columns and "mean" not in st.var.columns
    assert list(st.obs["gene"]) == sorted(st.obs["gene"])  # construct-sorted
    dense = st.rows_dense(0, st.n)
    for i, src_row in enumerate(st.obs["src_row"]):
        assert np.array_equal(dense[i], X[src_row])
    assert np.array_equal(st.row_sum, X[st.obs["src_row"].to_numpy()].sum(1))
    g = st.groups.set_index("gene")
    assert int(g.loc["NT", "n_cells"]) == 2 and int(g.loc["T1", "n_cells"]) == 2
    # within a group, source order is preserved
    t1 = st.obs[st.obs.gene == "T1"]["src_row"].tolist()
    assert t1 == sorted(t1)
    # idempotent: same source bytes -> manifest returned; different bytes -> refused
    assert build_store(src, tmp_path / "store", source_id="DX", source_sha256="a" * 64, sort_cols=["gene"])["nnz"] \
        == man["nnz"]
    with pytest.raises(RuntimeError):
        build_store(src, tmp_path / "store", source_id="DX", source_sha256="b" * 64, sort_cols=["gene"])


def test_non_integer_counts_rejected(tmp_path):
    X = np.ones((6, 4)) * 0.5
    src = tmp_path / "x.h5ad"
    _fixture(src, X)
    with pytest.raises(ValueError, match="not raw counts"):
        build_store(src, tmp_path / "s", source_id="DX", source_sha256="a" * 64, sort_cols=["gene"],
                    scratch_root=tmp_path / "scr")
    assert not (tmp_path / "s").exists()


def test_uint16_overflow_switches_to_uint32(tmp_path):
    X = np.ones((6, 4))
    X[2, 3] = 70000
    src = tmp_path / "x.h5ad"
    _fixture(src, X)
    man = build_store(src, tmp_path / "s", source_id="DX", source_sha256="a" * 64, sort_cols=["gene"],
                      scratch_root=tmp_path / "scr")
    assert man["uint16_overflow"] and man["data_dtype"] == "uint32" and man["max_count"] == 70000
    st = CSRStore(tmp_path / "s")
    i = int(np.flatnonzero(st.obs["src_row"].to_numpy() == 2)[0])
    assert st.rows_dense(i, i + 1)[0, 3] == 70000


def test_legacy_categorical_obs_decoded(tmp_path):
    X = np.ones((4, 3))
    src = tmp_path / "legacy.h5ad"
    with h5py.File(src, "w") as f:
        f.create_dataset("X", data=X.astype(np.float32))
        obs = f.create_group("obs")
        obs.attrs["_index"] = "_index"
        obs.create_dataset("_index", data=np.array([f"c{i}" for i in range(4)], dtype="S"))
        obs.create_dataset("gene", data=np.array([1, 0, 1, 0], dtype=np.int16))  # legacy: codes only
        obs.create_group("__categories").create_dataset("gene", data=np.array(["T1", "non-targeting"], dtype="S"))
        var = f.create_group("var")
        var.attrs["_index"] = "_index"
        var.create_dataset("_index", data=np.array(["G0", "G1", "G2"], dtype="S"))
    build_store(src, tmp_path / "s", source_id="DX", source_sha256="a" * 64, sort_cols=["gene"],
                scratch_root=tmp_path / "scr")
    st = CSRStore(tmp_path / "s")
    assert sorted(st.obs["gene"]) == ["T1", "T1", "non-targeting", "non-targeting"]
    assert set(st.groups["gene"]) == {"T1", "non-targeting"}


def test_csc_source_and_cell_filters(tmp_path):
    import pandas as pd
    import scipy.sparse as sp

    rng = np.random.default_rng(5)
    X = rng.poisson(1.5, size=(8, 7)).astype(np.float32)
    src = tmp_path / "c.h5ad"
    csc = sp.csc_matrix(X)
    with h5py.File(src, "w") as f:
        g = f.create_group("X")
        g.attrs["encoding-type"] = "csc_matrix"
        g.attrs["shape"] = np.array(X.shape)
        g.create_dataset("data", data=csc.data)
        g.create_dataset("indices", data=csc.indices.astype(np.int32))
        g.create_dataset("indptr", data=csc.indptr.astype(np.int64))
        _write_frame(f.create_group("obs"), {"perturbation": np.array(["A", "control", "A_B", "A", "control", "B",
                                                                       "A_B", "B"]),
                                             "good_coverage": np.array([1, 1, 0, 1, 1, 1, 1, 0], dtype=bool),
                                             "number_of_cells": np.array([1, 1, 1, 2, 1, 1, 1, 1])},
                     [f"c{i}" for i in range(8)])
        _write_frame(f.create_group("var"), {"gene_name": [f"G{j}" for j in range(7)]}, [f"E{j}" for j in range(7)])
    flt = [{"column": "good_coverage", "op": "equals", "value": True},
           {"column": "number_of_cells", "op": "equals", "value": 1}]
    man = build_store(src, tmp_path / "s", source_id="DX", source_sha256="a" * 64, sort_cols=["perturbation"],
                      scratch_root=tmp_path / "scr", cell_filters=flt)
    st = CSRStore(tmp_path / "s")
    assert man["source_encoding"] == "csc_matrix" and man["n_cells_source"] == 8 and man["n_cells"] == 5
    assert man["n_excluded_by_filter"] == {"good_coverage:equals": 2, "number_of_cells:equals": 1}
    kept_src = sorted(st.obs["src_row"])
    assert kept_src == [0, 1, 4, 5, 6]
    dense = st.rows_dense(0, st.n)
    for i, r in enumerate(st.obs["src_row"]):
        assert np.array_equal(dense[i], X[r])
    raw = pd.read_parquet(tmp_path / "s" / "groups_raw.parquet").set_index("perturbation")
    assert int(raw.loc["A_B", "good_coverage:equals"]) == 1 and int(raw.loc["A", "number_of_cells:equals"]) == 1
