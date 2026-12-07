"""T-D11 alignment evidence: Y-gene sex contrast passes on aligned features and fails after a one-column shift."""

from __future__ import annotations

import numpy as np

from perturb_eval.data.alignment import author_annotation_match, sex_check


def test_sex_check_detects_one_column_shift():
    syms = ["ACTB", "RPS4Y1", "GAPDH", "DDX3Y", "MALAT1", "KDM5D", "EEF1A1"]
    male = np.array([50, 8, 40, 3, 90, 2, 60], float)
    female = np.array([50, 0, 40, 0, 90, 0, 60], float)
    ok = sex_check({"A549": male, "MCF7": female, "K562": female}, syms)
    assert ok["passes"] and ok["observed"]["passes"] and not ok["shifted_by_one_negative_control"]["passes"]
    # known-bad processing: annotation shifted by one relative to the matrix columns
    bad = sex_check({"A549": male, "MCF7": female, "K562": female}, syms[1:] + syms[:1])
    assert not bad["passes"]


def test_author_annotation_match_uses_explicit_version_rule():
    r = author_annotation_match(["ENSG00000000003.14", "ENSG00000000005.5"], ["ENSG00000000003", "ENSG00000000005"])
    assert r["same_order"] and r["position_mismatches"] == 0
    r2 = author_annotation_match(["A", "B", "C"], ["B", "C", "A"])
    assert not r2["same_order"] and r2["same_set"] and r2["position_mismatches"] == 3


def test_streamed_sex_check_on_csr_matches_dense_and_rejects_shifted_annotation():
    import scipy.sparse as sp

    from perturb_eval.data.alignment import column_means_by_group, sex_check_matrix

    rng = np.random.default_rng(3)
    syms = ["ACTB", "RPS4Y1", "GAPDH", "DDX3Y", "MALAT1", "KDM5D", "EEF1A1", "XIST"]
    lam_m = np.array([50, 8, 40, 3, 90, 2, 60, 0.0])
    lam_f = np.array([50, 0, 40, 0, 90, 0, 60, 30.0])
    lines = np.array(["A549"] * 300 + ["MCF7"] * 200 + ["K562"] * 250 + [None] * 40, dtype=object)
    X = np.concatenate([rng.poisson(lam_m, (300, 8)), rng.poisson(lam_f, (450, 8)), rng.poisson(lam_m, (40, 8))])
    perm = rng.permutation(len(lines))
    X, lines = X[perm], lines[perm]
    M = sp.csr_matrix(X)
    rs = lambda lo, hi: (M.indices[lo:hi], M.data[lo:hi])  # noqa: E731
    codes = np.array([{"A549": 0, "MCF7": 1, "K562": 2}.get(x, -1) for x in lines])
    cols, means = column_means_by_group(M.indptr, rs, codes, 3, [1, 3, 7], chunk_rows=97)
    np.testing.assert_allclose(means[0], X[codes == 0][:, cols].mean(0))
    ok = sex_check_matrix(M.indptr, rs, lines, syms, chunk_rows=101)
    assert ok["passes"] and ok["cells_by_line"] == {"A549": 300, "K562": 250, "MCF7": 200}
    bad = sex_check_matrix(M.indptr, rs, lines, syms[-1:] + syms[:-1], chunk_rows=101)  # header-shifted names
    assert not bad["passes"]
