"""Shared synthetic fixtures: a Weissman-format (Replogle/Nadig author layout) h5ad writer."""

from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
import pytest

FIX = Path(__file__).resolve().parent / "fixtures"
VAR_IDS = ["ENSG00000118217", "ENSG00000178607", "ENSG00000105610", "ENSG00000105879", "ENSG99999999999",
           "ENSG00000100219"]
VAR_SYM = ["ATF6", "ERN1", "KLF1", "CBLL1", "NOVEL1", "XBP1"]


def _legacy_cat(g, name, values):
    cats, codes = np.unique(np.asarray(values, dtype=str), return_inverse=True)
    g.create_dataset(name, data=codes.astype(np.int16))
    g["__categories"].create_dataset(name, data=cats.astype("S"))


def write_weissman(path: Path, spec, rng, mu=None, effects=None, extra_umi=(100, 500)):
    """spec: [(gene, gene_transcript, gene_id, n_cells)]; effects: {gene: {feature_idx: multiplier}}."""
    m = len(VAR_IDS)
    mu = np.full(m, 3.0) if mu is None else np.asarray(mu, dtype=float)
    genes, tr, gid, rows = [], [], [], []
    for g, t, e, k in spec:
        lam = mu.copy()
        for j, f in (effects or {}).get(g, {}).items():
            lam[j] *= f
        rows.append(rng.poisson(lam, size=(k, m)))
        genes += [g] * k
        tr += [t] * k
        gid += [e] * k
    X = np.concatenate(rows).astype(np.float32)
    n = X.shape[0]
    perm = rng.permutation(n)
    X = X[perm]
    genes, tr, gid = (list(np.asarray(v)[perm]) for v in (genes, tr, gid))
    umi = X.sum(1) + rng.integers(*extra_umi, size=n)
    with h5py.File(path, "w") as f:
        f.create_dataset("X", data=X)
        obs = f.create_group("obs")
        obs.attrs["_index"] = "cell_barcode"
        obs.create_dataset("cell_barcode", data=np.array([f"c{i}" for i in range(n)], dtype="S"))
        obs.create_group("__categories")
        _legacy_cat(obs, "gene", genes)
        _legacy_cat(obs, "gene_transcript", tr)
        _legacy_cat(obs, "gene_id", gid)
        _legacy_cat(obs, "sgID_AB", [t + "|sgB" for t in tr])
        obs.create_dataset("gem_group", data=(np.arange(n) % 3 + 1).astype(np.int64))
        obs.create_dataset("UMI_count", data=umi.astype(np.float64))
        obs.create_dataset("z_gemgroup_UMI", data=np.zeros(n))
        obs.create_dataset("core_scale_factor", data=np.ones(n))
        var = f.create_group("var")
        var.attrs["_index"] = "gene_id"
        var.create_dataset("gene_id", data=np.array(VAR_IDS, dtype="S"))
        var.create_group("__categories")
        _legacy_cat(var, "gene_name", VAR_SYM)
        var.create_dataset("mean", data=np.ones(m))
    return X, umi


@pytest.fixture()
def weissman_writer():
    return write_weissman


@pytest.fixture(scope="session")
def hgnc_mini():
    from perturb_eval.data.hgnc import HGNC

    return HGNC(FIX / "hgnc_mini.tsv")
