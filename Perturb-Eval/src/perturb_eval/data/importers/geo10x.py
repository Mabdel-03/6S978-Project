"""GEO cellranger-1.x supplementary files -> one anndata-encoded h5 (private import; D05 Adamson 2016).

Inputs (all locked by acquisition receipts): ``matrix.mtx`` (genes × cells, MatrixMarket integer coordinate),
``barcodes.tsv`` (``<barcode>-<gemgroup>``), ``genes.tsv`` (Ensembl ID, symbol; hg19 build), and
``cell_identities.csv`` (cell BC, guide identity, read count, UMI count, coverage, good coverage, number of cells).

The gem group is the treatment for the UPR epistasis experiment. The paper's methods (PMC5315571) say:
"the tunicamycin-treated cells have gemgroup 1 (as a BAM tag), the thapsigargin-treated cells have gemgroup 2,
and the DMSO-treated cells have gemgroup 3". The doses are "DMSO control treatment for 6 hours; 2) treatment
with 4 μg/mL tunicamycin for 6 hours; and 3) treatment with 100 nM thapsigargin for 4 hours". The mapping is
declared in the field map with this citation and is never inferred from expression.

Output: ``X`` csr (cells × genes, int32 counts, cell order = barcodes.tsv order), ``obs`` (cell_barcode index,
gemgroup, treatment, guide_identity, guide_read_count, guide_umi_count, guide_coverage, good_coverage,
number_of_cells, total_counts), ``var`` (gene_id index, gene_symbol). New-style anndata encodings, so
``csr_store.read_frame`` reads them.
"""

from __future__ import annotations

import csv
import gzip
import hashlib
import io
import json
from pathlib import Path
from typing import Any

import numpy as np


def _read_lines(p: Path) -> list[str]:
    with gzip.open(p, "rt") as f:
        return [ln.rstrip("\n") for ln in f]


def _write_str_col(g, name: str, values) -> None:
    import h5py

    vals = np.asarray(["" if v is None else str(v) for v in values], dtype=object)
    cats, codes = np.unique(vals, return_inverse=True)
    sub = g.create_group(name)
    sub.attrs["encoding-type"] = "categorical"
    sub.attrs["encoding-version"] = "0.2.0"
    sub.attrs["ordered"] = False
    sub.create_dataset("categories", data=cats.astype(object), dtype=h5py.string_dtype())
    sub.create_dataset("codes", data=codes.astype(np.int32))


def _frame(f, name: str, index_name: str, index, cols: dict[str, Any]) -> None:
    import h5py

    g = f.create_group(name)
    g.attrs["encoding-type"] = "dataframe"
    g.attrs["encoding-version"] = "0.2.0"
    g.attrs["_index"] = index_name
    g.attrs["column-order"] = np.array(list(cols), dtype=object).astype("S")
    g.create_dataset(index_name, data=np.asarray(index, dtype=object), dtype=h5py.string_dtype())
    for k, v in cols.items():
        v = np.asarray(v)
        if v.dtype.kind in "OUS":
            _write_str_col(g, k, v)
        else:
            g.create_dataset(k, data=v)


def import_geo10x(mtx: Path, barcodes: Path, genes: Path, identities: Path, out: Path,
                  gemgroup_treatment: dict[int, str]) -> dict[str, Any]:
    import h5py
    import scipy.io
    import scipy.sparse as sp

    bcs = _read_lines(barcodes)
    gl = [ln.split("\t") for ln in _read_lines(genes)]
    gene_ids, gene_syms = [x[0] for x in gl], [x[1] if len(x) > 1 else "" for x in gl]
    with gzip.open(mtx, "rb") as fh:
        M = scipy.io.mmread(fh)
    M = sp.csr_matrix(M.T)  # cells × genes
    if M.shape != (len(bcs), len(gene_ids)):
        raise ValueError(f"matrix shape {M.shape} != barcodes {len(bcs)} × genes {len(gene_ids)}")
    if M.data.size and (not np.all(M.data == np.rint(M.data)) or M.data.min() < 0):
        raise ValueError("matrix values are not non-negative integers")
    M.sum_duplicates()
    M.sort_indices()
    ident: dict[str, dict[str, str]] = {}
    with gzip.open(identities, "rt") as f:
        for r in csv.DictReader(f):
            ident[r["cell BC"]] = r
    gem = np.array([int(b.rsplit("-", 1)[1]) for b in bcs], dtype=np.int64)
    unknown = sorted(set(gem.tolist()) - set(gemgroup_treatment))
    if unknown:
        raise ValueError(f"gem groups {unknown} have no declared treatment")
    rows = [ident.get(b) for b in bcs]
    obs = {
        "gemgroup": gem,
        "treatment": np.array([gemgroup_treatment[g] for g in gem], dtype=object),
        "guide_identity": np.array([r["guide identity"] if r else "" for r in rows], dtype=object),
        "guide_read_count": np.array([float(r["read count"]) if r else np.nan for r in rows]),
        "guide_umi_count": np.array([float(r["UMI count"]) if r else np.nan for r in rows]),
        "guide_coverage": np.array([float(r["coverage"]) if r else np.nan for r in rows]),
        "good_coverage": np.array([(r["good coverage"] == "True") if r else False for r in rows], dtype=bool),
        "number_of_cells": np.array([int(r["number of cells"]) if r else 0 for r in rows], dtype=np.int64),
        "total_counts": np.asarray(M.sum(axis=1)).ravel().astype(np.int64),
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp")
    with h5py.File(tmp, "w") as f:
        f.attrs["encoding-type"] = "anndata"
        f.attrs["encoding-version"] = "0.1.0"
        x = f.create_group("X")
        x.attrs["encoding-type"] = "csr_matrix"
        x.attrs["encoding-version"] = "0.1.0"
        x.attrs["shape"] = np.array(M.shape)
        x.create_dataset("data", data=M.data.astype(np.int32))
        x.create_dataset("indices", data=M.indices.astype(np.int32))
        x.create_dataset("indptr", data=M.indptr.astype(np.int64))
        _frame(f, "obs", "cell_barcode", bcs, obs)
        _frame(f, "var", "gene_id", gene_ids, {"gene_symbol": np.array(gene_syms, dtype=object)})
    tmp.replace(out)
    sha = hashlib.sha256(out.read_bytes()).hexdigest()
    ids_present = sum(r is not None for r in rows)
    return {"out": str(out), "sha256": sha, "shape": list(M.shape), "nnz": int(M.nnz),
            "gemgroup_counts": {int(k): int(v) for k, v in zip(*np.unique(gem, return_counts=True))},
            "cells_with_guide_identity": int(ids_present), "identities_total": len(ident),
            "identities_not_in_barcodes": len(set(ident) - set(bcs))}


def crosscheck_h5ad(imported: Path, h5ad: Path) -> dict[str, Any]:
    """Count identity between the GEO import and an h5ad copy (cell order = GEO barcode order, gene order equal)."""
    import h5py
    import scipy.sparse as sp

    def load(p):
        with h5py.File(p, "r") as f:
            X = f["X"]
            enc = X.attrs["encoding-type"]
            enc = enc.decode() if isinstance(enc, bytes) else enc
            shape = tuple(int(s) for s in X.attrs["shape"])
            cls = sp.csr_matrix if enc == "csr_matrix" else sp.csc_matrix
            return cls((X["data"][...], X["indices"][...], X["indptr"][...]), shape=shape).tocsr()

    a, b = load(imported), load(h5ad)
    same_shape = a.shape == b.shape
    diff = (a.astype(np.float64) - b.astype(np.float64)) if same_shape else None
    n_diff = int(np.count_nonzero(diff.data)) if diff is not None else None
    return {"h5ad": str(h5ad), "shape_geo": list(a.shape), "shape_h5ad": list(b.shape), "same_shape": same_shape,
            "n_differing_entries": n_diff, "identical": bool(same_shape and n_diff == 0)}
