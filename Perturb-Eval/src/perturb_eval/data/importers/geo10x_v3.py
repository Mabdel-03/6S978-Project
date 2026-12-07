"""GEO cellranger-3 supplementary files with direct guide capture -> one anndata-encoded h5 (GX-b; D08, D09).

Inputs (locked by acquisition receipts): ``matrix.mtx`` (features × cells, MatrixMarket integer coordinate),
``barcodes.tsv`` (``<barcode>-<gemgroup>``), ``features.tsv``/``genes.tsv`` (Ensembl ID, symbol[, feature type]) and
``cell_identities.csv`` (the authors' guide calls: one row per cell barcode with a guide identity).

* Only ``Gene Expression`` rows enter ``X``. ``CRISPR Guide Capture`` rows are guide reads, not genes: they are
  removed from the matrix and from the library size, and their per-cell total is kept as ``guide_capture_umi``
  (provenance only). The library size ``total_counts`` is the Gene Expression row sum.
* Every stored value is proven a non-negative integer on the full pass (the MatrixMarket field must be
  ``integer``); the declared nnz and index ranges are checked; a duplicated (gene, cell) coordinate is an error
  (never summed silently).
* Design columns are derived from the identity table by a declared ``design`` (no expression is read for them):

  - ``single_guide`` (D08 exp1-5, D09): ``perturbation`` = target symbol of ``guide_identity``; controls are
    the non-targeting guides; D09 ``strength`` = the sgRNA name with ``+`` spelled ``p`` (``+`` separates
    combination components in canonical keys); ``platform`` from a declared gem-group map (exp1-5);
  - ``gene_pair`` (D08 exp6): order-free gene-level arm from ``gene_A``/``gene_B`` (``FDPS``, ``FDPS+HMGCR``,
    ``control``) with Ensembl IDs from ``target_A``/``target_B``; guides kept in ``guide_pair``;
  - ``multiplex_single_gene`` (D08 exp7/exp8): one target gene per vector; ``construct`` = ``<gene>|<type>``
    (single-guide types ``1_control``/``control_2``/... vs same-gene dual-guide types ``1_2``/``1_3``/``P1_P2``);
    control vectors (non-targeting in both positions) are ``control``.

Output layout equals ``geo10x.import_geo10x`` (csr ``X``; new-style anndata frames readable by
``csr_store.read_frame``), so the canonical store build is unchanged.
"""

from __future__ import annotations

import gzip
import hashlib
import re
from pathlib import Path
from typing import Any

import numpy as np

from .geo10x import _frame

CONTROL_RE = re.compile(r"(?i)neg_?ctrl|non-?targeting")
GEX = "Gene Expression"


def read_features(path: Path) -> tuple[list[str], list[str], np.ndarray]:
    """(ids, symbols, is_gene_expression) in file order; 2-column files are all Gene Expression."""
    ids, syms, gex = [], [], []
    with gzip.open(path, "rt") as f:
        for ln in f:
            p = ln.rstrip("\n").split("\t")
            ids.append(p[0])
            syms.append(p[1] if len(p) > 1 else "")
            gex.append(len(p) < 3 or p[2] == GEX)
    return ids, syms, np.asarray(gex, dtype=bool)


def mtx_header(path: Path) -> dict[str, Any]:
    with gzip.open(path, "rt") as f:
        banner = f.readline().strip()
        n = 1
        line = f.readline()
        while line.startswith("%"):
            n += 1
            line = f.readline()
        rows, cols, nnz = (int(x) for x in line.split())
    parts = banner.split()
    return {"banner": banner, "format": parts[2] if len(parts) > 2 else None,
            "field": parts[3] if len(parts) > 3 else None, "n_rows": rows, "n_cols": cols, "nnz": nnz,
            "header_lines": n + 1}


def read_mtx_csr(path: Path, keep_rows: np.ndarray, n_cols: int, chunksize: int = 20_000_000) -> dict[str, Any]:
    """Stream a features × cells MatrixMarket file into a cells × kept-features CSR.

    Returns data (int64), indices (int64 column = rank among kept rows), indptr, the per-cell sum over the dropped
    rows, and the proofs (integral, non-negative, nnz). Duplicated coordinates raise."""
    import pandas as pd

    hdr = mtx_header(path)
    if hdr["format"] != "coordinate" or hdr["field"] != "integer":
        raise ValueError(f"{path.name}: expected a 'coordinate integer' MatrixMarket file, got {hdr['banner']!r}")
    if hdr["n_rows"] != len(keep_rows) or hdr["n_cols"] != n_cols:
        raise ValueError(f"{path.name}: {hdr['n_rows']}x{hdr['n_cols']} != features {len(keep_rows)} x barcodes {n_cols}")
    col_of = np.full(len(keep_rows), -1, dtype=np.int64)
    col_of[keep_rows] = np.arange(int(keep_rows.sum()))
    cells, genes, vals = [], [], []
    dropped = np.zeros(n_cols, dtype=np.int64)
    n = 0
    vmax = 0
    for ch in pd.read_csv(path, sep=" ", header=None, skiprows=hdr["header_lines"], chunksize=chunksize,
                          dtype={0: np.int64, 1: np.int64, 2: np.float64}, engine="c"):
        r, c, v = ch[0].to_numpy(), ch[1].to_numpy(), ch[2].to_numpy()
        if len(r) and (r.min() < 1 or r.max() > hdr["n_rows"] or c.min() < 1 or c.max() > n_cols):
            raise ValueError(f"{path.name}: index out of the declared range")
        if len(v) and (not np.all(v == np.rint(v)) or v.min() < 0):
            raise ValueError(f"{path.name}: non-integer or negative counts (not raw UMI counts)")
        vi = np.rint(v).astype(np.int64)
        if len(vi):
            vmax = max(vmax, int(vi.max()))
        k = keep_rows[r - 1]
        dropped += np.bincount(c[~k] - 1, weights=vi[~k], minlength=n_cols).astype(np.int64)
        cells.append((c[k] - 1).astype(np.int32))
        genes.append(col_of[r[k] - 1].astype(np.int32))
        vals.append(vi[k].astype(np.int32 if vmax < 2 ** 31 else np.int64))
        n += len(v)
    if n != hdr["nnz"]:
        raise ValueError(f"{path.name}: {n} entries != declared nnz {hdr['nnz']}")
    cell = np.concatenate(cells) if cells else np.zeros(0, np.int32)
    gene = np.concatenate(genes) if genes else np.zeros(0, np.int32)
    val = np.concatenate(vals) if vals else np.zeros(0, np.int64)
    del cells, genes, vals
    # cellranger writes column-major order already; sort only when it is not (cells major, genes ascending)
    if len(cell) > 1 and not (np.all(cell[1:] >= cell[:-1])
                              and np.all((cell[1:] != cell[:-1]) | (gene[1:] > gene[:-1]))):
        order = np.lexsort((gene, cell))
        cell, gene, val = cell[order], gene[order], val[order]
        del order
    if len(cell) > 1:
        same = (cell[1:] == cell[:-1]) & (gene[1:] == gene[:-1])
        if same.any():
            raise ValueError(f"{path.name}: {int(same.sum())} duplicated (feature, cell) coordinates")
    keep = val != 0  # explicit zeros are not stored
    cell, gene, val = cell[keep], gene[keep], val[keep]
    indptr = np.concatenate([[0], np.cumsum(np.bincount(cell, minlength=n_cols))]).astype(np.int64)
    return {"data": val, "indices": gene, "indptr": indptr, "dropped_row_sum": dropped, "nnz_file": n,
            "max_value": vmax, "header": hdr}


def csr_row_sums(indptr: np.ndarray, data: np.ndarray) -> np.ndarray:
    """Exact integer row sums of a CSR (int64 cumulative sums; no float rounding)."""
    cs = np.concatenate([[0], np.cumsum(data, dtype=np.int64)])
    return cs[indptr[1:]] - cs[indptr[:-1]]


# ---------------------------------------------------------------------------------------- design columns

def _num(x: Any) -> float:
    try:
        return float(x)
    except (TypeError, ValueError):
        return float("nan")


def _is_ctrl(s: str) -> bool:
    return bool(CONTROL_RE.search(s or ""))


def single_guide_columns(gi: str, *, strength_from: str | None) -> dict[str, str]:
    """D08 exp1-5 ``sgATP5B`` / ``sgNegCtrl2``; D09 ``GNB2L1_GNB2L1_+_180670873.23-P1P2_13`` /
    ``neg_ctrl_non-targeting_00028``."""
    if not gi:
        return {"perturbation": "", "construct": "", "strength": ""}
    if _is_ctrl(gi):
        return {"perturbation": "control", "construct": gi.replace("+", "p"), "strength": ""}
    if strength_from == "jost_sgrna":
        gene, _, sg = gi.partition("_")
        return {"perturbation": gene, "construct": gi.replace("+", "p"), "strength": sg.replace("+", "p")}
    sym = gi[2:] if gi.startswith("sg") else gi
    return {"perturbation": sym, "construct": gi, "strength": ""}


def gene_pair_columns(r: dict[str, str]) -> dict[str, str]:
    """D08 exp6: order-free gene-level arm. ``gene_X`` names the gene (a second sgRNA of the same gene is the same
    gene), ``target_X`` its Ensembl ID ('Non-Targeting' for controls)."""
    comps = []
    for side in ("A", "B"):
        g, t = r.get(f"gene_{side}", "") or "", r.get(f"target_{side}", "") or ""
        if not g and not t:
            return {"perturbation": "", "perturbation_ensembl": "", "construct": "", "guide_pair": ""}
        if _is_ctrl(g) or _is_ctrl(t):
            continue
        comps.append((re.sub(r"_\d+$", "", g), t))
    comps = sorted(set(comps))
    if len({c[0] for c in comps}) != len(comps):
        raise ValueError(f"one gene with two Ensembl IDs in {r}")
    pert = "+".join(c[0] for c in comps) if comps else "control"
    guides = "|".join(sorted([r.get("A", "") or "", r.get("B", "") or ""]))
    return {"perturbation": pert, "perturbation_ensembl": "+".join(c[1] for c in comps), "construct": pert,
            "guide_pair": guides}


def multiplex_columns(r: dict[str, str]) -> dict[str, str]:
    """D08 exp7/exp8: ``gene`` + ``type``; vectors whose gene is non-targeting (types control_posA/posB) are
    controls. Single-guide (gene + non-targeting partner) and same-gene dual-guide vectors are distinct constructs
    of one intervention."""
    gene, typ, tgt = r.get("gene", "") or "", r.get("type", "") or "", r.get("target", "") or ""
    if not gene:
        return {"perturbation": "", "perturbation_ensembl": "", "construct": "", "guide_pair": "", "vector_kind": ""}
    guides = "|".join(sorted([r.get("sgID_A", "") or "", r.get("sgID_B", "") or ""]))
    if _is_ctrl(gene) or typ.startswith("control_pos"):
        return {"perturbation": "control", "perturbation_ensembl": "", "construct": f"control|{typ}",
                "guide_pair": guides, "vector_kind": "control"}
    kind = "single_guide" if "control" in typ else "dual_guide"
    return {"perturbation": gene, "perturbation_ensembl": tgt, "construct": f"{gene}|{typ}", "guide_pair": guides,
            "vector_kind": kind}


DESIGNS = ("single_guide", "gene_pair", "multiplex_single_gene")


def import_geo10x_v3(mtx: Path, barcodes: Path, features: Path, identities: Path, out: Path, *, design: str,
                     gemgroup_map: dict[int, str] | None = None, gemgroup_column: str | None = None,
                     strength_from: str | None = None) -> dict[str, Any]:
    import csv

    import h5py

    if design not in DESIGNS:
        raise ValueError(f"unknown design {design!r}")
    with gzip.open(barcodes, "rt") as f:
        bcs = [ln.rstrip("\n") for ln in f]
    fids, fsyms, gex = read_features(features)
    m = read_mtx_csr(mtx, gex, len(bcs))
    n_cells, n_genes = len(bcs), int(gex.sum())
    ident: dict[str, dict[str, str]] = {}
    with gzip.open(identities, "rt") as f:
        rd = csv.DictReader(f)
        cols = list(rd.fieldnames or [])
        for r in rd:
            if r["cell_barcode"] in ident:
                raise ValueError(f"duplicate identity row for {r['cell_barcode']}")
            ident[r["cell_barcode"]] = r
    rows = [ident.get(b) for b in bcs]
    gem = np.array([int(b.rsplit("-", 1)[1]) for b in bcs], dtype=np.int64)
    obs: dict[str, Any] = {"gemgroup": gem}
    if gemgroup_map is not None:
        unknown = sorted(set(gem.tolist()) - set(gemgroup_map))
        if unknown:
            raise ValueError(f"gem groups {unknown} have no declared {gemgroup_column or 'label'}")
        obs[gemgroup_column or "platform"] = np.array([gemgroup_map[g] for g in gem], dtype=object)
    obs["has_identity"] = np.array([r is not None for r in rows], dtype=bool)
    obs["guide_identity"] = np.array([(r or {}).get("guide_identity", "") or "" for r in rows], dtype=object)
    obs["good_coverage"] = np.array([str((r or {}).get("good_coverage", "")).lower() in ("true", "1", "1.0")
                                     for r in rows], dtype=bool)
    nc = [_num((r or {}).get("number_of_cells")) for r in rows]
    obs["number_of_cells"] = np.array([int(x) if x == x and float(x).is_integer() else -1 for x in nc],
                                      dtype=np.int64)  # '1' and '1.0' normalize to 1; missing -> -1
    for c in ("read_count", "UMI_count", "coverage"):
        if c in cols:  # guide-capture metrics of the identity call (not transcript library size)
            obs[f"guide_{c.lower()}"] = np.array([_num((r or {}).get(c)) for r in rows], dtype=np.float64)
    if design == "single_guide":
        dc = [single_guide_columns((r or {}).get("guide_identity", "") or "", strength_from=strength_from)
              for r in rows]
        keys = ["perturbation", "construct", "strength"]
    elif design == "gene_pair":
        dc = [gene_pair_columns(r) if r else gene_pair_columns({}) for r in rows]
        keys = ["perturbation", "perturbation_ensembl", "construct", "guide_pair"]
    else:
        dc = [multiplex_columns(r) if r else multiplex_columns({}) for r in rows]
        keys = ["perturbation", "perturbation_ensembl", "construct", "guide_pair", "vector_kind"]
    for k in keys:
        obs[k] = np.array([d[k] for d in dc], dtype=object)
    for c in ("type", "gene", "gene_A", "gene_B", "target", "target_A", "target_B", "sgID_A", "sgID_B", "A", "B"):
        if c in cols and f"id_{c}" not in obs:  # raw identity fields kept for provenance (string)
            obs[f"id_{c}"] = np.array([(r or {}).get(c, "") or "" for r in rows], dtype=object)
    obs["total_counts"] = csr_row_sums(m["indptr"], m["data"])
    obs["guide_capture_umi"] = m["dropped_row_sum"]
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp")
    data_dtype = np.uint16 if m["max_value"] <= 65535 else np.uint32
    with h5py.File(tmp, "w") as f:
        f.attrs["encoding-type"] = "anndata"
        f.attrs["encoding-version"] = "0.1.0"
        x = f.create_group("X")
        x.attrs["encoding-type"] = "csr_matrix"
        x.attrs["encoding-version"] = "0.1.0"
        x.attrs["shape"] = np.array([n_cells, n_genes])
        x.create_dataset("data", data=m["data"].astype(data_dtype))
        x.create_dataset("indices", data=m["indices"].astype(np.int32))
        x.create_dataset("indptr", data=m["indptr"])
        _frame(f, "obs", "cell_barcode", bcs, obs)
        _frame(f, "var", "gene_id", [fids[j] for j in np.flatnonzero(gex)],
               {"gene_symbol": np.array([fsyms[j] for j in np.flatnonzero(gex)], dtype=object)})
    tmp.replace(out)
    h = hashlib.sha256()
    with open(out, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 24), b""):
            h.update(b)
    n_ident = int(obs["has_identity"].sum())
    return {"out": str(out), "sha256": h.hexdigest(), "shape": [n_cells, n_genes], "nnz": int(len(m["data"])),
            "nnz_file": int(m["nnz_file"]), "max_count": int(m["max_value"]), "integral_nonnegative_proven": True,
            "n_features_file": len(fids), "n_non_gex_features_dropped": int((~gex).sum()),
            "non_gex_umi_total": int(m["dropped_row_sum"].sum()), "design": design,
            "gemgroup_counts": {int(k): int(v) for k, v in zip(*np.unique(gem, return_counts=True))},
            "cells_with_identity": n_ident, "identities_total": len(ident),
            "identities_not_in_barcodes": len(set(ident) - set(bcs))}
