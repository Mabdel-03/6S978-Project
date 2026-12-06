"""Canonical count store (plan A1): stream an author h5ad ONCE in contiguous row blocks into a
construct-sorted CSR store of raw integer counts.

Layout under ``$PE/canonical/<source_id>/<stem>/``::

    data.<u16|u32>   indices.u16|u32   indptr.i64      CSR in sorted row order
    row_sum.i64      n_detected.i32                    per-row (sorted order)
    obs.parquet      kept obs columns + ``src_row`` (original row index) + ``store_row``
    var.parquet      feature identifiers only (author per-gene statistics are dropped: all_lineage_derived)
    groups.parquet   sort key -> [start, stop) row range, n_cells
    manifest.json    source sha256, field map, dtypes, overflow/integrality proof, dropped columns, hashes

Pass 1 reads X sequentially and writes a file-order CSR to node-local scratch, proving integrality and
non-negativity on every stored value. Pass 2 gathers rows into sort order (reads scratch, not the h5ad).
Counts above 65535 switch the data dtype to uint32 for the whole store (recorded, never clipped).
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import time
from pathlib import Path
from typing import Any

import numpy as np

from ..access import ALL_LINEAGE_DERIVED_OBS_PREFIXES, ALL_LINEAGE_DERIVED_VAR_COLUMNS

STORE_VERSION = "pe-csr-1"


def _dec_array(a: np.ndarray) -> np.ndarray:
    if a.dtype.kind in "SO":
        return np.array([x.decode("utf-8") if isinstance(x, bytes) else str(x) for x in a], dtype=object)
    return a


def read_frame(g) -> tuple[dict[str, np.ndarray], str]:
    """anndata on-disk dataframe -> dict of decoded columns (categoricals expanded to values)."""
    import h5py

    idx_name = g.attrs.get("_index", "_index")
    idx_name = idx_name.decode() if isinstance(idx_name, bytes) else idx_name
    cols: dict[str, np.ndarray] = {}
    for c in g.keys():
        obj = g[c]
        if isinstance(obj, h5py.Group) and "categories" in obj:
            cats = _dec_array(obj["categories"][...])
            codes = obj["codes"][...].astype(np.int64)
            vals = np.empty(codes.shape[0], dtype=object)
            ok = codes >= 0
            vals[ok] = cats[codes[ok]]
            vals[~ok] = None
            cols[c] = vals
        elif isinstance(obj, h5py.Dataset):
            cols[c] = _dec_array(obj[...])
    return cols, idx_name


def _file_order_csr(f, scratch: Path, block_rows: int) -> dict[str, Any]:
    import h5py

    X = f["X"]
    dense = isinstance(X, h5py.Dataset)
    if dense:
        n, m = X.shape
    else:
        enc = X.attrs.get("encoding-type")
        enc = enc.decode() if isinstance(enc, bytes) else enc
        if enc != "csr_matrix":
            raise ValueError(f"unsupported X encoding {enc}")
        n, m = (int(x) for x in X.attrs["shape"])
        src_indptr = X["indptr"][...].astype(np.int64)
    idx_dtype = np.uint16 if m <= 65535 else np.uint32
    fd = open(scratch / "data.u32", "wb")
    fi = open(scratch / "indices", "wb")
    row_nnz = np.zeros(n, dtype=np.int64)
    row_sum = np.zeros(n, dtype=np.int64)
    vmax = 0
    t0 = time.time()
    for s in range(0, n, block_rows):
        e = min(n, s + block_rows)
        if dense:
            blk = X[s:e]
            rr, c = np.nonzero(blk)
            v = blk[rr, c]
            row_nnz[s:e] = np.bincount(rr, minlength=e - s)
        else:
            a, b = src_indptr[s], src_indptr[e]
            v = X["data"][a:b]
            c = X["indices"][a:b]
            rr = np.repeat(np.arange(e - s), np.diff(src_indptr[s:e + 1]))
            keep = v != 0  # explicit stored zeros are dropped
            v, c, rr = v[keep], c[keep], rr[keep]
            row_nnz[s:e] = np.bincount(rr, minlength=e - s)
        vf = v.astype(np.float64, copy=False)
        if vf.size and (not np.all(vf == np.rint(vf)) or vf.min() < 0):
            raise ValueError(f"non-integer or negative values in rows {s}:{e}: not raw counts")
        vi = np.rint(vf).astype(np.uint64)
        if vi.size:
            vmax = max(vmax, int(vi.max()))
            if vmax > np.iinfo(np.uint32).max:
                raise ValueError("count exceeds uint32")
        row_sum[s:e] = np.rint(np.bincount(rr, weights=vi.astype(np.float64), minlength=e - s)).astype(np.int64)
        vi.astype(np.uint32).tofile(fd)
        np.asarray(c, dtype=idx_dtype).tofile(fi)
        if (s // block_rows) % 50 == 0:
            print(f"[csr] pass1 rows {e}/{n} ({time.time() - t0:.0f}s)", flush=True)
    fd.close()
    fi.close()
    return {"n": int(n), "m": int(m), "dense_source": bool(dense), "row_nnz": row_nnz, "row_sum": row_sum,
            "vmax": vmax, "idx_dtype": np.dtype(idx_dtype).name, "pass1_s": round(time.time() - t0, 1)}


def _sha_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def build_store(h5ad: Path, out_dir: Path, *, source_id: str, source_sha256: str, sort_cols: list[str],
                keep_obs: list[str] | None = None, scratch_root: Path | None = None,
                block_rows: int = 4096) -> dict[str, Any]:
    import h5py
    import pandas as pd

    if out_dir.exists() and (out_dir / "manifest.json").exists():
        man = json.loads((out_dir / "manifest.json").read_text())
        if man.get("source_sha256") != source_sha256:
            raise RuntimeError(f"{out_dir} was built from different source bytes")
        return man
    staging = out_dir.with_name(out_dir.name + ".staging")
    shutil.rmtree(staging, ignore_errors=True)
    staging.mkdir(parents=True)
    scratch = Path(scratch_root or os.environ.get("TMPDIR", "/tmp")) / f"pe-csr-{os.getpid()}-{out_dir.name}"
    shutil.rmtree(scratch, ignore_errors=True)
    scratch.mkdir(parents=True)
    try:
        with h5py.File(h5ad, "r") as f:
            obs, obs_idx = read_frame(f["obs"])
            var, var_idx = read_frame(f["var"])
            p1 = _file_order_csr(f, scratch, block_rows)
        n, m = p1["n"], p1["m"]
        dropped_obs = sorted(c for c in obs if c.startswith(ALL_LINEAGE_DERIVED_OBS_PREFIXES))
        kept = [c for c in obs if c not in dropped_obs and (keep_obs is None or c in keep_obs or c == obs_idx)]
        obs_df = pd.DataFrame({c: obs[c] for c in kept})
        obs_df["src_row"] = np.arange(n, dtype=np.int64)
        missing = [c for c in sort_cols if c not in obs_df.columns]
        if missing:
            raise KeyError(f"sort columns {missing} not in obs")
        keys = [obs_df[c].astype(str).to_numpy() for c in reversed(sort_cols)]
        perm = np.lexsort([np.arange(n)] + keys)  # ties keep source order
        obs_sorted = obs_df.iloc[perm].reset_index(drop=True)
        obs_sorted["store_row"] = np.arange(n, dtype=np.int64)
        nnz_sorted = p1["row_nnz"][perm]
        indptr = np.concatenate([[0], np.cumsum(nnz_sorted)]).astype(np.int64)
        src_indptr = np.concatenate([[0], np.cumsum(p1["row_nnz"])]).astype(np.int64)
        total = int(indptr[-1])
        dtype = np.uint16 if p1["vmax"] <= 65535 else np.uint32
        idx_dtype = np.dtype(p1["idx_dtype"])
        src_data = np.memmap(scratch / "data.u32", dtype=np.uint32, mode="r", shape=(total,)) if total else None
        src_idx = np.memmap(scratch / "indices", dtype=idx_dtype, mode="r", shape=(total,)) if total else None
        dname = f"data.{np.dtype(dtype).name}"
        iname = f"indices.{idx_dtype.name}"
        out_data = np.memmap(staging / dname, dtype=dtype, mode="w+", shape=(max(total, 1),))
        out_idx = np.memmap(staging / iname, dtype=idx_dtype, mode="w+", shape=(max(total, 1),))
        t0 = time.time()
        step = 20000
        for s in range(0, n, step):
            rows = perm[s:s + step]
            pos = indptr[s]
            for r in rows:
                a, b = src_indptr[r], src_indptr[r + 1]
                k = b - a
                if k:
                    out_data[pos:pos + k] = src_data[a:b]
                    out_idx[pos:pos + k] = src_idx[a:b]
                pos += k
            if (s // step) % 25 == 0:
                print(f"[csr] pass2 rows {min(n, s + step)}/{n} ({time.time() - t0:.0f}s)", flush=True)
        out_data.flush()
        out_idx.flush()
        del out_data, out_idx, src_data, src_idx
        indptr.tofile(staging / "indptr.int64")
        p1["row_sum"][perm].astype(np.int64).tofile(staging / "row_sum.int64")
        nnz_sorted.astype(np.int32).tofile(staging / "n_detected.int32")
        obs_sorted.to_parquet(staging / "obs.parquet", index=False)
        dropped_var = sorted(c for c in var if c in ALL_LINEAGE_DERIVED_VAR_COLUMNS)
        var_df = pd.DataFrame({c: var[c] for c in var if c not in dropped_var})
        var_df.to_parquet(staging / "var.parquet", index=False)
        gkey = obs_sorted[sort_cols].astype(str).agg("\x1f".join, axis=1).to_numpy()
        change = np.flatnonzero(np.r_[True, gkey[1:] != gkey[:-1]])
        stops = np.r_[change[1:], n]
        groups = pd.DataFrame({c: obs_sorted[c].astype(str).to_numpy()[change] for c in sort_cols})
        groups["start"], groups["stop"] = change.astype(np.int64), stops.astype(np.int64)
        groups["n_cells"] = groups["stop"] - groups["start"]
        groups.to_parquet(staging / "groups.parquet", index=False)
        files = {p.name: {"sha256": _sha_file(p), "bytes": p.stat().st_size} for p in sorted(staging.iterdir())}
        man = {"store_version": STORE_VERSION, "source_id": source_id, "source_file": str(h5ad),
               "source_sha256": source_sha256, "n_cells": n, "n_features": m, "nnz": total,
               "data_dtype": np.dtype(dtype).name, "indices_dtype": idx_dtype.name, "max_count": int(p1["vmax"]),
               "uint16_overflow": bool(p1["vmax"] > 65535), "integral_nonnegative_proven": True,
               "dense_source": p1["dense_source"], "sort_cols": sort_cols, "obs_index": obs_idx, "var_index": var_idx,
               "kept_obs": kept, "dropped_obs_all_lineage_derived": dropped_obs,
               "dropped_var_all_lineage_derived": dropped_var, "n_groups": int(len(groups)),
               "timing_s": {"pass1": p1["pass1_s"], "pass2": round(time.time() - t0, 1)}, "files": files}
        (staging / "manifest.json").write_text(json.dumps(man, indent=1, sort_keys=True, default=str))
        if out_dir.exists():
            shutil.rmtree(out_dir)
        os.replace(staging, out_dir)
        for p in out_dir.iterdir():
            os.chmod(p, 0o444)
        return man
    finally:
        shutil.rmtree(scratch, ignore_errors=True)


class CSRStore:
    """Read-only accessor used by effect computation (counts never leave integer form here)."""

    def __init__(self, path: Path):
        import pandas as pd

        self.path = Path(path)
        self.manifest = json.loads((self.path / "manifest.json").read_text())
        m = self.manifest
        self.n, self.m = m["n_cells"], m["n_features"]
        self.indptr = np.fromfile(self.path / "indptr.int64", dtype=np.int64)
        nnz = max(m["nnz"], 1)
        self.data = np.memmap(self.path / f"data.{m['data_dtype']}", dtype=m["data_dtype"], mode="r", shape=(nnz,))
        self.indices = np.memmap(self.path / f"indices.{m['indices_dtype']}", dtype=m["indices_dtype"], mode="r",
                                 shape=(nnz,))
        self.row_sum = np.fromfile(self.path / "row_sum.int64", dtype=np.int64)
        self.obs = pd.read_parquet(self.path / "obs.parquet")
        self.var = pd.read_parquet(self.path / "var.parquet")
        self.groups = pd.read_parquet(self.path / "groups.parquet")

    def rows_dense(self, start: int, stop: int, dtype=np.float32) -> np.ndarray:
        a, b = self.indptr[start], self.indptr[stop]
        out = np.zeros((stop - start, self.m), dtype=dtype)
        rr = np.repeat(np.arange(stop - start), np.diff(self.indptr[start:stop + 1]))
        out[rr, self.indices[a:b].astype(np.int64)] = self.data[a:b]
        return out

    def take_dense(self, rows: np.ndarray, dtype=np.float32) -> np.ndarray:
        out = np.zeros((len(rows), self.m), dtype=dtype)
        for i, r in enumerate(rows):
            a, b = self.indptr[r], self.indptr[r + 1]
            out[i, self.indices[a:b].astype(np.int64)] = self.data[a:b]
        return out
