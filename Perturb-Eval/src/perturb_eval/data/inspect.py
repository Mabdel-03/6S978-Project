"""Schema inspection of acquired h5ad files with h5py only (spec §5.4: do not assume X holds raw counts).

Records the X encoding, dtype and shape; raw/layers presence; obs/var columns with dtypes, category counts
and a few example values; an integrality and non-negativity check on evenly spaced row blocks (not just the
head of the file); and feature-identifier columns, so the field map can be written from evidence.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np


def _dec(x: Any) -> Any:
    if isinstance(x, bytes):
        return x.decode("utf-8", "replace")
    if isinstance(x, np.generic):
        return x.item()
    return x


def _col_summary(g, name: str) -> dict[str, Any]:
    import h5py

    obj = g[name]
    out: dict[str, Any] = {}
    legacy = g["__categories"] if "__categories" in g else None
    if legacy is not None and name in legacy and isinstance(obj, h5py.Dataset):
        cats = legacy[name][...]
        codes = obj[...].astype(np.int64)
        cnt = np.bincount(codes + 1, minlength=len(cats) + 1)
        nz = cnt[1:]
        return {"kind": "categorical_legacy", "n_categories": int(len(cats)), "n_rows": int(codes.shape[0]),
                "examples": [_dec(c) for c in cats[:8]], "n_missing": int(cnt[0]),
                "count_min_max_median": [int(nz.min()), int(nz.max()), float(np.median(nz))] if len(nz) else None}
    if isinstance(obj, h5py.Group) and "categories" in obj:
        cats = obj["categories"][...]
        codes = obj["codes"]
        out.update(kind="categorical", n_categories=int(len(cats)), n_rows=int(codes.shape[0]),
                   examples=[_dec(c) for c in cats[:8]])
        cnt = np.bincount(codes[...].astype(np.int64) + 1, minlength=len(cats) + 1)
        out["n_missing"] = int(cnt[0])
        nz = cnt[1:]
        out["count_min_max_median"] = [int(nz.min()) if len(nz) else 0, int(nz.max()) if len(nz) else 0,
                                       float(np.median(nz)) if len(nz) else 0.0]
    elif isinstance(obj, h5py.Dataset):
        out.update(kind="array", dtype=str(obj.dtype), shape=list(obj.shape))
        sample = obj[: min(5, obj.shape[0])] if obj.shape else obj[()]
        out["examples"] = [_dec(v) for v in np.atleast_1d(sample)][:5]
        if obj.dtype.kind in "fiu" and obj.shape and obj.shape[0] > 0:
            v = obj[...]
            out["min_max"] = [float(np.nanmin(v)), float(np.nanmax(v))]
    else:
        out.update(kind=type(obj).__name__, keys=list(obj.keys())[:10])
    return out


def _frame(g) -> dict[str, Any]:
    attrs = {k: _dec(v) for k, v in g.attrs.items() if k in ("_index", "encoding-type", "column-order")}
    cols = [c for c in g.keys() if c != "__categories"]
    idx_name = attrs.get("_index", "_index")
    return {"attrs": {k: (list(map(_dec, v)) if isinstance(v, np.ndarray) else v) for k, v in attrs.items()},
            "columns": {c: _col_summary(g, c) for c in cols if c != idx_name},
            "index": _col_summary(g, idx_name) if idx_name in g else None}


def _matrix(f, path: str, n_blocks: int = 8, block_rows: int = 256) -> dict[str, Any]:
    import h5py

    obj = f[path]
    out: dict[str, Any] = {"path": path}
    if isinstance(obj, h5py.Dataset):
        n, m = obj.shape
        out.update(encoding="dense", dtype=str(obj.dtype), shape=[int(n), int(m)], chunks=obj.chunks)
        starts = np.linspace(0, max(0, n - block_rows), n_blocks).astype(int)
        blocks = [obj[s:s + block_rows] for s in starts]
        vals = np.concatenate([b.ravel() for b in blocks])
    else:
        enc = _dec(obj.attrs.get("encoding-type"))
        shape = [int(x) for x in obj.attrs.get("shape", obj.attrs.get("h5sparse_shape", [0, 0]))]
        data = obj["data"]
        out.update(encoding=enc, dtype=str(data.dtype), shape=shape, nnz=int(data.shape[0]))
        k = data.shape[0]
        starts = np.linspace(0, max(0, k - 200_000), n_blocks).astype(int)
        vals = np.concatenate([data[s:s + 200_000] for s in starts]) if k else np.zeros(0)
    vals = vals.astype(np.float64, copy=False)
    out["sample_values"] = int(vals.size)
    out["integral"] = bool(np.all(vals == np.round(vals))) if vals.size else None
    out["nonnegative"] = bool(np.all(vals >= 0)) if vals.size else None
    out["sample_max"] = float(vals.max()) if vals.size else None
    out["sample_frac_zero"] = float(np.mean(vals == 0)) if vals.size else None
    return out


def inspect_h5ad(path: Path) -> dict[str, Any]:
    import h5py

    with h5py.File(path, "r") as f:
        rep: dict[str, Any] = {"file": str(path), "top_level": sorted(f.keys()),
                               "encoding": _dec(f.attrs.get("encoding-type")),
                               "encoding_version": _dec(f.attrs.get("encoding-version"))}
        rep["X"] = _matrix(f, "X")
        rep["raw"] = None
        if "raw" in f:
            rep["raw"] = {"keys": sorted(f["raw"].keys())}
            if "X" in f["raw"]:
                rep["raw"]["X"] = _matrix(f, "raw/X")
            if "var" in f["raw"]:
                rep["raw"]["var"] = _frame(f["raw"]["var"])
        rep["layers"] = {k: _matrix(f, f"layers/{k}") for k in f["layers"].keys()} if "layers" in f else {}
        rep["obs"] = _frame(f["obs"])
        rep["var"] = _frame(f["var"])
        rep["uns_keys"] = sorted(f["uns"].keys()) if "uns" in f else []
        rep["obsm_keys"] = sorted(f["obsm"].keys()) if "obsm" in f else []
    return rep


def inspect_all(root: Path, out_dir: Path) -> dict[str, str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    written = {}
    for p in sorted((root / "raw").rglob("*.h5ad")):
        if p.name.startswith("."):
            continue
        dest = out_dir / f"{p.parent.name}__{p.name}.inspect.json"
        if dest.exists():
            written[str(p)] = str(dest)
            continue
        print(f"[inspect] {p}", flush=True)
        rep = inspect_h5ad(p)
        dest.write_text(json.dumps(rep, indent=1, sort_keys=True, default=str))
        written[str(p)] = str(dest)
    return written
