"""Tahoe-100M frozen subset R-D11-1 -> one anndata-encoded h5 per cell line (GX-b; D11).

The 1,293 acquired shards (126.7 GB) are never loaded whole. Two deterministic phases:

1. **bucket** (``bucket_part``; one job per contiguous shard range): each shard's bytes are re-hashed and must equal
   the acquisition receipt (and the receipt must equal ``locks/sources.lock.json``): a mismatch is a hard stop.
   Row groups are streamed; rows of plates outside the frozen selection (boundary shards) are dropped and counted.
   Every row must start with the CLS marker (token 1, value < 0), which is removed; every other value must be a
   non-negative integer (explicit stored zeros are dropped and counted, exactly as ``csr_store`` drops them; a
   fractional or negative value is a hard stop) and every token must be in the pinned ``gene_metadata`` map; tokens
   must be unique within a row (they are sorted if needed, never summed). Each kept row is joined to ``obs_metadata`` by
   ``BARCODE_SUB_LIB_ID`` (``pass_filter`` must be ``full``; plate/sample/drug/cell line must agree with the shard)
   and to ``sample_metadata`` (dose); only design columns and the publisher library size ``tscp_count`` are read
   from ``obs_metadata`` (S/G2M scores, phase, gene/read counts and mito fraction are never read).
   Rows go to one CSR bucket per cell line (indices = column in ``gene_metadata`` token order).
2. **assemble** (``assemble_cell_line``): the buckets of one cell line from every part, in part (= shard) order,
   become one h5 with a csr ``X`` and new-style anndata frames, which ``csr_store.build_store`` turns into the
   canonical store exactly as for every other source.

Dose: Tahoe gives µM (0.05, 0.5, 5); the canonical unit is nM (``dose_nM`` = µM × 1000, exact for these values).
The vehicle is ``DMSO_TF`` (dose 0); drug names are whitespace-stripped ('Erdafitinib ' / 'Selinexor ').
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import re
from pathlib import Path
from typing import Any

import numpy as np

EXPR = "tahoe_expression_R-D11-1"
META = "tahoe_metadata"
CLS_TOKEN = 1
SHARD_COLUMNS = ["genes", "expressions", "drug", "sample", "BARCODE_SUB_LIB_ID", "cell_line_id", "plate",
                 "pubchem_cid"]
OBS_META_COLUMNS = ["BARCODE_SUB_LIB_ID", "plate", "sample", "drug", "cell_line", "pass_filter", "tscp_count"]
_DOSE_RE = re.compile(r"\(\s*'(?P<drug>.*?)'\s*,\s*(?P<conc>[-+0-9.eE]+)\s*,\s*'(?P<unit>[^']*)'\s*\)")


class TahoeHardStop(RuntimeError):
    """Checksum / inventory mismatch or a non-integer count: stop the source (spec hard stop)."""


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


# ------------------------------------------------------------------------------------------ receipts and design

def load_receipts(root: Path, lock: dict[str, Any] | None) -> tuple[dict[str, Any], dict[str, Any]]:
    """The two D11 receipts, each required to have all checks true and to equal its lock entry (files + selection)."""
    out = []
    for name in (EXPR, META):
        p = root / "raw" / "_receipts" / f"D11__{name}.json"
        rec = json.loads(p.read_text())
        bad = {k: v for k, v in (rec.get("checks") or {}).items() if v is not True}
        if bad or not rec.get("files"):
            raise TahoeHardStop(f"D11/{name}: receipt checks failed {bad}")
        if lock is not None:
            le = (lock.get("entries") or {}).get(f"D11/{name}")
            if le is None or le.get("files") != rec.get("files") or le.get("selection_sha256") != rec.get("selection_sha256"):
                raise TahoeHardStop(f"D11/{name}: receipt differs from locks/sources.lock.json")
        out.append(rec)
    return out[0], out[1]


def verified_metadata(root: Path, meta_rec: dict[str, Any], rel: str) -> Path:
    p = root / "raw" / "D11" / META / rel
    want = meta_rec["files"][rel]["sha256"]
    if sha256_file(p) != want:
        raise TahoeHardStop(f"{rel}: sha256 differs from the receipt")
    return p


def parse_drugname_drugconc(s: str) -> list[tuple[str, float, str]]:
    return [(m.group("drug"), float(m.group("conc")), m.group("unit")) for m in _DOSE_RE.finditer(str(s))]


def sample_design(sample_meta) -> dict[str, tuple[str, str, float]]:
    """sample -> (plate, stripped drug, dose in nM). Every chosen well holds exactly one compound in µM."""
    out = {}
    for r in sample_meta.itertuples(index=False):
        comps = parse_drugname_drugconc(r.drugname_drugconc)
        if len(comps) != 1:
            raise TahoeHardStop(f"{r.sample}: {len(comps)} components (single-compound wells expected)")
        drug, conc, unit = comps[0]
        if unit != "uM":
            raise TahoeHardStop(f"{r.sample}: dose unit {unit!r} (uM expected)")
        if drug.strip() != str(r.drug).strip():
            raise TahoeHardStop(f"{r.sample}: drugname_drugconc {drug!r} != drug {r.drug!r}")
        out[str(r.sample)] = (str(r.plate), str(r.drug).strip(), round(conc * 1000.0, 6))
    return out


def token_map(gene_meta) -> tuple[np.ndarray, int]:
    """token id -> column (gene_metadata order sorted by token id); -1 for unknown tokens."""
    gm = gene_meta.sort_values("token_id").reset_index(drop=True)
    if not gm.token_id.is_unique or not gm.ensembl_id.is_unique:
        raise TahoeHardStop("gene_metadata token or Ensembl IDs are not unique")
    lut = np.full(int(gm.token_id.max()) + 1, -1, dtype=np.int64)
    lut[gm.token_id.to_numpy()] = np.arange(len(gm))
    return lut, len(gm)


def part_shards(files: list[str], part: int, n_parts: int) -> list[str]:
    """Contiguous shard ranges (shards are plate-contiguous, so a part touches few plates)."""
    k, r = divmod(len(files), n_parts)
    a = part * k + min(part, r)
    b = a + k + (1 if part < r else 0)
    return files[a:b]


# ------------------------------------------------------------------------------------------ row-group parsing

def parse_row_group(t, lut: np.ndarray, plates: set[str]) -> dict[str, Any]:
    """Validate and convert one row group. Returns kept rows' CSR (cells × columns) + design columns."""
    import pyarrow as pa

    g = t.column("genes").combine_chunks()
    e = t.column("expressions").combine_chunks()
    go = g.offsets.to_numpy().astype(np.int64)
    eo = e.offsets.to_numpy().astype(np.int64)
    if not np.array_equal(go, eo):
        raise TahoeHardStop("genes/expressions list offsets differ")
    gv = g.values.to_numpy().astype(np.int64)
    ev = e.values.to_numpy()
    n = t.num_rows
    lens = np.diff(go)
    if (lens < 1).any():
        raise TahoeHardStop("row without the CLS marker")
    first = go[:-1]
    if not (np.all(gv[first] == CLS_TOKEN) and np.all(ev[first] < 0)):
        raise TahoeHardStop("a row does not start with the CLS marker (token 1, negative value)")
    plate = np.asarray(t.column("plate").to_pylist(), dtype=object)
    keep_row = np.array([p in plates for p in plate], dtype=bool)
    body = np.ones(len(gv), dtype=bool)
    body[first] = False
    row_of = np.repeat(np.arange(n), lens)
    sel = body & keep_row[row_of]
    v_all = ev[sel].astype(np.float64)
    if v_all.size and (not np.all(v_all == np.rint(v_all)) or v_all.min() < 0):
        raise TahoeHardStop("non-integer or negative count in the expression values")
    nz = v_all != 0  # explicit stored zeros (integral): dropped and counted, as csr_store drops them
    n_zero = int((~nz).sum())
    sel[np.flatnonzero(sel)[~nz]] = False
    v = v_all[nz]
    tok = gv[sel]
    if tok.size and (tok.max() >= len(lut) or tok.min() < 0 or (lut[tok] < 0).any()):
        raise TahoeHardStop("gene token outside the pinned gene_metadata map")
    col = lut[tok]
    rr = row_of[sel]
    kept_rows = np.flatnonzero(keep_row)
    new_row = np.full(n, -1, dtype=np.int64)
    new_row[kept_rows] = np.arange(len(kept_rows))
    rr = new_row[rr]
    if col.size > 1:
        same_row = rr[1:] == rr[:-1]
        if not np.all(~same_row | (col[1:] > col[:-1])):
            order = np.lexsort((col, rr))
            rr, col, v = rr[order], col[order], v[order]
            same_row = rr[1:] == rr[:-1]
            if np.any(same_row & (col[1:] == col[:-1])):
                raise TahoeHardStop("duplicated gene token within a row")
    vi = np.rint(v).astype(np.int64)
    indptr = np.concatenate([[0], np.cumsum(np.bincount(rr, minlength=len(kept_rows)))]).astype(np.int64)
    cs = np.concatenate([[0], np.cumsum(vi)])
    row_sum = cs[indptr[1:]] - cs[indptr[:-1]]
    cols = {c: np.asarray(t.column(c).to_pylist(), dtype=object)[kept_rows]
            for c in ("drug", "sample", "BARCODE_SUB_LIB_ID", "cell_line_id", "plate", "pubchem_cid")}
    dropped = {}
    for p in plate[~keep_row]:
        dropped[p] = dropped.get(p, 0) + 1
    del pa
    return {"indptr": indptr, "indices": col.astype(np.int64), "data": vi, "row_sum": row_sum,
            "rows_in_group": np.flatnonzero(keep_row), "cols": cols, "dropped": dropped,
            "vmax": int(vi.max()) if vi.size else 0, "n_rows": n, "explicit_zeros": n_zero}


def _obs_meta_for_plates(path: Path, plates: list[str]):
    import pyarrow.parquet as pq

    t = pq.read_table(path, columns=OBS_META_COLUMNS, filters=[("plate", "in", sorted(plates))])
    df = t.to_pandas()
    for c in ("cell_line", "pass_filter"):
        df[c] = df[c].astype(str)
    df = df.set_index("BARCODE_SUB_LIB_ID")
    if not df.index.is_unique:
        raise TahoeHardStop("obs_metadata BARCODE_SUB_LIB_ID is not unique on the selected plates")
    return df


def bucket_part(root: Path, part: int, n_parts: int, out_dir: Path, *, lock: dict[str, Any] | None,
                plates: list[str], log_every: int = 10) -> dict[str, Any]:
    """Phase 1 for one contiguous shard range. Writes ``<out_dir>/part<k>/<cellosaurus>.{npz,obs.parquet}`` and a
    ``part<k>.json`` manifest (written last: its presence marks the part complete)."""
    import pandas as pd
    import pyarrow as pa
    import pyarrow.parquet as pq

    expr_rec, meta_rec = load_receipts(root, lock)
    files = sorted(expr_rec["files"])
    mine = part_shards(files, part, n_parts)
    gm = pd.read_parquet(verified_metadata(root, meta_rec, "metadata/gene_metadata.parquet"))
    lut, n_genes = token_map(gm)
    sm = pd.read_parquet(verified_metadata(root, meta_rec, "metadata/sample_metadata.parquet"))
    design = sample_design(sm)
    obs_meta_path = verified_metadata(root, meta_rec, "metadata/obs_metadata.parquet")
    pset = set(plates)
    pdir = out_dir / f"part{part:03d}"
    pdir.mkdir(parents=True, exist_ok=True)
    buckets: dict[str, dict[str, list]] = {}
    shard_rep = []
    # plates this part touches, from the shards' footer statistics (no data pages): obs_metadata is read once
    part_plates: set[str] = set()
    for rel in mine:
        md = pq.ParquetFile(root / "raw" / "D11" / EXPR / rel).metadata
        j = [md.schema.column(i).path for i in range(md.num_columns)].index("plate")
        for i in range(md.num_row_groups):
            st = md.row_group(i).column(j).statistics
            if st is None or not st.has_min_max:
                part_plates |= pset
                break
            part_plates |= {p for p in pset if str(st.min) <= p <= str(st.max)}
    om = _obs_meta_for_plates(obs_meta_path, sorted(part_plates)) if part_plates else None
    vmax = 0
    for k, rel in enumerate(mine):
        p = root / "raw" / "D11" / EXPR / rel
        raw = p.read_bytes()
        got = sha256_bytes(raw)
        if got != expr_rec["files"][rel]["sha256"] or len(raw) != expr_rec["files"][rel]["bytes"]:
            raise TahoeHardStop(f"{rel}: sha256/bytes differ from the receipt")
        pf = pq.ParquetFile(pa.BufferReader(raw))
        rows_total, rows_kept, dropped, zeros = 0, 0, {}, 0
        base = 0
        for i in range(pf.metadata.num_row_groups):
            t = pf.read_row_group(i, columns=SHARD_COLUMNS)
            r = parse_row_group(t, lut, pset)
            rows_total += r["n_rows"]
            zeros += r["explicit_zeros"]
            for pl, c in r["dropped"].items():
                dropped[pl] = dropped.get(pl, 0) + c
            nk = len(r["rows_in_group"])
            if nk:
                if om is None or not set(r["cols"]["plate"]) <= part_plates:
                    raise TahoeHardStop(f"{rel}: row-group plate outside its footer statistics")
                ids = r["cols"]["BARCODE_SUB_LIB_ID"]
                j = om.reindex(ids)
                if j["tscp_count"].isna().any():
                    raise TahoeHardStop(f"{rel}: {int(j['tscp_count'].isna().sum())} cells absent from obs_metadata")
                for c_shard, c_meta in (("plate", "plate"), ("sample", "sample"), ("drug", "drug"),
                                        ("cell_line_id", "cell_line")):
                    a_ = np.array([str(x).strip() for x in r["cols"][c_shard]], dtype=object)
                    b_ = np.array([str(x).strip() for x in j[c_meta]], dtype=object)
                    if not np.array_equal(a_, b_):
                        raise TahoeHardStop(f"{rel}: shard {c_shard} disagrees with obs_metadata {c_meta}")
                if not (j["pass_filter"] == "full").all():
                    raise TahoeHardStop(f"{rel}: expression rows with pass_filter != full")
                tscp = j["tscp_count"].to_numpy().astype(np.int64)
                for s, dr in zip(r["cols"]["sample"], r["cols"]["drug"]):
                    if str(s) not in design:
                        raise TahoeHardStop(f"{rel}: sample {s} not in sample_metadata")
                cl = r["cols"]["cell_line_id"]
                for c in sorted(set(cl)):
                    m = np.flatnonzero(cl == c)
                    b = buckets.setdefault(str(c), {"counts": [], "indices": [], "nnz": [], "obs": []})
                    a0, a1 = r["indptr"][m], r["indptr"][m + 1]
                    idx = np.concatenate([np.arange(x, y) for x, y in zip(a0, a1)]) if len(m) else np.zeros(0, np.int64)
                    b["indices"].append(r["indices"][idx].astype(np.uint16))
                    b["counts"].append(r["data"][idx].astype(np.uint32))
                    b["nnz"].append((a1 - a0).astype(np.int64))
                    des = [design[str(s)] for s in r["cols"]["sample"][m]]
                    b["obs"].append(pd.DataFrame({
                        "cell_id": r["cols"]["BARCODE_SUB_LIB_ID"][m].astype(str),
                        "shard": rel, "shard_row": (base + r["rows_in_group"][m]).astype(np.int64),
                        "plate": r["cols"]["plate"][m].astype(str), "sample": r["cols"]["sample"][m].astype(str),
                        "drug_src": r["cols"]["drug"][m].astype(str), "drug": [d[1] for d in des],
                        "dose_nM": np.array([d[2] for d in des], dtype=np.float64),
                        "pubchem_cid": np.array(["" if x is None else str(x) for x in r["cols"]["pubchem_cid"][m]],
                                                dtype=object),
                        "cell_line_id": cl[m].astype(str), "tscp_count": tscp[m],
                        "total_counts": r["row_sum"][m].astype(np.int64)}))
                    if not np.array_equal(np.array([d[0] for d in des]), r["cols"]["plate"][m].astype(str)):
                        raise TahoeHardStop(f"{rel}: sample plate disagrees with the row plate")
                vmax = max(vmax, r["vmax"])
            rows_kept += nk
            base += r["n_rows"]
        shard_rep.append({"shard": rel, "sha256": got, "bytes": len(raw), "rows": rows_total, "rows_kept": rows_kept,
                          "rows_dropped_other_plates": dict(sorted(dropped.items())),
                          "explicit_zeros_dropped": zeros})
        del raw, pf
        if log_every and (k + 1) % log_every == 0:
            print(f"[tahoe] part {part}: {k + 1}/{len(mine)} shards", flush=True)
    per_cl = {}
    dtype = np.uint16 if vmax <= 65535 else np.uint32
    for c, b in sorted(buckets.items()):
        nnz = np.concatenate(b["nnz"])
        indptr = np.concatenate([[0], np.cumsum(nnz)]).astype(np.int64)
        tmp = pdir / f".{c}.npz.tmp"
        with open(tmp, "wb") as fh:
            np.savez(fh, indptr=indptr, indices=np.concatenate(b["indices"]),
                     data=np.concatenate(b["counts"]).astype(dtype))
        os.replace(tmp, pdir / f"{c}.npz")
        obs = pd.concat(b["obs"], ignore_index=True)
        if not np.array_equal(obs["tscp_count"].to_numpy(), obs["total_counts"].to_numpy()):
            nbad = int((obs["tscp_count"] != obs["total_counts"]).sum())
            print(f"[tahoe] part {part} {c}: {nbad} cells with tscp_count != row sum", flush=True)
        obs.to_parquet(pdir / f"{c}.obs.parquet", index=False)
        per_cl[c] = {"cells": int(len(obs)), "nnz": int(indptr[-1]),
                     "npz_sha256": sha256_file(pdir / f"{c}.npz"),
                     "obs_sha256": sha256_file(pdir / f"{c}.obs.parquet"),
                     "tscp_equals_row_sum": int((obs["tscp_count"] == obs["total_counts"]).sum())}
    man = {"part": part, "n_parts": n_parts, "shards": shard_rep, "n_shards": len(mine), "plates": plates,
           "n_genes": n_genes, "max_count": vmax, "data_dtype": np.dtype(dtype).name,
           "integral_nonnegative_proven": True, "cls_marker_all_rows": True, "cell_lines": per_cl,
           "explicit_zeros_dropped": int(sum(s["explicit_zeros_dropped"] for s in shard_rep)),
           "receipt_selection_sha256": expr_rec.get("selection_sha256"),
           "rows_kept": int(sum(s["rows_kept"] for s in shard_rep)),
           "rows_dropped_other_plates": int(sum(sum(s["rows_dropped_other_plates"].values()) for s in shard_rep))}
    tmp = out_dir / f".part{part:03d}.json.tmp"
    tmp.write_text(json.dumps(man, indent=1, sort_keys=True))
    os.replace(tmp, out_dir / f"part{part:03d}.json")
    return man


def complete_parts(root: Path, bucket_dir: Path, n_parts: int) -> list[dict[str, Any]]:
    """Every part manifest present and, together, exactly the receipt's shard list (inventory check)."""
    expr_rec = json.loads((root / "raw" / "_receipts" / f"D11__{EXPR}.json").read_text())
    mans = []
    for k in range(n_parts):
        p = bucket_dir / f"part{k:03d}.json"
        if not p.exists():
            raise FileNotFoundError(f"bucket part {k} not complete ({p})")
        mans.append(json.loads(p.read_text()))
    shards = [s["shard"] for m in mans for s in m["shards"]]
    if shards != sorted(expr_rec["files"]):
        raise TahoeHardStop("bucket parts do not cover exactly the receipt's shard list")
    for m in mans:
        for s in m["shards"]:
            if s["sha256"] != expr_rec["files"][s["shard"]]["sha256"]:
                raise TahoeHardStop(f"{s['shard']}: bucketed sha256 differs from the receipt")
    return mans


def assemble_cell_line(root: Path, bucket_dir: Path, n_parts: int, cellosaurus: str, out: Path) -> dict[str, Any]:
    """Phase 2: one cell line's buckets (part order = shard order) -> anndata-encoded h5 (csr X)."""
    import h5py
    import pandas as pd

    from .geo10x import _frame

    mans = complete_parts(root, bucket_dir, n_parts)
    _, meta_rec = load_receipts(root, None)
    gm = pd.read_parquet(verified_metadata(root, meta_rec, "metadata/gene_metadata.parquet"))
    gm = gm.sort_values("token_id").reset_index(drop=True)
    indptrs, indices, data, obs = [], [], [], []
    off = 0
    pins = {}
    for m in mans:
        rec = m["cell_lines"].get(cellosaurus)
        if rec is None:
            continue
        pdir = bucket_dir / f"part{m['part']:03d}"
        npz = pdir / f"{cellosaurus}.npz"
        if sha256_file(npz) != rec["npz_sha256"]:
            raise TahoeHardStop(f"{npz}: bucket changed since its part manifest")
        z = np.load(npz)
        indptrs.append(z["indptr"][1:] + off if indptrs else z["indptr"] + off)
        off += int(z["indptr"][-1])
        indices.append(z["indices"])
        data.append(z["data"].astype(np.uint32))
        obs.append(pd.read_parquet(pdir / f"{cellosaurus}.obs.parquet"))
        pins[f"part{m['part']:03d}"] = rec["npz_sha256"]
    if not obs:
        raise ValueError(f"no cells of {cellosaurus} in any bucket")
    indptr = np.concatenate(indptrs).astype(np.int64)
    ind = np.concatenate(indices)
    dat = np.concatenate(data)
    o = pd.concat(obs, ignore_index=True)
    if not o["cell_id"].is_unique:
        raise TahoeHardStop(f"{cellosaurus}: duplicated BARCODE_SUB_LIB_ID")
    vmax = int(dat.max()) if dat.size else 0
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp")
    with h5py.File(tmp, "w") as f:
        f.attrs["encoding-type"] = "anndata"
        f.attrs["encoding-version"] = "0.1.0"
        x = f.create_group("X")
        x.attrs["encoding-type"] = "csr_matrix"
        x.attrs["encoding-version"] = "0.1.0"
        x.attrs["shape"] = np.array([len(o), len(gm)])
        x.create_dataset("data", data=dat.astype(np.uint16 if vmax <= 65535 else np.uint32))
        x.create_dataset("indices", data=ind.astype(np.uint16))
        x.create_dataset("indptr", data=indptr)
        cols = {c: (o[c].to_numpy() if o[c].dtype != object else o[c].astype(str).to_numpy(dtype=object))
                for c in o.columns if c != "cell_id"}
        _frame(f, "obs", "cell_id", o["cell_id"].astype(str).to_numpy(dtype=object), cols)
        _frame(f, "var", "ensembl_id", gm["ensembl_id"].astype(str).to_numpy(dtype=object),
               {"gene_symbol": gm["gene_symbol"].astype(str).to_numpy(dtype=object),
                "token_id": gm["token_id"].to_numpy().astype(np.int64)})
    tmp.replace(out)
    return {"out": str(out), "sha256": sha256_file(out), "shape": [int(len(o)), int(len(gm))], "nnz": int(off),
            "max_count": vmax, "cellosaurus": cellosaurus, "bucket_pins": pins,
            "tscp_equals_row_sum_frac": float((o["tscp_count"] == o["total_counts"]).mean()),
            "plates": {k: int(v) for k, v in o["plate"].value_counts().sort_index().items()}}
