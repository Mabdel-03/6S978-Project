"""GX-b: Tahoe-100M (D11) streamed importer on a tiny synthetic repository.

Checks: shards are re-hashed against the receipt and the receipt against the lock (mismatch = hard stop); the CLS
marker is removed; counts must be positive integers; unselected plates are dropped and counted; rows bucket per cell
line in shard order; obs joins sample dose (µM -> nM) and the publisher library size; assembly + the core
``build_store`` + ``construct_table`` give plate-matched DMSO_TF controls and partition the store.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from perturb_eval.data.importers.tahoe import (EXPR, META, TahoeHardStop, assemble_cell_line, bucket_part,
                                               complete_parts, parse_row_group, part_shards, sample_design,
                                               token_map)

GENES = pd.DataFrame({"gene_symbol": ["ATF6", "ERN1", "XBP1", "CBLL1"],
                      "ensembl_id": ["ENSG00000118217", "ENSG00000178607", "ENSG00000100219", "ENSG00000105879"],
                      "token_id": [5, 3, 4, 6]})
SAMPLES = pd.DataFrame({"sample": ["s1", "s2", "s3", "s4", "s9"], "plate": ["plate1", "plate1", "plate2", "plate2",
                                                                           "plate9"],
                        "drug": ["DMSO_TF", "Drug A ", "DMSO_TF", "Drug A ", "Drug A "],
                        "drugname_drugconc": ["[('DMSO_TF', 0.0, 'uM')]", "[('Drug A ', 0.05, 'uM')]",
                                              "[('DMSO_TF', 0.0, 'uM')]", "[('Drug A ', 5.0, 'uM')]",
                                              "[('Drug A ', 0.5, 'uM')]"]})


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _cells(rng, n, sample, plate, line, drug, start):
    rows = []
    for i in range(n):
        toks = sorted(rng.choice([3, 4, 5, 6], size=rng.integers(1, 5), replace=False).tolist())
        vals = rng.integers(1, 9, size=len(toks)).astype(np.float32).tolist()
        rows.append({"genes": [1] + toks, "expressions": [-2.0] + vals, "drug": drug, "sample": sample,
                     "BARCODE_SUB_LIB_ID": f"c{start + i:05d}", "cell_line_id": line, "plate": plate,
                     "pubchem_cid": "" if drug == "DMSO_TF" else "12345"})
    return rows


def make_repo(root: Path, *, corrupt=None, seed=0):
    rng = np.random.default_rng(seed)
    meta = root / "raw" / "D11" / META / "metadata"
    meta.mkdir(parents=True)
    GENES.to_parquet(meta / "gene_metadata.parquet", index=False)
    SAMPLES.to_parquet(meta / "sample_metadata.parquet", index=False)
    design = [("s1", "plate1", "DMSO_TF"), ("s2", "plate1", "Drug A "), ("s3", "plate2", "DMSO_TF"),
              ("s4", "plate2", "Drug A ")]
    shards = []
    for si in range(3):
        rows = []
        for s, pl, dr in design:
            for line in ("CVCL_0023", "CVCL_0031"):
                rows += _cells(rng, 70 if dr == "DMSO_TF" else 60, s, pl, line, dr, 0)
        if si == 2:  # boundary shard: some rows of an unselected plate
            rows += _cells(rng, 5, "s9", "plate9", "CVCL_0023", "Drug A ", 90000)
        rows = [dict(r, BARCODE_SUB_LIB_ID=f"sh{si}_{j:05d}") for j, r in enumerate(rows)]
        shards.append(rows)
    expr = root / "raw" / "D11" / EXPR / "data"
    expr.mkdir(parents=True)
    files = {}
    obs = []
    for si, rows in enumerate(shards):
        if corrupt == "float" and si == 1:
            rows[3]["expressions"][1] = 1.5
        t = pa.Table.from_pylist(rows, schema=pa.schema([
            ("genes", pa.list_(pa.int64())), ("expressions", pa.list_(pa.float32())), ("drug", pa.string()),
            ("sample", pa.string()), ("BARCODE_SUB_LIB_ID", pa.string()), ("cell_line_id", pa.string()),
            ("plate", pa.string()), ("pubchem_cid", pa.string())]))
        rel = f"data/train-{si:05d}-of-00003.parquet"
        pq.write_table(t, root / "raw" / "D11" / EXPR / rel, row_group_size=97)
        files[rel] = {"sha256": _sha(root / "raw" / "D11" / EXPR / rel),
                      "bytes": (root / "raw" / "D11" / EXPR / rel).stat().st_size}
        for r in rows:
            obs.append({"plate": r["plate"], "BARCODE_SUB_LIB_ID": r["BARCODE_SUB_LIB_ID"], "sample": r["sample"],
                        "drug": r["drug"], "cell_line": r["cell_line_id"], "pass_filter": "full",
                        "tscp_count": int(sum(r["expressions"][1:])) if corrupt != "tscp" else 7})
    pd.DataFrame(obs).to_parquet(meta / "obs_metadata.parquet", index=False)
    mfiles = {f"metadata/{n}.parquet": {"sha256": _sha(meta / f"{n}.parquet"), "bytes": 1}
              for n in ("gene_metadata", "sample_metadata", "obs_metadata")}
    rdir = root / "raw" / "_receipts"
    rdir.mkdir(parents=True)
    recs = {EXPR: {"files": files, "selection_sha256": "sel", "checks": {"bytes": True}},
            META: {"files": mfiles, "selection_sha256": "meta", "checks": {"bytes": True}}}
    for n, rec in recs.items():
        (rdir / f"D11__{n}.json").write_text(json.dumps(rec | {"source_id": "D11", "name": n}))
    lock = {"entries": {f"D11/{n}": {"files": rec["files"], "selection_sha256": rec["selection_sha256"]}
                        for n, rec in recs.items()}}
    if corrupt == "shard":  # bytes changed after acquisition
        p = root / "raw" / "D11" / EXPR / "data/train-00001-of-00003.parquet"
        b = bytearray(p.read_bytes())
        b[100] ^= 1
        p.write_bytes(bytes(b))
    return lock, shards


def test_design_helpers():
    d = sample_design(SAMPLES)
    assert d["s2"] == ("plate1", "Drug A", 50.0) and d["s4"] == ("plate2", "Drug A", 5000.0)
    assert d["s1"][2] == 0.0
    lut, n = token_map(GENES)
    assert n == 4 and lut[3] == 0 and lut[6] == 3 and lut[1] == -1
    files = [f"f{i}" for i in range(7)]
    parts = [part_shards(files, k, 3) for k in range(3)]
    assert sum(parts, []) == files and [len(p) for p in parts] == [3, 2, 2]
    bad = SAMPLES.assign(drugname_drugconc="[('X', 1.0, 'uM'), ('Y', 1.0, 'uM')]")
    with pytest.raises(TahoeHardStop):
        sample_design(bad)


def _table(genes, exprs, plates):
    n = len(genes)
    return pa.table({"genes": genes, "expressions": exprs, "drug": ["d"] * n, "sample": ["s"] * n,
                     "BARCODE_SUB_LIB_ID": [f"b{i}" for i in range(n)], "cell_line_id": ["L"] * n,
                     "plate": plates, "pubchem_cid": [None] * n})


def test_parse_row_group_rules():
    lut, _ = token_map(GENES)
    r = parse_row_group(_table([[1, 4, 3], [1, 5], [1, 6]], [[-2.0, 2.0, 3.0], [-2.0, 1.0], [-2.0, 4.0]],
                               ["plate1", "plate9", "plate1"]), lut, {"plate1"})
    assert r["dropped"] == {"plate9": 1} and r["indptr"].tolist() == [0, 2, 3]
    assert r["indices"].tolist() == [0, 1, 3] and r["data"].tolist() == [3, 2, 4]  # tokens sorted, never summed
    assert r["row_sum"].tolist() == [5, 4] and r["explicit_zeros"] == 0
    # an explicit stored zero is an integer: dropped and counted (as csr_store drops it), never a hard stop
    z = parse_row_group(_table([[1, 4, 3, 6]], [[-2.0, 2.0, 0.0, 1.0]], ["plate1"]), lut, {"plate1"})
    assert z["explicit_zeros"] == 1 and z["indices"].tolist() == [1, 3] and z["data"].tolist() == [2, 1]
    for genes, exprs in (([[4, 3]], [[2.0, 3.0]]),            # no CLS marker
                         ([[1, 3]], [[-2.0, 1.5]]),           # non-integer
                         ([[1, 3]], [[-2.0, -1.0]]),          # negative count
                         ([[1, 99]], [[-2.0, 1.0]]),          # unknown token
                         ([[1, 3, 3]], [[-2.0, 1.0, 1.0]])):  # duplicated token
        with pytest.raises(TahoeHardStop):
            parse_row_group(_table(genes, exprs, ["plate1"]), lut, {"plate1"})


def test_bucket_assemble_store_constructs(tmp_path):
    from perturb_eval.data.build import construct_table, library_crosscheck, map_features
    from perturb_eval.data.csr_store import CSRStore, build_store
    from perturb_eval.data.hgnc import HGNC

    lock, shards = make_repo(tmp_path)
    bdir = tmp_path / "canonical" / "D11" / "_import" / "_buckets"
    mans = [bucket_part(tmp_path, k, 2, bdir, lock=lock, plates=["plate1", "plate2"], log_every=0)
            for k in range(2)]
    assert sum(m["rows_dropped_other_plates"] for m in mans) == 5
    assert sum(m["rows_kept"] for m in mans) == sum(len(s) for s in shards) - 5
    assert len(complete_parts(tmp_path, bdir, 2)) == 2
    out = tmp_path / "canonical" / "D11" / "_import" / "a549.h5"
    rep = assemble_cell_line(tmp_path, bdir, 2, "CVCL_0023", out)
    want = [r for s in shards for r in s if r["cell_line_id"] == "CVCL_0023" and r["plate"] != "plate9"]
    assert rep["shape"] == [len(want), 4] and rep["tscp_equals_row_sum_frac"] == 1.0
    store_dir = tmp_path / "canonical" / "D11" / "a549"
    man = build_store(out, store_dir, source_id="D11", source_sha256="x", sort_cols=["drug", "dose_nM", "plate",
                                                                                    "sample"],
                      scratch_root=tmp_path)
    st = CSRStore(store_dir)
    assert man["n_cells"] == len(want)
    obs = st.obs
    # one cell checked end to end: counts land on the gene_metadata column of their token
    w = want[7]
    i = int(np.flatnonzero(obs["cell_id"].astype(str).to_numpy() == w["BARCODE_SUB_LIB_ID"])[0])
    row = np.zeros(4, dtype=np.int64)
    a, b = st.indptr[i], st.indptr[i + 1]
    row[st.indices[a:b]] = st.data[a:b]
    order = GENES.sort_values("token_id").token_id.tolist()
    exp = np.zeros(4, dtype=np.int64)
    for t, v in zip(w["genes"][1:], w["expressions"][1:]):
        exp[order.index(t)] = int(v)
    assert row.tolist() == exp.tolist()
    assert set(obs["dose_nM"].unique()) == {0.0, 50.0, 5000.0} and set(obs["drug"]) == {"DMSO_TF", "Drug A"}
    fmt = {"construct": ["drug", "dose_nM"], "compound": {"column": "drug"}, "dose": {"column": "dose_nM", "unit": "nM"},
           "batch": "plate", "well_columns": ["plate", "sample"], "control": {"column": "drug", "equals": "DMSO_TF"},
           "control_match": {"mode": "plate_matched", "column": "plate"}, "intervention_kind": "chemical",
           "library_size": {"column": "tscp_count"}, "var_id": "_index", "var_symbol": "gene_symbol"}
    lib = library_crosscheck(st, fmt)
    assert lib["passes"] and lib["frac_equal"] == 1.0
    hg = HGNC(Path(__file__).resolve().parents[1] / "fixtures" / "hgnc_mini.tsv")
    feats = map_features(st.var, fmt, hg, st.manifest["var_index"])
    cons = construct_table(st, fmt, {"cell_line": "A549", "cellosaurus": "CVCL_0023", "screen": "t"}, "D11", "a549",
                           hg, feats)
    assert int(cons.n_cells.sum()) == len(want)
    spans = sorted(zip(cons.start, cons.stop))
    assert spans[0][0] == 0 and spans[-1][1] == len(want) and all(b == c for (_, b), (c, _) in zip(spans, spans[1:]))
    treated = cons[~cons.is_control]
    # each dose sits on one plate: its matched control is that plate's DMSO_TF wells only (DR-014)
    assert len(treated) == 2 and set(treated.dose_value) == {50.0, 5000.0}
    assert set(treated.control_group) == {"plate1", "plate2"} and (treated.matched_control_cells == 210).all()
    assert treated.qc_pass.all() and treated.intervention_key.nunique() == 2


@pytest.mark.parametrize("corrupt", ["shard", "float"])
def test_hard_stops(tmp_path, corrupt):
    lock, _ = make_repo(tmp_path, corrupt=corrupt)
    bdir = tmp_path / "b"
    with pytest.raises(TahoeHardStop):
        for k in range(2):
            bucket_part(tmp_path, k, 2, bdir, lock=lock, plates=["plate1", "plate2"], log_every=0)


def test_receipt_must_equal_lock(tmp_path):
    lock, _ = make_repo(tmp_path)
    lock["entries"][f"D11/{EXPR}"]["selection_sha256"] = "other"
    with pytest.raises(TahoeHardStop):
        bucket_part(tmp_path, 0, 2, tmp_path / "b", lock=lock, plates=["plate1"], log_every=0)


def test_assemble_refuses_incomplete_or_changed(tmp_path):
    lock, _ = make_repo(tmp_path)
    bdir = tmp_path / "b"
    bucket_part(tmp_path, 0, 2, bdir, lock=lock, plates=["plate1", "plate2"], log_every=0)
    with pytest.raises(FileNotFoundError):
        assemble_cell_line(tmp_path, bdir, 2, "CVCL_0023", tmp_path / "x.h5")
    bucket_part(tmp_path, 1, 2, bdir, lock=lock, plates=["plate1", "plate2"], log_every=0)
    p = bdir / "part001" / "CVCL_0023.npz"
    p.write_bytes(p.read_bytes() + b"\0")
    with pytest.raises(TahoeHardStop):
        assemble_cell_line(tmp_path, bdir, 2, "CVCL_0023", tmp_path / "x.h5")
