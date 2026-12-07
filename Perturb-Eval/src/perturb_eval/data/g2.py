"""G2 gate driver: source integrity, canonical stores, identifier mapping, lineage (spec §22 G2; plan WP2).

    python -m perturb_eval.data.g2 [--root R] [--skip-store-rehash]

Checks (each recorded with evidence in ``$PE/derived/g2/<id>/g2.json``; nothing is inferred from absence):

* every acquisition receipt has all checks true; the committed ``locks/sources.lock.json`` equals the receipts;
* T-D01: PerturbQA inventory (spec §5.3 counts, 5,963 shards, GSE labelled groups) from the locked copy;
* per field-mapped store: manifest source sha256 == receipt sha256, every store file re-hashed == manifest,
  integrality proven, forbidden all-lineage-derived fields absent;
* T-D11: matrix columns align with the raw file's var index (re-read with h5py) and the feature table;
* library-size cross-check (A2) passes;
* construct tables: zero silently dropped constructs (rows partition the store), QC thresholds recorded;
* T-L01: material lineage from real tables + D01 rows; no hard component spans two cell lines; graph saved;
* the unit-test contracts for T-D02/T-D03/T-D04/T-L01/T-L02/T-D11 pass (pytest subprocess, exit code recorded).

Hard stops (spec §22 / plan): checksum or inventory mismatch → exit 3 with the failing check named.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import socket
import subprocess
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ..paths import PKG_ROOT, resolve_root


def utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class Checks:
    def __init__(self) -> None:
        self.items: list[dict[str, Any]] = []
        self.hard: list[str] = []

    def add(self, cid: str, ok: bool, evidence: Any, hard: bool = False) -> bool:
        self.items.append({"check": cid, "passed": bool(ok), "hard_stop_on_fail": hard, "evidence": evidence})
        print(f"[g2] {'PASS' if ok else 'FAIL'} {cid}", flush=True)
        if hard and not ok:
            self.hard.append(cid)
        return ok

    @property
    def passed(self) -> bool:
        return bool(self.items) and all(i["passed"] for i in self.items)


def _sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def check_receipts(root: Path, ck: Checks) -> dict[str, Any]:
    recs = {}
    bad = {}
    for p in sorted((root / "raw" / "_receipts").glob("*.json")):
        r = json.loads(p.read_text())
        recs[f"{r['source_id']}/{r['name']}"] = r
        failed = {k: v for k, v in (r.get("checks") or {}).items() if v is not True}
        if failed:
            bad[p.name] = failed
    ck.add("receipts_all_checks_true", not bad and bool(recs), {"n": len(recs), "failed": bad}, hard=True)
    lock_p = PKG_ROOT / "locks" / "sources.lock.json"
    lock = json.loads(lock_p.read_text()) if lock_p.exists() else {"entries": {}}
    same = {k: (lock["entries"].get(k, {}).get("sha256") == v.get("sha256")
                and lock["entries"].get(k, {}).get("files") == v.get("files")) for k, v in recs.items()}
    ck.add("sources_lock_matches_receipts", all(same.values()) and set(lock["entries"]) == set(recs),
           {"lock": str(lock_p), "mismatch": [k for k, v in same.items() if not v],
            "extra_in_lock": sorted(set(lock["entries"]) - set(recs))}, hard=True)
    return recs


def check_d01(root: Path, ck: Checks) -> dict[str, Any]:
    from .importers.perturbqa import InventoryMismatch, inventory

    ds = root / "raw" / "D01" / "perturbqa_datasets"
    inv = inventory(ds)
    ck.add("T-D01_perturbqa_inventory", not inv["mismatches"],
           {"mismatches": inv["mismatches"], "shards": inv["shards"],
            "gse": {k: inv[k] for k in inv if k.startswith("gse_")},
            "k562_set_test_perts_in_k562_train": inv["k562_set_test_perts_in_k562_train"]}, hard=True)
    if inv["mismatches"]:
        raise InventoryMismatch("; ".join(inv["mismatches"]))
    return inv


def _raw_var_index(h5ad: Path) -> list[str]:
    import h5py

    from .csr_store import read_frame

    with h5py.File(h5ad, "r") as f:
        cols, idx = read_frame(f["var"])
    return [str(x) for x in cols[idx]]


def check_store(root: Path, sid: str, fname: str, fmt: dict[str, Any], recs: dict[str, Any], ck: Checks,
                rehash: bool) -> dict[str, Any] | None:
    import pandas as pd

    from ..access import ALL_LINEAGE_DERIVED_OBS_PREFIXES
    from .build import store_path

    sp = store_path(root, sid, fname)
    key = f"{sid}/{fname}"
    if not (sp / "manifest.json").exists():
        ck.add(f"store_built:{key}", False, {"path": str(sp)})
        return None
    from .build import store_source

    man = json.loads((sp / "manifest.json").read_text())
    src_path, src_sha = store_source(root, sid, fname, fmt)  # receipt sha, or the pinned import's sha
    ck.add(f"store_source_sha_matches_receipt:{key}", man["source_sha256"] == src_sha,
           {"manifest": man["source_sha256"], "source": src_sha, "path": str(src_path),
            "via_import": bool(fmt.get("importer"))}, hard=True)
    if rehash:
        bad = [n for n, v in man["files"].items() if _sha(sp / n) != v["sha256"]]
        ck.add(f"store_files_rehash:{key}", not bad, {"n_files": len(man["files"]), "mismatch": bad}, hard=True)
    obs = pd.read_parquet(sp / "obs.parquet", columns=None)
    forb = [c for c in obs.columns if c.startswith(ALL_LINEAGE_DERIVED_OBS_PREFIXES)
            or c in set(fmt.get("forbidden_obs", []))]
    forb_var = [c for c in pd.read_parquet(sp / "var.parquet").columns if c in set(fmt.get("forbidden_var", []))]
    ck.add(f"store_integral_and_forbidden_dropped:{key}",
           man["integral_nonnegative_proven"] and not forb and not forb_var,
           {"integral": man["integral_nonnegative_proven"], "forbidden_obs_present": forb,
            "forbidden_var_present": forb_var, "dropped": man["dropped_obs_all_lineage_derived"]
            + man["dropped_var_all_lineage_derived"], "dtype": man["data_dtype"], "max_count": man["max_count"]})
    var = pd.read_parquet(sp / "var.parquet")
    raw_idx = _raw_var_index(src_path)
    tabs = root / "canonical" / sid / "_tables"
    feat = pd.read_parquet(tabs / f"{sp.name}.features.parquet")
    id_col = man["var_index"] if fmt["var_id"] == "_index" else fmt["var_id"]
    aligned = (list(var[man["var_index"]].astype(str)) == raw_idx
               and list(var[id_col].astype(str)) == list(feat.source_id.astype(str))
               and list(feat.feature_idx) == list(range(man["n_features"])))
    ck.add(f"T-D11_feature_alignment:{key}", aligned,
           {"n_features": man["n_features"], "var_index": man["var_index"]}, hard=True)
    qc = json.loads((tabs / f"{sp.name}.qc.json").read_text())
    ck.add(f"library_crosscheck:{key}", qc["library"]["passes"], qc["library"])
    cons = pd.read_parquet(tabs / f"{sp.name}.constructs.parquet")
    spans = sorted(zip(cons.start, cons.stop))
    cover = (int(cons.n_cells.sum()) == man["n_cells"] and spans[0][0] == 0
             and all(b == c for (_, b), (c, _) in zip(spans, spans[1:])))
    ck.add(f"constructs_partition_store:{key}", cover,
           {"n_cells": man["n_cells"], "sum_construct_cells": int(cons.n_cells.sum()),
            "constructs": qc["constructs"], "features": {k: qc["features"][k] for k in
                                                         ("n_features", "n_mapped", "by_how", "drop_reasons")}})
    if fmt.get("design"):
        from .design import design_coverage

        cov = design_coverage(cons, fmt["design"])
        ck.add(f"T-D08_measured_design:{key}", cov["complete_factorial"] and cov["synthesized_arms"] == 0, cov)
    return {"store": str(sp), "manifest_sha256": hashlib.sha256((sp / "manifest.json").read_bytes()).hexdigest(),
            "qc": qc, "constructs": cons}


def _h5ad_csr(path: Path):
    """(indptr, read_slice, obs columns, var columns, var index name) of an h5ad with a CSR ``X``."""
    import h5py

    from .csr_store import read_frame

    f = h5py.File(path, "r")
    X = f["X"]
    enc = X.attrs.get("encoding-type")
    enc = enc.decode() if isinstance(enc, bytes) else enc
    if enc != "csr_matrix":
        raise ValueError(f"{path.name}: X is {enc}, the streaming alignment check needs csr_matrix")
    indptr = X["indptr"][...]
    obs, _ = read_frame(f["obs"])
    var, vidx = read_frame(f["var"])
    return f, indptr, (lambda lo, hi: (X["indices"][lo:hi], X["data"][lo:hi])), obs, var, vidx


def check_alignment(root: Path, sid: str, fname: str, fmt: dict[str, Any], ck: Checks) -> dict[str, Any] | None:
    """T-D11 beyond shape (field map ``alignment``): author feature annotation, Y-gene sex contrast with a
    shifted-annotation negative control, and rejection of declared known-bad processings by the same checks."""
    import gzip

    import pandas as pd

    from .alignment import author_annotation_match, sex_check_matrix
    from .build import store_path
    from .csr_store import CSRStore

    al = fmt.get("alignment")
    if not al:
        return None
    key = f"{sid}/{fname}"
    sp = store_path(root, sid, fname)
    if not (sp / "manifest.json").exists():
        ck.add(f"T-D11_alignment:{key}", False, {"store": "missing"}, hard=True)
        return None
    st = CSRStore(sp)
    id_col = st.manifest["var_index"] if fmt["var_id"] == "_index" else fmt["var_id"]
    sym_col = st.manifest["var_index"] if fmt.get("var_symbol") == "_index" else fmt.get("var_symbol")
    ids, syms = list(st.var[id_col].astype(str)), list(st.var[sym_col].astype(str))
    ev: dict[str, Any] = {}
    if "author_annotation" in al:
        aa = al["author_annotation"]
        with gzip.open(root / "raw" / sid / aa["file"], "rt") as fh:
            ann = pd.read_csv(fh, sep=aa.get("sep", "\t"), dtype=str)
        ev["author_annotation"] = author_annotation_match(ids, list(ann[aa["id_column"]]))
        ck.add(f"T-D11_author_annotation:{key}", ev["author_annotation"]["same_order"], ev["author_annotation"],
               hard=True)
    if "sex_check" in al:
        lines = st.obs[al["sex_check"]["cell_line_column"]].to_numpy()
        res = sex_check_matrix(st.indptr, lambda lo, hi: (st.indices[lo:hi], st.data[lo:hi]), lines, syms,
                               chunk_rows=50000)
        ev["sex_check"] = res
        ck.add(f"T-D11_sex_check:{key}", res["passes"], res, hard=True)
    bad_ev = {}
    for bad in al.get("known_bad", []):
        bp = root / "raw" / sid / bad
        if not bp.exists():
            bad_ev[bad] = {"status": "absent"}
            continue
        f, indptr, rs, obs, var, vidx = _h5ad_csr(bp)
        try:
            bids = [str(x) for x in (var[fmt["var_id"]] if fmt["var_id"] in var else var[vidx])]
            bsyms = [str(x) for x in (var[vidx] if fmt.get("var_symbol") == "_index" else var[fmt["var_symbol"]])]
            r: dict[str, Any] = {"n_features": len(bids), "n_cells": int(len(indptr) - 1)}
            if "author_annotation" in al:
                with gzip.open(root / "raw" / sid / al["author_annotation"]["file"], "rt") as fh:
                    ann = pd.read_csv(fh, sep=al["author_annotation"].get("sep", "\t"), dtype=str)
                r["author_annotation"] = author_annotation_match(bids, list(ann[al["author_annotation"]["id_column"]]))
            col = al.get("sex_check", {}).get("cell_line_column")
            if col and col in obs:
                r["sex_check"] = sex_check_matrix(indptr, rs, obs[col], bsyms, chunk_rows=20000)
            r["rejected"] = (not r.get("author_annotation", {}).get("same_order", True)
                             or not r.get("sex_check", {}).get("passes", True))
            r["rejected_by"] = [k for k in ("author_annotation", "sex_check") if k in r and not (
                r[k].get("same_order", True) if k == "author_annotation" else r[k].get("passes", True))]
        finally:
            f.close()
        bad_ev[bad] = r
    if al.get("known_bad"):
        present = {k: v for k, v in bad_ev.items() if "rejected" in v}
        ck.add(f"T-D11_known_bad_rejected:{key}", bool(present) and all(v["rejected"] for v in present.values()),
               bad_ev)
    ev["known_bad"] = bad_ev
    return ev


def check_lineage(root: Path, tables: dict[tuple[str, str], Any], ck: Checks) -> dict[str, Any]:
    from .hgnc import HGNC
    from .lineage_build import build_material_lineage, build_target_identity, d01_perturbations, save_graph

    hgnc = HGNC(root / "raw" / "REF_HGNC" / "hgnc_complete_set.txt")
    d01 = d01_perturbations(root / "raw" / "D01" / "perturbqa_datasets")
    g, rep = build_material_lineage(tables, d01, hgnc)
    comp = g.components()
    ctx_of = {n: a.get("context_key") for n, a in g.nodes.items() if a.get("kind") == "condition"}
    cell_line = {n: next((p.split("=", 1)[1] for p in c.split("|") if p.startswith("cell_line=")), None)
                 for n, c in ctx_of.items() if c}
    spans: dict[str, set] = defaultdict(set)
    for n, cl in cell_line.items():
        spans[comp[n]].add(cl)
    multi = {c: sorted(v) for c, v in spans.items() if len(v) > 1}
    # combination arms carry "A+B": the target-identity graph is over single HGNC targets (each constituent)
    hids = {h for a in g.nodes.values() if a.get("kind") == "condition" and a.get("hgnc_id")
            for h in str(a["hgnc_id"]).split("+")}
    t, trep = build_target_identity(hids, hgnc)
    out = root / "derived" / "lineage"
    mat_sha = save_graph(g, out / "material.json")
    tgt_sha = save_graph(t, out / "targets.json")
    ck.add("T-L01_material_components_never_span_cell_lines", not multi,
           {"violations": dict(list(multi.items())[:10]), "n_components": len(set(comp.values())),
            "n_nodes": rep["n_nodes"], "n_edges": rep["n_edges"]}, hard=True)
    linked = {s: v for s, v in rep["d01"].items()}
    ck.add("T-L01_d01_rows_linked_to_source_conditions",
           all(v.get("linked", 0) > 0 for s, v in linked.items() if v.get("source_not_built") is None),
           {"d01": linked, "soft_pairs": rep["soft_pairs"]})
    return {"material_sha256": mat_sha, "material_digest": rep["digest"], "targets_sha256": tgt_sha,
            "targets": trep, "d01": linked, "soft_pairs": rep["soft_pairs"]}


def check_outcomes_match_tables(root: Path, ck: Checks) -> dict[str, Any]:
    """Every outcomes file's condition set equals the QC-passing treated arms of its context in the current
    construct table (no stale outcomes after a table rebuild, nothing silently missing)."""
    import numpy as np
    import pandas as pd

    from .build import file_specs, store_path

    ev: dict[str, Any] = {}
    for sid, fname, meta, fmt in file_specs():
        stem = store_path(root, sid, fname).name
        tp = root / "canonical" / sid / "_tables" / f"{stem}.constructs.parquet"
        if not tp.exists():
            continue
        cons = pd.read_parquet(tp)
        for js in sorted((root / "derived" / "outcomes" / sid).glob(f"{stem}*.json")):
            rep = json.loads(js.read_text())
            if js.stem != stem and not js.stem.startswith(stem + "."):
                continue
            z = np.load(js.with_suffix(".npz"), allow_pickle=False)
            got = set(map(str, z["condition_ids"]))
            want = set(cons.loc[(cons.context_key == rep["context_key"]) & cons.qc_pass, "condition_id"])
            sha_ok = hashlib.sha256(js.with_suffix(".npz").read_bytes()).hexdigest() == rep["outcomes_sha256"]
            ev[js.with_suffix(".npz").name] = {"n": len(got), "missing": len(want - got), "extra": len(got - want),
                                               "sha_matches_report": sha_ok}
    ok = bool(ev) and all(v["missing"] == 0 and v["extra"] == 0 and v["sha_matches_report"] for v in ev.values())
    ck.add("outcomes_match_construct_tables", ok, ev, hard=True)
    return ev


def run_contract_tests(ck: Checks) -> None:
    tests = ["tests/unit/test_g2_contracts.py", "tests/unit/test_g2_csr_store.py", "tests/unit/test_g2_build.py",
             "tests/unit/test_g2_lineage_build.py", "tests/unit/test_g2_alignment.py", "tests/unit/test_g2_design.py",
             "tests/unit/test_g2_sciplex.py", "tests/unit/test_configs_strict_yaml.py"]
    p = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", *tests], cwd=PKG_ROOT,
                       capture_output=True, text=True)
    tail = p.stdout.strip().splitlines()[-1] if p.stdout.strip() else p.stderr[-400:]
    ck.add("contract_tests_T-D02_T-D03_T-D04_T-L01_T-L02_T-D11", p.returncode == 0, {"rc": p.returncode,
                                                                                  "summary": tail, "tests": tests})


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root")
    ap.add_argument("--skip-store-rehash", action="store_true")
    a = ap.parse_args(argv)
    from .build import file_specs

    root = resolve_root(a.root)
    rid = "g2-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = root / "derived" / "g2" / rid
    out.mkdir(parents=True)
    ck = Checks()
    receipt: dict[str, Any] = {"run_id": rid, "started_utc": utc(), "host": socket.gethostname()}
    try:
        recs = check_receipts(root, ck)
        inv = check_d01(root, ck)
        receipt["d01_inventory"] = {k: inv[k] for k in ("shards", "subsets")}
        tables, stores = {}, {}
        for sid, fname, meta, fmt in file_specs():
            r = check_store(root, sid, fname, fmt, recs, ck, rehash=not a.skip_store_rehash)
            if r is not None:
                tables[(sid, Path(r["store"]).name)] = r.pop("constructs")
                stores[f"{sid}/{fname}"] = {"store": r["store"], "manifest_sha256": r["manifest_sha256"],
                                            "constructs": r["qc"]["constructs"], "features": r["qc"]["features"],
                                            "library": r["qc"]["library"]}
        receipt["stores"] = stores
        receipt["alignment"] = {f"{sid}/{fname}": check_alignment(root, sid, fname, fmt, ck)
                                for sid, fname, meta, fmt in file_specs() if fmt.get("alignment")}
        receipt["lineage"] = check_lineage(root, tables, ck)
        receipt["outcomes_vs_tables"] = check_outcomes_match_tables(root, ck)
        run_contract_tests(ck)
    except Exception as e:  # noqa: BLE001 - recorded, then re-raised as a failed gate
        ck.add("g2_driver_completed", False, {"error": f"{type(e).__name__}: {e}"}, hard=True)
    receipt.update(checks=ck.items, passed=ck.passed, hard_stops=ck.hard, finished_utc=utc())
    data = json.dumps(receipt, indent=1, sort_keys=True, default=str)
    (out / "g2.json").write_text(data)
    print(f"[g2] receipt {out / 'g2.json'} sha256={hashlib.sha256(data.encode()).hexdigest()} passed={ck.passed}")
    return 0 if ck.passed else (3 if ck.hard else 1)


if __name__ == "__main__":
    sys.exit(main())
