"""G2 per-source construction (spec §6.1 steps 2-5, §6.2): canonical stores, identifier mapping, constructs, QC.

For every file named in ``configs/field_maps.yaml`` this module

1. refuses to read a raw file whose acquisition receipt is missing or has any failed check (hard stop);
2. builds the canonical construct-sorted CSR store (``csr_store.build_store``) under ``$PE/canonical/<sid>/``;
3. maps matrix features to HGNC (Ensembl ID first, symbol must then agree or the disagreement is recorded);
   duplicated features are summed only when they map unambiguously to the same HGNC ID (spec §6.1 step 3);
4. builds the construct table: one row per guide construct with original IDs, canonical typed intervention,
   readthrough constituents, cell counts, guide IDs, batches, and QC status against the §6.2 defaults
   (≥50 retained cells per scored arm, ≥100 matched control cells);
5. cross-checks the declared library size column against stored-feature row sums (plan A2, DR-009).

Everything written here is private-side (``$PE/canonical``); nothing is a model input.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from ..paths import CONFIG_DIR
from .csr_store import CSRStore, build_store
from .hgnc import HGNC
from .interventions import CONTROL_TOKENS, UnresolvedTarget, chemical, genetic
from .sources import SourceHardStop

MIN_ARM_CELLS = 50
MIN_CONTROL_CELLS = 100


# Extended sources (GX-b: D08, D09, D11) live in their own field map so that every core command (which iterates
# ``file_specs()``: splits, exposure, label summaries, task builds) is unchanged by their presence.
EXTENDED_FIELD_MAPS = "field_maps_gx.yaml"


def load_field_maps(name: str = "field_maps.yaml") -> dict[str, Any]:
    return yaml.safe_load((CONFIG_DIR / name).read_text())


def file_specs(only: list[str] | None = None, field_maps: str = "field_maps.yaml"
               ) -> list[tuple[str, str, dict[str, Any], dict[str, Any]]]:
    fm = load_field_maps(field_maps)
    out = []
    for sid, src in fm["sources"].items():
        if only and sid not in only:
            continue
        for fname, meta in src["files"].items():
            meta = dict(meta)
            fmt = fm["formats"][meta.pop("_format", src["format"])]  # per-file format (D08: one design per sample)
            out.append((sid, fname, meta, fmt))
    return out


def verified_receipt(root: Path, sid: str, fname: str) -> dict[str, Any]:
    p = root / "raw" / "_receipts" / f"{sid}__{fname}.json"
    if not p.exists():
        raise FileNotFoundError(f"no acquisition receipt for {sid}/{fname}")
    rec = json.loads(p.read_text())
    bad = {k: v for k, v in (rec.get("checks") or {}).items() if v is not True}
    multi = bool(rec.get("files")) and all(f.get("sha256") for f in rec["files"].values())  # allow-list receipts
    if bad or not (rec.get("sha256") or multi):
        raise SourceHardStop(f"{sid}/{fname}: receipt checks failed {bad}")
    return rec


def receipt_pin(rec: dict[str, Any]) -> str:
    """The integrity pin of a receipt: its sha256, or for a multi-file allow-list the digest of its file records."""
    if rec.get("sha256"):
        return rec["sha256"]
    return hashlib.sha256(json.dumps(rec["files"], sort_keys=True).encode()).hexdigest()


def store_path(root: Path, sid: str, fname: str) -> Path:
    stem = fname[:-5] if fname.endswith(".h5ad") else (fname[:-3] if fname.endswith(".h5") else fname)
    return root / "canonical" / sid / stem


def run_import(root: Path, sid: str, fname: str, fmt: dict[str, Any], meta: dict[str, Any] | None = None
               ) -> tuple[Path, str, dict[str, Any]]:
    """Formats with an ``importer`` are first converted from their verified raw inputs into one h5 under
    ``$PE/canonical/<sid>/_import/`` (idempotent; the import manifest pins every input sha256).

    Importers: ``geo10x`` (cellranger-1 GEO files, D05), ``geo10x_v3`` (cellranger-3 GEO files with guide capture,
    D08/D09) and ``tahoe`` (one cell line of the Tahoe-100M subset from its verified shard buckets, D11)."""
    inputs = {k: verified_receipt(root, sid, v) for k, v in fmt["import_inputs"].items()}
    out = root / "canonical" / sid / "_import" / fname
    man_p = out.with_suffix(".import.json")
    pins = {k: receipt_pin(r) for k, r in inputs.items()}
    if out.exists() and man_p.exists():
        man = json.loads(man_p.read_text())
        if man["inputs_sha256"] != pins:
            raise SourceHardStop(f"{out}: import inputs changed since the import was built")
        return out, man["sha256"], man
    raw = root / "raw" / sid
    if fmt["importer"] == "geo10x":
        from .importers.geo10x import import_geo10x

        rep = import_geo10x(raw / fmt["import_inputs"]["mtx"], raw / fmt["import_inputs"]["barcodes"],
                            raw / fmt["import_inputs"]["genes"], raw / fmt["import_inputs"]["identities"], out,
                            {int(k): v for k, v in fmt["gemgroup_treatment"].items()})
    elif fmt["importer"] == "geo10x_v3":
        from .importers.geo10x_v3 import import_geo10x_v3

        ii = fmt["import_inputs"]
        gm = fmt.get("gemgroup_map")
        rep = import_geo10x_v3(raw / ii["mtx"], raw / ii["barcodes"], raw / ii["features"], raw / ii["identities"],
                               out, design=fmt["import_design"],
                               gemgroup_map={int(k): v for k, v in gm["map"].items()} if gm else None,
                               gemgroup_column=gm["column"] if gm else None, strength_from=fmt.get("strength_from"))
    elif fmt["importer"] == "tahoe":
        from .importers.tahoe import assemble_cell_line

        if not meta or "cellosaurus" not in meta:
            raise ValueError(f"{sid}/{fname}: the tahoe importer needs the file's cellosaurus id")
        rep = assemble_cell_line(root, root / fmt["bucket_dir"], int(fmt["bucket_parts"]), meta["cellosaurus"], out)
    else:
        raise ValueError(f"unknown importer {fmt['importer']}")
    man = {**rep, "importer": fmt["importer"], "inputs_sha256": pins}
    man_p.write_text(json.dumps(man, indent=1, sort_keys=True))
    return out, rep["sha256"], man


def store_source(root: Path, sid: str, fname: str, fmt: dict[str, Any], meta: dict[str, Any] | None = None
                 ) -> tuple[Path, str]:
    if fmt.get("importer"):
        p, sha, _ = run_import(root, sid, fname, fmt, meta)
        return p, sha
    return root / "raw" / sid / fname, verified_receipt(root, sid, fname)["sha256"]


def build_stores(root: Path, only: list[str] | None = None, files: list[str] | None = None,
                 scratch_root: Path | None = None, field_maps: str = "field_maps.yaml") -> dict[str, Any]:
    out = {}
    for sid, fname, meta, fmt in file_specs(only, field_maps):
        if files and fname not in files:
            continue
        raw, sha = store_source(root, sid, fname, fmt, meta)
        print(f"[build] store {sid}/{fname}", flush=True)
        man = build_store(raw, store_path(root, sid, fname), source_id=sid, source_sha256=sha,
                          sort_cols=list(fmt["sort_cols"]), scratch_root=scratch_root,
                          cell_filters=fmt.get("cell_filters"), extra_drop_obs=fmt.get("forbidden_obs"),
                          extra_drop_var=fmt.get("forbidden_var"))
        out[f"{sid}/{fname}"] = {k: man[k] for k in ("n_cells", "n_features", "nnz", "data_dtype", "n_groups")}
    return out


# ---------------------------------------------------------------- features

def map_features(var, fmt: dict[str, Any], hgnc: HGNC, var_index: str | None = None):
    """One row per matrix column, in matrix order (T-D11 alignment), with HGNC resolution and a sum group.

    ``var_id: _index`` in the field map means the frame's declared index column (``var_index`` from the store
    manifest); a missing ID column is an error, never a silent fallback to row numbers."""
    import pandas as pd

    col = var_index if fmt["var_id"] == "_index" else fmt["var_id"]
    if col not in var:
        raise KeyError(f"feature ID column {col!r} not in var columns {list(var.columns)}")
    ids = var[col].astype(str).to_numpy()
    scol = var_index if fmt.get("var_symbol") == "_index" else fmt.get("var_symbol")
    syms = var[scol].astype(str).to_numpy() if scol in var else np.array([""] * len(ids))
    species = fmt.get("var_species")  # e.g. {prefix: ENSG}: a combined human+mouse reference keeps human features only
    rows = []
    for j, (e, s) in enumerate(zip(ids, syms)):
        if species and not e.startswith(species["prefix"]):
            rows.append({"feature_idx": j, "source_id": e, "source_symbol": s, "hgnc_id": None, "hgnc_symbol": None,
                         "how": "non_target_species", "symbol_agrees": None, "ambiguous_candidates": ""})
            continue
        r = hgnc.resolve_pair(s, e)
        sym_check = hgnc.resolve(s) if s else None
        agree = None if sym_check is None or not sym_check.hgnc_id or not r.hgnc_id else sym_check.hgnc_id == r.hgnc_id
        rows.append({"feature_idx": j, "source_id": e, "source_symbol": s, "hgnc_id": r.hgnc_id,
                     "hgnc_symbol": r.symbol, "how": r.how, "symbol_agrees": agree,
                     "ambiguous_candidates": "|".join(r.candidates)})
    df = pd.DataFrame(rows)
    df["drop_reason"] = ""
    df.loc[df["hgnc_id"].isna(), "drop_reason"] = "unmapped:" + df["how"]
    # duplicates (spec §6.1 step 3): sum only when the mapping is unambiguous. An Ensembl-matched feature wins over
    # features that reached the same HGNC gene through the author-symbol fallback; mixed fallbacks are dropped.
    for hid, grp in df[df["hgnc_id"].notna()].groupby("hgnc_id"):
        if len(grp) < 2:
            continue
        ens = grp[grp["how"] == "ensembl"]
        if len(ens) == 1:
            df.loc[grp.index.difference(ens.index), "drop_reason"] = "duplicate_of_ensembl_matched_feature"
        elif len(ens) == 0 and grp["how"].nunique() == 1 and grp["source_symbol"].nunique() == 1:
            pass  # identical author symbol, same rule: unambiguous -> summed
        else:
            df.loc[grp.index, "drop_reason"] = "ambiguous_duplicate"
    mapped = df["hgnc_id"].notna() & (df["drop_reason"] == "")
    dup = df[mapped].groupby("hgnc_id")["feature_idx"].transform("count")
    df["n_features_same_hgnc"] = 0
    df.loc[mapped, "n_features_same_hgnc"] = dup.astype(int)
    # sum group: the first feature index of the HGNC gene; unmapped features have none (dropped, recorded)
    first = df[mapped].groupby("hgnc_id")["feature_idx"].transform("min")
    df["sum_group"] = -1
    df.loc[mapped, "sum_group"] = first.astype(int)
    df["in_mapped_universe"] = mapped
    return df


def feature_summary(fdf) -> dict[str, Any]:
    return {"n_features": int(len(fdf)), "n_mapped": int(fdf["in_mapped_universe"].sum()),
            "by_how": {k: int(v) for k, v in fdf["how"].value_counts().sort_index().items()},
            "n_symbol_disagree": int((fdf["symbol_agrees"] == False).sum()),  # noqa: E712
            "n_hgnc_with_multiple_features": int((fdf.drop_duplicates("hgnc_id")["n_features_same_hgnc"] > 1).sum()),
            "drop_reasons": {k: int(v) for k, v in fdf.loc[fdf["drop_reason"] != "", "drop_reason"]
                             .str.split(":").str[0].value_counts().sort_index().items()},
            "symbol_disagreements": fdf.loc[fdf["symbol_agrees"] == False,  # noqa: E712
                                            ["source_id", "source_symbol", "hgnc_symbol"]].to_dict("records"),
            "unmapped_examples": fdf.loc[~fdf["in_mapped_universe"], "source_id"].head(10).tolist(),
            "duplicate_examples": fdf.loc[fdf["n_features_same_hgnc"] > 1, ["source_id", "source_symbol", "hgnc_symbol"]]
            .head(10).to_dict("records")}


# ---------------------------------------------------------------- constructs

def _is_control(fmt: dict[str, Any], first_row) -> bool:
    c = fmt["control"]
    v = first_row[c["column"]]
    if "equals" in c:
        return str(v) == str(c["equals"])
    return str(v) in {str(x) for x in c["in"]}


def parse_targets(fmt: dict[str, Any], first_row) -> tuple[list[str], list[str | None]]:
    """Target symbols (+ Ensembl IDs when the source provides them) for one construct group, per format.

    * ``target_symbol`` (+ ``target_ensembl``): one target per construct (Replogle/Nadig);
    * ``target_combination`` {column, sep}: order-free combinations ("A_B" == "B_A") (Norman/scPerturb);
    * ``genotypes`` {column, map}: an explicit, reviewed vector -> target-list map (Adamson); a vector missing
      from the map is never guessed (raises).
    """
    if "genotypes" in fmt:
        col = fmt["genotypes"]["column"]
        key = str(first_row[col])
        if key not in fmt["genotypes"]["map"]:
            raise UnresolvedTarget(f"vector {key!r} not in the declared genotype map")
        syms = list(fmt["genotypes"]["map"][key])
        return syms, [None] * len(syms)
    if "target_combination" in fmt:
        tc = fmt["target_combination"]
        syms = [x for x in str(first_row[tc["column"]]).split(tc["sep"]) if x]
        if tc.get("ensembl_column"):  # aligned Ensembl IDs in the same order (D08 exp6 gene pairs)
            ens = str(first_row[tc["ensembl_column"]]).split(tc["sep"])
            if len(ens) != len(syms):
                raise UnresolvedTarget(f"{len(syms)} symbols but {len(ens)} Ensembl IDs in {tc['ensembl_column']}")
            return syms, [e or None for e in ens]
        return syms, [None] * len(syms)
    sym = str(first_row[fmt["target_symbol"]])
    ecol = fmt.get("target_ensembl")
    return [sym], [str(first_row[ecol]) if ecol and ecol in first_row else None]


def context_of(meta: dict[str, Any], fmt: dict[str, Any], first_row) -> tuple[str, dict[str, Any]]:
    context = {"species": "human", **{k: meta[k] for k in sorted(meta)}}
    for c in fmt.get("context_columns", []):
        context[c] = str(first_row[c])
    return "|".join(f"{k}={context[k]}" for k in sorted(context)), context


def construct_columns(fmt_or_col) -> list[str]:
    c = fmt_or_col["construct"] if isinstance(fmt_or_col, dict) else fmt_or_col
    return list(c) if isinstance(c, (list, tuple)) else [c]


def construct_value(row, cols: list[str]) -> str:
    """Construct identity; several columns (e.g. compound, dose) are joined with '|' in declared order."""
    return "|".join(str(row[c]) for c in cols)


def merged_construct_spans(obs, groups, ccol, context_columns: list[str]) -> list[tuple[int, int]]:
    """Row spans of constructs: contiguous sort-key groups sharing (context columns, construct value) are one
    construct (e.g. Norman guide orientations A/B of the same sgRNA under ``construct: perturbation``). A construct
    whose groups are not contiguous is an error, never silently split."""
    spans: list[tuple[int, int]] = []
    keys: list[tuple] = []
    for _, r in groups.iterrows():
        a, b = int(r["start"]), int(r["stop"])
        first = obs.iloc[a]
        k = tuple(str(first[c]) for c in context_columns) + (construct_value(first, construct_columns(ccol)),)
        if keys and keys[-1] == k and spans[-1][1] == a:
            spans[-1] = (spans[-1][0], b)
        else:
            if k in keys:
                raise ValueError(f"construct {k} is not contiguous in the store sort order")
            spans.append((a, b))
            keys.append(k)
    return spans


def construct_table(store: CSRStore, fmt: dict[str, Any], meta: dict[str, Any], sid: str, fname: str, hgnc: HGNC,
                    features) -> Any:
    """One row per construct group of the store (sort-key group), with typed canonical intervention and QC.

    Contexts are the file metadata plus any ``context_columns`` (e.g. Adamson treatment); the matched control
    pool and the ≥100-control-cell check are per context (T-D03)."""
    import pandas as pd

    obs = store.obs
    g = store.groups
    ccols = construct_columns(fmt)
    guide, batch = fmt.get("guide"), fmt.get("batch")
    chem = fmt["intervention_kind"] == "chemical"
    cm = fmt.get("control_match", {"mode": "context"})
    hgnc_to_feature = dict(zip(features.loc[features.in_mapped_universe, "hgnc_id"],
                               features.loc[features.in_mapped_universe, "sum_group"]))
    rows = []
    for a, b in merged_construct_spans(obs, g, ccols, fmt.get("context_columns", [])):
        sl = obs.iloc[a:b]
        first = sl.iloc[0]
        ctx_key, _ctx = context_of(meta, fmt, first)
        is_ctrl = _is_control(fmt, first)
        parse_err = None
        try:
            syms, ens = ([], []) if (is_ctrl or chem) else parse_targets(fmt, first)
        except UnresolvedTarget as e:
            syms, ens, parse_err = [], [], e
        cval = construct_value(first, ccols)
        rec: dict[str, Any] = {"source_id": sid, "file": fname, "context_key": ctx_key, "construct": cval,
                               "target_symbol_src": "+".join(syms) if syms else (
                                   str(first[fmt["compound"]["column"]]) if chem else str(first.get(fmt.get(
                                       "target_symbol", ccols[0]), ""))),
                               "target_ensembl_src": "+".join(e for e in ens if e) or None, "is_control": is_ctrl,
                               "start": a, "stop": b, "n_cells": b - a}
        if guide and guide in sl:
            gu = sorted(set(sl[guide].astype(str)))
            rec["guide_ids"] = "|".join(gu)
            rec["n_guides"] = len(gu)
        if batch and batch in sl:
            rec["n_batches"] = int(sl[batch].nunique())
        if fmt.get("well_columns"):
            rec["n_wells"] = int(sl[list(fmt["well_columns"])].astype(str).drop_duplicates().shape[0])
        if fmt.get("replicate") and fmt["replicate"] in sl:
            rec["n_replicates"] = int(sl[fmt["replicate"]].nunique())
        rec["control_group"] = ""
        if cm["mode"] == "plate_matched" and not is_ctrl:
            rec["control_group"] = "+".join(sorted(set(sl[cm["column"]].astype(str))))
        reasons = []
        if is_ctrl:
            rec.update(hgnc_id=None, hgnc_symbol=None, how="control", intervention_key="control", order=0,
                       readthrough_constituents="", target_feature_idx=-1, target_feature_idxs="")
        elif chem:
            name = " ".join(str(first[fmt["compound"]["column"]]).split())  # whitespace-normalized source name
            dcol = fmt["dose"]
            unit = str(first[dcol["unit_column"]]) if "unit_column" in dcol else dcol["unit"]
            iv = chemical(name, float(first[dcol["column"]]), unit)
            rec.update(hgnc_id=None, hgnc_symbol=None, how="compound_source_name", intervention_key=iv.key(),
                       order=iv.order, readthrough_constituents="", target_feature_idx=-1, target_feature_idxs="",
                       compound_id=iv.components[0].target, dose_value=float(first[dcol["column"]]), dose_unit=unit)
        else:
            try:
                if parse_err is not None:
                    raise parse_err
                # ``strength`` (D09 titration): the guide is part of the intervention identity (P09t levels)
                strength = str(first[fmt["strength"]]) if fmt.get("strength") else None
                if fmt.get("strength") and not strength:
                    raise UnresolvedTarget(f"empty {fmt['strength']} for a titration construct")
                iv = genetic(fmt["intervention_kind"], syms, hgnc, ensembl=ens, strength=strength)
                hids = list(iv.targets())
                hows = sorted({hgnc.resolve_pair(s, e).how for s, e in zip(syms, ens)})
                rec.update(hgnc_id="+".join(hids), hgnc_symbol="+".join(hgnc.symbol(h) for h in hids),
                           how="+".join(hows), intervention_key=iv.key(), order=iv.order,
                           readthrough_constituents="|".join(c for h in hids for c in hgnc.readthrough_constituents(h)),
                           target_feature_idx=int(hgnc_to_feature.get(hids[0], -1)) if iv.order == 1 else -1,
                           target_feature_idxs="|".join(str(int(hgnc_to_feature.get(h, -1))) for h in hids))
            except UnresolvedTarget as e:
                rec.update(hgnc_id=None, hgnc_symbol=None, how="unresolved", intervention_key=None, order=len(syms),
                           readthrough_constituents="", target_feature_idx=-1, target_feature_idxs="")
                reasons.append(f"unresolved_target:{e}")
        if not is_ctrl and rec["n_cells"] < MIN_ARM_CELLS:
            reasons.append(f"lt_{MIN_ARM_CELLS}_cells")
        rec["exclusion_reasons"] = ";".join(reasons)
        rows.append(rec)
    df = pd.DataFrame(rows)
    # C4 primary construct per (context, intervention): most cells; ties by construct ID. Outcome-blind.
    df["primary_construct"] = False
    tr = df[~df.is_control & df.intervention_key.notna()]
    if len(tr):
        order = tr.sort_values(["context_key", "intervention_key", "n_cells", "construct"],
                               ascending=[True, True, False, True])
        df.loc[order.drop_duplicates(["context_key", "intervention_key"]).index, "primary_construct"] = True
    n_ctrl = df[df.is_control].groupby("context_key")["n_cells"].sum()
    df["context_control_cells"] = df.context_key.map(n_ctrl).fillna(0).astype(int)
    df["matched_control_cells"] = df["context_control_cells"]
    if cm["mode"] == "plate_matched":
        # matched control = vehicle cells of the same context on the arm's own plates (A3; DR-014)
        cells: dict[tuple[str, str], int] = {}
        for ck, a, b in zip(df.context_key[df.is_control], df.start[df.is_control], df.stop[df.is_control]):
            for v, n in obs.iloc[int(a):int(b)][cm["column"]].astype(str).value_counts().items():
                cells[(ck, v)] = cells.get((ck, v), 0) + int(n)
        for i in df.index[~df.is_control]:
            ck, plates = df.at[i, "context_key"], df.at[i, "control_group"].split("+")
            df.at[i, "matched_control_cells"] = sum(cells.get((ck, v), 0) for v in plates)
            if any((ck, v) not in cells for v in plates):  # a plate with no vehicle well: never borrow another plate's
                df.at[i, "exclusion_reasons"] = ";".join(x for x in (df.at[i, "exclusion_reasons"],
                                                                     "plate_without_vehicle") if x)
    df["qc_pass"] = (~df.is_control) & (df.exclusion_reasons == "") & (df.matched_control_cells >= MIN_CONTROL_CELLS)
    df["condition_id"] = [
        f"{sid}:{hashlib.sha256(ck.encode()).hexdigest()[:8]}:{k or 'unresolved'}:{c}"
        for ck, k, c in zip(df.context_key, df.intervention_key, df.construct)]
    return df


def library_crosscheck(store: CSRStore, fmt: dict[str, Any]) -> dict[str, Any]:
    col = fmt["library_size"]["column"]
    lib = store.obs[col].to_numpy(dtype=np.float64)
    rs = store.row_sum.astype(np.float64)
    ratio = rs / np.maximum(lib, 1)
    return {"column": col, "n_cells": int(len(lib)), "n_row_sum_gt_library": int((rs > lib + 0.5).sum()),
            "ratio_row_sum_over_library_quantiles": {q: float(np.quantile(ratio, q)) for q in (0.0, 0.01, 0.5, 0.99, 1.0)},
            "pearson_r": float(np.corrcoef(rs, lib)[0, 1]) if len(lib) > 1 else None,
            "frac_equal": float(np.mean(np.abs(rs - lib) <= 0.5)),
            # invariant: stored features are a subset of the library, so a row sum can never exceed it
            "passes": bool((rs <= lib + 0.5).all())}


def construct_summary(df) -> dict[str, Any]:
    tr = df[~df.is_control]
    prim = tr[tr.primary_construct]
    return {"n_constructs": int(len(df)), "n_control_constructs": int(df.is_control.sum()),
            "n_control_cells": int(df.loc[df.is_control, "n_cells"].sum()),
            "n_treated_constructs": int(len(tr)), "n_targets": int(tr.intervention_key.nunique()),
            "n_unresolved_targets": int((tr.how == "unresolved").sum()),
            "by_how": {k: int(v) for k, v in tr.how.value_counts().sort_index().items()},
            "n_readthrough_targets": int((tr.readthrough_constituents != "").sum()),
            "n_targets_primary_qc_pass": int(prim.qc_pass.sum()),
            "n_single_targets_not_in_feature_universe": int(((prim.order == 1) & (prim.target_feature_idx < 0)
                                                              & (prim.how != "compound_source_name")).sum()),
            "cells_per_primary_construct_quantiles": {
                q: float(np.quantile(prim.n_cells, q)) for q in (0.0, 0.1, 0.5, 0.9, 1.0)} if len(prim) else None,
            "exclusions": {k: int(v) for k, v in tr.exclusion_reasons.str.split(";").explode()
                           .replace("", np.nan).dropna().str.split(":").str[0].value_counts().items()}}


def process_file(root: Path, sid: str, fname: str, meta: dict[str, Any], fmt: dict[str, Any], hgnc: HGNC) -> dict:
    sp = store_path(root, sid, fname)
    store = CSRStore(sp)
    fdf = map_features(store.var, fmt, hgnc, store.manifest["var_index"])
    cdf = construct_table(store, fmt, meta, sid, fname, hgnc, fdf)
    lib = library_crosscheck(store, fmt)
    tables = root / "canonical" / sid / "_tables"
    tables.mkdir(parents=True, exist_ok=True)
    stem = sp.name
    for name, df in (("features", fdf), ("constructs", cdf)):
        tmp = tables / f".{stem}.{name}.parquet.tmp"
        df.to_parquet(tmp, index=False)
        os.replace(tmp, tables / f"{stem}.{name}.parquet")
    rep = {"source_id": sid, "file": fname, "store": str(sp), "hgnc_sha256": hgnc.sha256,
           "store_manifest_sha256": hashlib.sha256((sp / "manifest.json").read_bytes()).hexdigest(),
           "features": feature_summary(fdf), "constructs": construct_summary(cdf), "library": lib,
           "thresholds": {"min_arm_cells": MIN_ARM_CELLS, "min_control_cells": MIN_CONTROL_CELLS}}
    (tables / f"{stem}.qc.json").write_text(json.dumps(rep, indent=1, sort_keys=True, default=str))
    return rep
