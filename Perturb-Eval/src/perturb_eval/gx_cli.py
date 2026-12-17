"""`perturb-eval gx ...`: gate GX-b, the extended sources D08/D09/D11 through the core pipeline (DR-022, DR-031).

Every command reuses the core functions (``data.build``, ``data.csr_store``, ``data.outcomes``, ``data.labels``,
``data.contrast``, ``data.combination``, ``data.dose``) on ``configs/field_maps_gx.yaml``. Outputs that core commands
glob (family label/panel directories, splits, lineage, exposure, responsiveness) are written under ``$PE/derived/gx``
so that no existing artifact or later core rebuild changes; per-source stores, tables and outcomes use the usual
per-source locations (``$PE/canonical/<sid>``, ``$PE/derived/outcomes/<sid>``), which core commands never iterate for
these source ids.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Optional

import typer

from .paths import PKG_ROOT, resolve_root

gx_app = typer.Typer(no_args_is_help=True, help="GX-b: extended sources D08/D09/D11 (stores, outcomes, labels)")

GX_SOURCES = ("D08", "D09", "D11")


def _receipt(obj: dict) -> None:
    typer.echo(json.dumps(obj, indent=2, sort_keys=True, default=str))


def _ext() -> str:
    from .data.build import EXTENDED_FIELD_MAPS

    return EXTENDED_FIELD_MAPS


def gx_dir(r: Path) -> Path:
    return r / "derived" / "gx"


def _sha_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def _write_json(p: Path, obj: Any) -> str:
    p.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(obj, indent=1, sort_keys=True, default=str)
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_text(data)
    tmp.replace(p)
    return hashlib.sha256(data.encode()).hexdigest()


def _incident(title: str, body: dict[str, Any]) -> Path:
    """Hard stop: write an incident note under docs/decisions/ (spec hard stops) and return its path."""
    from datetime import datetime, timezone

    day = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    p = PKG_ROOT / "docs" / "decisions" / f"INCIDENT-{day}-gxb-{title}.md"
    text = (f"# INCIDENT {day}: GX-b hard stop ({title})\n\nStatus: open. Gate GX-b stopped this source.\n\n"
            f"```json\n{json.dumps(body, indent=1, sort_keys=True, default=str)}\n```\n")
    p.write_text(text)
    return p


# ---------------------------------------------------------------------------------------------------- sources

@gx_app.command("check-sources")
def gx_check_sources(rehash: bool = typer.Option(True, "--rehash/--no-rehash"),
                     root: Optional[str] = typer.Option(None, "--root")) -> None:
    """Receipts of D08/D09/D11 all true and equal to locks/sources.lock.json; D08/D09 raw files re-hashed against
    their receipts (Tahoe shards are re-hashed shard by shard inside ``tahoe-bucket``). Mismatch = hard stop."""
    r = resolve_root(root)
    lock = json.loads((PKG_ROOT / "locks" / "sources.lock.json").read_text())
    out: dict[str, Any] = {"receipts": {}, "rehash": {}}
    bad = []
    for p in sorted((r / "raw" / "_receipts").glob("D*.json")):
        rec = json.loads(p.read_text())
        if rec.get("source_id") not in GX_SOURCES:
            continue
        key = f"{rec['source_id']}/{rec['name']}"
        le = lock["entries"].get(key, {})
        ok_checks = all(v is True for v in (rec.get("checks") or {}).values()) and bool(rec.get("checks"))
        ok_lock = le.get("sha256") == rec.get("sha256") and le.get("files") == rec.get("files")
        out["receipts"][key] = {"checks_true": ok_checks, "equals_lock": ok_lock}
        if not (ok_checks and ok_lock):
            bad.append(key)
        if rehash and rec.get("sha256") and rec["source_id"] in ("D08", "D09"):
            f = r / "raw" / rec["source_id"] / rec["name"]
            got = _sha_file(f)
            out["rehash"][key] = {"sha256": got, "matches_receipt": got == rec["sha256"],
                                  "bytes": f.stat().st_size, "bytes_match": f.stat().st_size == rec.get("bytes")}
            if got != rec["sha256"]:
                bad.append(key)
    out["hard_stop"] = sorted(set(bad))
    out["passes"] = not bad and bool(out["receipts"])
    sha = _write_json(gx_dir(r) / "sources_check.json", out)
    if bad:
        print(f"[gx] HARD STOP: {bad}; incident {_incident('source-integrity', out)}", file=sys.stderr)
        _receipt({"passes": False, "hard_stop": bad})
        raise SystemExit(3)
    _receipt({"passes": True, "n_receipts": len(out["receipts"]), "n_rehashed": len(out["rehash"]),
              "sha256": sha})


@gx_app.command("tahoe-bucket")
def gx_tahoe_bucket(part: int = typer.Option(..., "--part"), parts: int = typer.Option(40, "--parts"),
                    root: Optional[str] = typer.Option(None, "--root")) -> None:
    """D11 phase 1 for one contiguous shard range: verify each shard's sha256, stream row groups, prove integrality,
    bucket rows per cell line (``canonical/D11/_import/_buckets``)."""
    import yaml

    from .data.build import load_field_maps
    from .data.importers.tahoe import TahoeHardStop, bucket_part

    r = resolve_root(root)
    fmt = load_field_maps(_ext())["formats"]["tahoe100m"]
    if int(fmt["bucket_parts"]) != parts:
        raise SystemExit(f"--parts {parts} != field map bucket_parts {fmt['bucket_parts']}")
    sel = yaml.safe_load((PKG_ROOT / "configs" / "selections" / "D11_tahoe_subset.yaml").read_text())
    lock = json.loads((PKG_ROOT / "locks" / "sources.lock.json").read_text())
    try:
        man = bucket_part(r, part, parts, r / fmt["bucket_dir"], lock=lock, plates=list(sel["plates"]))
    except TahoeHardStop as e:
        print(f"[gx] HARD STOP D11 part {part}: {e}; incident {_incident(f'd11-part{part:03d}', {'part': part, 'error': str(e)})}",
              file=sys.stderr)
        raise SystemExit(3)
    _receipt({k: man[k] for k in ("part", "n_shards", "rows_kept", "rows_dropped_other_plates", "max_count")}
             | {"n_cell_lines": len(man["cell_lines"])})


@gx_app.command("build-stores")
def gx_build_stores(only: Optional[list[str]] = typer.Option(None, "--only"),
                    file: Optional[list[str]] = typer.Option(None, "--file"),
                    scratch: Optional[str] = typer.Option(None, "--scratch"),
                    root: Optional[str] = typer.Option(None, "--root")) -> None:
    """Import (verified inputs) + canonical CSR store for extended files (same ``build_store`` as the core)."""
    from .data.build import build_stores
    from .data.sources import SourceHardStop

    r = resolve_root(root)
    try:
        res = build_stores(r, only=only, files=file, scratch_root=Path(scratch) if scratch else None,
                           field_maps=_ext())
    except (SourceHardStop, ValueError) as e:
        if "non-integer" in str(e) or isinstance(e, SourceHardStop) or "HardStop" in type(e).__name__:
            print(f"[gx] HARD STOP: {e}; incident {_incident('store', {'only': only, 'file': file, 'error': str(e)})}",
                  file=sys.stderr)
            raise SystemExit(3)
        raise
    _receipt(res)


@gx_app.command("tables")
def gx_tables(only: Optional[list[str]] = typer.Option(None, "--only"),
              file: Optional[list[str]] = typer.Option(None, "--file"),
              root: Optional[str] = typer.Option(None, "--root")) -> None:
    """Feature (HGNC) + construct tables, library cross-check and partition proof per extended store."""
    from .data.build import file_specs, process_file, store_path
    from .data.hgnc import HGNC

    r = resolve_root(root)
    h = HGNC(r / "raw" / "REF_HGNC" / "hgnc_complete_set.txt")
    out = {}
    stops = []
    for sid, fname, meta, fmt in file_specs(only, _ext()):
        if file and fname not in file:
            continue
        sp = store_path(r, sid, fname)
        if not (sp / "manifest.json").exists():
            out[f"{sid}/{fname}"] = "store not built"
            continue
        rep = process_file(r, sid, fname, meta, fmt, h)
        cons = __import__("pandas").read_parquet(r / "canonical" / sid / "_tables" / f"{sp.name}.constructs.parquet")
        man = json.loads((sp / "manifest.json").read_text())
        spans = sorted(zip(cons.start, cons.stop))
        part = (int(cons.n_cells.sum()) == man["n_cells"] and spans[0][0] == 0
                and all(b == c for (_, b), (c, _) in zip(spans, spans[1:])) and spans[-1][1] == man["n_cells"])
        if not part:
            stops.append(f"{sid}/{fname}: construct table does not partition the store")
        out[f"{sid}/{fname}"] = {"features": {k: rep["features"][k] for k in ("n_features", "n_mapped")},
                                 "constructs": {k: rep["constructs"][k] for k in
                                                ("n_targets", "n_targets_primary_qc_pass", "n_control_cells")},
                                 "library_passes": rep["library"]["passes"], "partitions_store": part}
    if stops:
        print(f"[gx] HARD STOP: {stops}; incident {_incident('tables', {'stops': stops})}", file=sys.stderr)
        _receipt(out)
        raise SystemExit(3)
    _receipt(out)


# ---------------------------------------------------------------------------------------------------- outcomes

@gx_app.command("outcomes")
def gx_outcomes(only: Optional[list[str]] = typer.Option(None, "--only"),
                file: Optional[list[str]] = typer.Option(None, "--file"),
                draws: int = typer.Option(2000, "--draws"),
                root: Optional[str] = typer.Option(None, "--root")) -> None:
    """Matched-control outcomes per context with the core ``compute_context`` (same policy, Philox keys and control
    rules: pooled non-targeting per sample for D08/D09, plate-matched DMSO_TF for D11)."""
    import pandas as pd

    from .data.build import file_specs, store_path
    from .data.csr_store import CSRStore
    from .data.effects import LabelPolicy
    from .data.outcomes import compute_context, outcome_path

    r = resolve_root(root)
    pol = LabelPolicy(bootstrap_draws=draws)
    out = {}
    for sid, fname, meta, fmt in file_specs(only, _ext()):
        if file and fname not in file:
            continue
        sp = store_path(r, sid, fname)
        tables = r / "canonical" / sid / "_tables"
        c = pd.read_parquet(tables / f"{sp.name}.constructs.parquet")
        f = pd.read_parquet(tables / f"{sp.name}.features.parquet")
        ctxs = sorted(c.context_key.unique())
        store = CSRStore(sp)
        for ctx in ctxs:
            sub = c[c.context_key == ctx].reset_index(drop=True)
            if not ((~sub.is_control) & sub.qc_pass).any():
                out[f"{sid}/{fname}/{ctx}"] = "no QC-passing treated arm"
                continue
            dest = outcome_path(r, sid, sp.name, ctx, len(ctxs))
            if dest.exists() and dest.with_suffix(".json").exists():
                rep = json.loads(dest.with_suffix(".json").read_text())
                if rep.get("policy_sha256") == pol.sha256() and _sha_file(dest) == rep.get("outcomes_sha256"):
                    out[f"{sid}/{fname}/{dest.name}"] = {"skipped_existing": rep["outcomes_sha256"]}
                    continue
            rep = compute_context(store, sub, f, fmt, pol, dest, source_id=sid, context_key=ctx)
            out[f"{sid}/{fname}/{dest.name}"] = {k: rep[k] for k in ("context_key", "n_conditions", "n_universe",
                                                                    "n_control_cells", "outcomes_sha256",
                                                                    "policy_sha256", "timing_s")}
    _receipt(out)


# ---------------------------------------------------------------------------------------------------- lineage

def _d11_drug_cids(r: Path) -> dict[str, str]:
    """Stripped D11 drug name -> PubChem CID ('' when missing) from the receipt-verified Tahoe drug metadata, for the
    drugs of the frozen selection's plates only."""
    import pandas as pd
    import yaml

    from .data.importers.tahoe import load_receipts, sample_design, verified_metadata

    _, meta_rec = load_receipts(r, json.loads((PKG_ROOT / "locks" / "sources.lock.json").read_text()))
    sel = yaml.safe_load((PKG_ROOT / "configs" / "selections" / "D11_tahoe_subset.yaml").read_text())
    sm = pd.read_parquet(verified_metadata(r, meta_rec, "metadata/sample_metadata.parquet"))
    sm = sm[sm.plate.isin(sel["plates"])]
    drugs = sorted({v[1] for v in sample_design(sm).values()} - {"DMSO_TF"})
    dm = pd.read_parquet(verified_metadata(r, meta_rec, "metadata/drug_metadata.parquet"))
    cid = {str(d).strip(): ("" if pd.isna(c) else str(int(c))) for d, c in zip(dm.drug, dm.pubchem_cid)}
    return {d: cid.get(d, "") for d in drugs}


@gx_app.command("pubchem")
def gx_pubchem(root: Optional[str] = typer.Option(None, "--root")) -> None:
    """Pin PubChem parent-compound identity for D06 names and D11 CIDs under $PE/raw/REF_PUBCHEM (network; login
    node). Run once; the lineage step reads only the pinned file."""
    import pandas as pd

    from .data import pubchem

    r = resolve_root(root)
    d06 = pd.read_parquet(r / "canonical" / "D06" / "_tables" / "SrivatsanTrapnell2020_sciplex3.constructs.parquet")
    names = sorted(set(d06.loc[~d06.is_control & d06.intervention_key.notna(), "target_symbol_src"].astype(str)))
    out = r / "raw" / "REF_PUBCHEM"
    if (out / (pubchem.REGISTRY + ".receipt.json")).exists():
        raise SystemExit(f"{out} already pinned; refusing to re-fetch (delete deliberately to re-pin)")
    _receipt(pubchem.fetch(names, _d11_drug_cids(r), out))


@gx_app.command("strength")
def gx_strength(root: Optional[str] = typer.Option(None, "--root")) -> None:
    """D09 KD-1 knockdown strength (DR-031 §4, frozen before use): target-gene expression only."""
    import pandas as pd

    from .data.build import file_specs, store_path
    from .data.csr_store import CSRStore
    from .data.titration import knockdown_strength

    r = resolve_root(root)
    frames = []
    for sid, fname, meta, fmt in file_specs(["D09"], _ext()):
        sp = store_path(r, sid, fname)
        tabs = r / "canonical" / sid / "_tables"
        cons = pd.read_parquet(tabs / f"{sp.name}.constructs.parquet")
        feats = pd.read_parquet(tabs / f"{sp.name}.features.parquet")
        st = CSRStore(sp)
        for ctx in sorted(cons.context_key.unique()):
            frames.append(knockdown_strength(st, cons, feats, fmt, sid, sp.name, ctx))
    df = pd.concat(frames, ignore_index=True)
    p = gx_dir(r) / "D09_strength.parquet"
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".tmp")
    df.to_parquet(tmp, index=False)
    tmp.replace(p)
    ser = df.drop_duplicates("target_hgnc")
    rep = {"rule": "KD-1", "sha256": _sha_file(p), "n_arms": int(len(df)), "n_targets": int(df.target_hgnc.nunique()),
           "series_status": {k: int(v) for k, v in ser.series_status.value_counts().items()},
           "levels_per_series": {str(k): int(v) for k, v in
                                 ser[ser.series_status == "series"].n_levels.value_counts().sort_index().items()},
           "kd_quantiles_levels": {q: float(df.loc[df.level_rank > 0, "kd"].quantile(q)) for q in (0, .1, .5, .9, 1)}}
    _write_json(p.with_suffix(".json"), rep)
    _receipt(rep)


def _gx_cfg() -> dict[str, Any]:
    import yaml

    return yaml.safe_load((PKG_ROOT / "configs" / "gx.yaml").read_text())


def _tables(r: Path, field_maps: str = "field_maps.yaml", only: Optional[list[str]] = None) -> dict:
    import pandas as pd

    from .data.build import file_specs, store_path

    out = {}
    for sid, fname, meta, fmt in file_specs(only, field_maps):
        stem = store_path(r, sid, fname).name
        tp = r / "canonical" / sid / "_tables" / f"{stem}.constructs.parquet"
        if tp.exists():
            out[(sid, stem)] = pd.read_parquet(tp)
    return out


def _compound_keys(r: Path) -> dict[str, str]:
    """compound_id (as construct tables write it) -> PubChem identity key, for D06 and D11 compounds."""
    from .data import pubchem

    reg = pubchem.load(r / "raw" / "REF_PUBCHEM")
    d06, d11 = pubchem.identity_keys(reg)
    out = {f"compound:{' '.join(n.split())}": k for n, k in d06.items()}
    for n, k in d11.items():
        cid = f"compound:{' '.join(n.split())}"
        if cid in out and out[cid] != k:
            out[cid + "#d11"] = k  # same source name, different identity: recorded, both kept
        else:
            out[cid] = k
    return out


@gx_app.command("lineage")
def gx_lineage(root: Optional[str] = typer.Option(None, "--root")) -> None:
    """Extended material + target-identity graphs (core graphs copied verbatim, GX nodes/edges appended; DR-031 §7)."""
    from .data.gx_extend import cell_line_spans, extend_material, extend_targets
    from .data.hgnc import HGNC
    from .data.lineage_build import load_graph, save_graph

    r = resolve_root(root)
    hgnc = HGNC(r / "raw" / "REF_HGNC" / "hgnc_complete_set.txt")
    core_t = _tables(r)
    new_t = _tables(r, _ext())
    ck = _compound_keys(r)
    mat_core = load_graph(r / "derived" / "lineage" / "material.json")
    tgt_core = load_graph(r / "derived" / "lineage" / "targets.json")
    mat, rep = extend_material(mat_core, core_t, new_t, hgnc, ck)
    spans = cell_line_spans(mat)
    new_h = {h for df in new_t.values() for h in df.loc[~df.is_control & df.hgnc_id.notna(), "hgnc_id"]
             for h in str(h).split("+")}  # hgnc_id joins HGNC ids (never compound names) with "+"
    comps_new = {c for (sid, _), df in new_t.items() if sid == "D11"
                 for c in df.loc[~df.is_control & df.intervention_key.notna(), "compound_id"]}
    comps_core = {c for (sid, _), df in core_t.items() if sid == "D06"
                  for c in df.loc[~df.is_control & df.intervention_key.notna(), "compound_id"]}
    ct = {c: ck[c] for c in sorted(comps_new | comps_core) if c in ck}
    tgt, trep = extend_targets(tgt_core, new_h, hgnc, ct, comps_new)
    d = gx_dir(r) / "lineage"
    out = {"material_sha256": save_graph(mat, d / "material.json"), "targets_sha256": save_graph(tgt, d / "targets.json"),
           "core_material_digest": mat_core.digest(), "core_targets_digest": tgt_core.digest(),
           "material": rep, "targets": trep, "T-L01_components_spanning_cell_lines": dict(list(spans.items())[:10]),
           "T-L01_passes": not spans,
           "d11_compounds_with_identity": sum(1 for c in comps_new if c in ck), "n_d11_compounds": len(comps_new),
           "d11_d06_shared_identity": len({ck[c] for c in comps_new if c in ck} & {ck[c] for c in comps_core if c in ck})}
    _write_json(d / "lineage_report.json", out)
    _receipt({k: v for k, v in out.items() if k not in ("material",)} | {"links": rep["links"],
                                                                        "soft_links": rep["soft_links"]})
    if spans:
        print(f"[gx] HARD STOP: material components span cell lines; incident "
              f"{_incident('lineage', {'spans': dict(list(spans.items())[:20])})}", file=sys.stderr)
        raise SystemExit(3)


def _units(r: Path, tables: dict, study_of: dict[str, str]):
    """Units of the given tables with T-L10 exposure attached (same rule as `splits build`)."""
    from .data.exposure import LEVEL_ORDER, condition_table, load_index
    from .data.hgnc import HGNC
    from .data.lineage_build import cond_node
    from .splits.build import units_from_tables

    hgnc = HGNC(r / "raw" / "REF_HGNC" / "hgnc_complete_set.txt")
    idx = load_index(PKG_ROOT / "locks" / "exposure" / "inventory.v1.json", lambda s: hgnc.resolve(s).hgnc_id)
    units = units_from_tables(tables, study_of)
    # DR-038: the core unit builder splits keys on a bare "+"; a compound name containing "+" would become a fake
    # "mixed" unit. The extended sources have none (checked here, loudly), so their units are the core ones.
    from .data.interventions import key_modality

    bad = [u.node for u in units if key_modality(u.node.split(":", 4)[4]) != u.modality]
    if bad:
        raise SystemExit(f"{len(bad)} new units disagree with the DR-038 key helpers: {bad[:3]}")
    ex = condition_table(idx, tables)
    worst: dict[str, str] = {}
    for row in ex.itertuples(index=False):
        n = cond_node(row.source_id, row.store, row.intervention_key, row.context_key)
        lev = row.level if isinstance(row.level, str) else None
        cur = worst.get(n)
        if lev and (cur is None or cur == "none" or LEVEL_ORDER.index(lev) < LEVEL_ORDER.index(cur)):
            worst[n] = lev
        elif cur is None:
            worst[n] = "none"
    # T-L10 is keyed by core source id, so a new-source condition can never match by itself. Report what is known:
    # a D02 target-level pilot exposure in the same cell line carries over to the same CRISPRi target in D08/D09
    # (same lab, line and system); everything else is "not in the inventory", never "audited, no overlap".
    from .data.exposure import _line

    def via_d02(u) -> str | None:
        if u.modality != "crispri" or u.source_id not in ("D08", "D09"):
            return None
        levs = [lv for t in u.targets for _, lv in idx.by_target.get(("D02", _line(u.cell_line), t), [])]
        return min(levs, key=LEVEL_ORDER.index) if levs else None

    for u in units:
        lev = worst[u.node]
        if lev != "none":
            u.exposure = f"development_exposed:{lev}"
        elif via_d02(u):
            u.exposure = f"development_exposed_via_D02_target:{via_d02(u)}"
        else:
            u.exposure = "not_in_exposure_inventory"
    return units, ex


@gx_app.command("splits")
def gx_splits(rebuild_check: bool = typer.Option(True, "--rebuild-check/--no-rebuild-check"),
              root: Optional[str] = typer.Option(None, "--root")) -> None:
    """Additive split extension (DR-031 §5): new units only; core assignments are read, never written."""
    import pandas as pd

    from .data.gx_extend import audit_union, changed_if_rebuilt, coverage_new, extend_profile
    from .data.hgnc import HGNC
    from .data.lineage_build import load_graph
    from .data.titration import titration_levels
    from .evidence.knowledge import Knowledge
    from .splits.assign import Unit
    from .splits.build import build_all, load_profiles

    r = resolve_root(root)
    cfg = load_profiles()
    ext = _gx_cfg()
    v = cfg["split_version"]
    core_dir = r / "derived" / "splits" / v
    core_units = [Unit(**{k: (tuple(x) if k == "targets" else x) for k, x in d.items()})
                  for d in json.loads((core_dir / "units.json").read_text())]
    new_units, ex = _units(r, _tables(r, _ext()), ext["study_of"])
    clash = {u.node for u in new_units} & {u.node for u in core_units}
    if clash:
        raise SystemExit(f"new units collide with core units: {sorted(clash)[:3]}")
    mat = load_graph(gx_dir(r) / "lineage" / "material.json")
    tgt = load_graph(gx_dir(r) / "lineage" / "targets.json")
    missing = [u.node for u in new_units if u.node not in mat.nodes]
    if missing:
        raise SystemExit(f"{len(missing)} new units absent from the GX lineage graph: {missing[:3]}")
    ref = r / "raw" / "REF_HGNC"
    hgnc = HGNC(ref / "hgnc_complete_set.txt")
    kn = Knowledge(r / "raw" / "REF_REACTOME" / "ReactomePathways.gmt.zip",
                   r / "raw" / "REF_REACTOME" / "ReactomePathwaysRelation.txt", hgnc,
                   hierarchy_csv=ref / "hgnc_hierarchy.csv", gene_has_family_csv=ref / "hgnc_gene_has_family.csv")
    fam_cfg = next((p["family"] for p in cfg["profiles"].values() if p.get("family")), {"max_group_size": 50})
    allu = core_units + new_units
    fam = kn.family_of({t for u in allu for t in u.targets if t.startswith("HGNC:")},
                       max_group_size=fam_cfg["max_group_size"])
    st_p = gx_dir(r) / "D09_strength.parquet"
    titr = titration_levels(pd.read_parquet(st_p)) if st_p.exists() else {}
    harden = set(cfg.get("harden_soft", []))
    profiles = dict(cfg["profiles"]) | dict(ext.get("new_profiles", {}))
    d = gx_dir(r) / "splits" / f"{v}-{ext['split_version_suffix']}"
    d.mkdir(parents=True, exist_ok=True)
    done: dict[str, dict[str, str]] = {}
    index: dict[str, Any] = {"split_version": v, "core_dir": str(core_dir), "profiles": {},
                             "n_new_units": len(new_units), "n_core_units": len(core_units)}
    rebuilt = None
    if rebuild_check:
        rebuilt = build_all(allu, mat, tgt, fam, cfg)
    for pid, prof in profiles.items():
        cp = core_dir / f"{pid}.json"
        core_rec = json.loads(cp.read_text()) if cp.exists() else {}
        rec = extend_profile(pid, prof, core_rec, core_units, new_units, mat, tgt, fam, cfg, ext, done, titr)
        if rec["status"] != "built":
            index["profiles"][pid] = {"status": rec["status"]}
            _write_json(d / f"{pid}.json", rec)
            continue
        core_assign = core_rec.get("assignment", {})
        done[pid] = {**core_assign, **rec["assignment_new"]}
        rec["core_file_sha256"] = _sha_file(cp) if cp.exists() else None
        rec["audits"] = audit_union(pid, prof, core_assign, rec["assignment_new"], allu, mat, tgt, harden)
        rec["passes_audits"] = all(not x for x in rec["audits"].values())
        rec["coverage_new"] = coverage_new(rec["assignment_new"], new_units)
        if rebuilt is not None and pid in rebuilt and rebuilt[pid].get("status") == "built":
            rec["core_assignments_moved_by_full_rebuild"] = changed_if_rebuilt(core_rec, rebuilt[pid]["assignment"])
            rb = rebuilt[pid]["assignment"]
            rec["new_units_agreeing_with_full_rebuild"] = sum(1 for n, p in rec["assignment_new"].items()
                                                              if rb.get(n) == p)
        sha = _write_json(d / f"{pid}.json", rec)
        index["profiles"][pid] = {"counts_new": rec["counts_new"], "how": rec["how"],
                                  "passes_audits": rec["passes_audits"], "file_sha256": sha,
                                  "core_moved_by_full_rebuild": rec.get("core_assignments_moved_by_full_rebuild")}
    (d / "units_new.json").write_text(json.dumps([u.__dict__ for u in new_units], indent=0, sort_keys=True))
    ex.to_parquet(d / "exposure_new.parquet", index=False)
    _write_json(d / "index.json", index)
    _receipt(index)
    if not all(x.get("passes_audits", True) for x in index["profiles"].values()):
        print(f"[gx] HARD STOP: split audit failed; incident {_incident('splits', index)}", file=sys.stderr)
        raise SystemExit(3)


def _gx_splits(r: Path) -> tuple[str, dict[str, dict[str, str]]]:
    """Core assignments ∪ GX new-unit assignments, per built profile (core + GX-only profiles)."""
    from .splits.build import load_profiles

    v = load_profiles()["split_version"]
    ext = _gx_cfg()
    core_dir = r / "derived" / "splits" / v
    d = gx_dir(r) / "splits" / f"{v}-{ext['split_version_suffix']}"
    out = {}
    for p in sorted(d.glob("G*.json")):
        rec = json.loads(p.read_text())
        if rec.get("status") != "built":
            continue
        cp = core_dir / f"{rec['profile']}.json"
        core = json.loads(cp.read_text()).get("assignment", {}) if cp.exists() else {}
        if cp.exists() and rec.get("core_file_sha256") != _sha_file(cp):
            raise SystemExit(f"{cp} changed since the GX split extension was built")
        out[rec["profile"]] = {**core, **rec["assignment_new"]}
    if not out:
        raise SystemExit(f"no GX splits under {d}")
    return v, out


# ---------------------------------------------------------------------------------------------------- labels

def _frozen_policy(draws: int):
    """The frozen core label policy: configs/labels.yaml must exist with a policy_sha256 equal to the policy used.
    Never written here (DR-031 §8)."""
    import yaml

    from .data.effects import LabelPolicy

    p = PKG_ROOT / "configs" / "labels.yaml"
    if not p.exists():
        raise SystemExit("configs/labels.yaml does not exist yet: labels wait for the core freeze (DR-031 §8)")
    frozen = yaml.safe_load(p.read_text())
    pol = LabelPolicy(bootstrap_draws=draws)
    if not frozen.get("policy_sha256") or frozen["policy_sha256"] != pol.sha256() or frozen.get("policy") != pol.as_dict():
        raise SystemExit(f"label policy differs from the frozen configs/labels.yaml ({frozen.get('policy_sha256')} != "
                         f"{pol.sha256()})")
    return pol, frozen, _sha_file(p)


def _gx_label_contexts(r: Path, only: Optional[list[str]] = None, files: Optional[list[str]] = None):
    from .data.build import file_specs, store_path
    from .data.outcomes import outcome_index

    for sid, fname, meta, fmt in file_specs(only, _ext()):
        if files and fname not in files:
            continue
        stem = store_path(r, sid, fname).name
        for ctx, npz in sorted(outcome_index(r, sid).items()):
            if npz.name == f"{stem}.npz" or npz.name.startswith(stem + "."):
                yield sid, fname, stem, fmt, ctx, npz


def _labels_dir(r: Path, v: str) -> Path:
    return gx_dir(r) / "labels" / v


def _panels_dir(r: Path, v: str) -> Path:
    return gx_dir(r) / "panels" / v


def _knowledge(r: Path):
    from .data.hgnc import HGNC
    from .evidence.knowledge import Knowledge

    ref = r / "raw" / "REF_HGNC"
    hgnc = HGNC(ref / "hgnc_complete_set.txt")
    kn = Knowledge(r / "raw" / "REF_REACTOME" / "ReactomePathways.gmt.zip",
                   r / "raw" / "REF_REACTOME" / "ReactomePathwaysRelation.txt", hgnc,
                   hierarchy_csv=ref / "hgnc_hierarchy.csv", gene_has_family_csv=ref / "hgnc_gene_has_family.csv")
    return hgnc, kn


@gx_app.command("responsiveness")
def gx_responsiveness(draws: int = typer.Option(2000, "--draws"),
                      root: Optional[str] = typer.Option(None, "--root")) -> None:
    """TRAIN-only responsiveness for the NEW contexts per profile (core rule: own train arms, else pooled over every
    other context with train arms, core contexts included through their frozen core responsiveness files)."""
    import numpy as np
    import pandas as pd

    from .data.gx_extend import pooled_responsiveness
    from .data.labels import parents_of, train_fraction
    from .data.outcomes import Outcomes, context_tag

    r = resolve_root(root)
    pol, _, labels_sha = _frozen_policy(draws)
    v, splits = _gx_splits(r)
    core_rd = r / "derived" / "labels" / v / "responsiveness"
    # integer hit counts per (profile, context); the pooling rule is the core one (gx_extend.pooled_responsiveness)
    hits: dict[tuple[str, str], tuple[list[str], np.ndarray]] = {}
    arms: dict[tuple[str, str], int] = {}
    core_pins = {}
    # core contexts: integer hit counts restored from the frozen core files (frac = hits / n_train exactly)
    from .cli import _label_contexts  # core contexts (configs/field_maps.yaml)

    for sid, fname, stem, fmt, ctx, npz in _label_contexts(r):
        cid = f"{sid}/{stem}/{context_tag(ctx)}"
        ids = list(np.load(npz, allow_pickle=False)["hgnc_ids"])
        for prof in splits:
            fn = core_rd / f"{prof}__{cid.replace('/', '__')}.npz"
            if not fn.exists():  # GX-only profiles (G08ti/G08te): no core units, no core train arms
                arms[(prof, cid)] = 0
                continue
            z = np.load(fn, allow_pickle=False)
            core_pins[fn.name] = _sha_file(fn)
            n = int(z["n_train"]) if str(z["source"]) == "same_context_train" else 0
            arms[(prof, cid)] = n
            if n:
                hits[(prof, cid)] = (ids, np.rint(np.asarray(z["frac"], dtype=np.float64) * n))
    new = []
    for sid, fname, stem, fmt, ctx, npz in _gx_label_contexts(r):
        cons = pd.read_parquet(r / "canonical" / sid / "_tables" / f"{stem}.constructs.parquet")
        o = Outcomes(npz)
        par = parents_of(cons[cons.context_key == ctx], sid, stem)
        cid = f"{sid}/{stem}/{context_tag(ctx)}"
        ids = list(o.hgnc_ids)
        new.append((cid, ids))  # gene ids only: never keep 50 D11 outcome arrays in memory
        for prof, assign in splits.items():
            rows = np.array(sorted(o.row[c] for c, node in zip(par.condition_id, par.node)
                                   if assign.get(node) == "train"), dtype=np.int64)
            frac = train_fraction(o, rows, pol)
            arms[(prof, cid)] = len(rows)
            if len(rows):
                hits[(prof, cid)] = (ids, np.rint(np.asarray(frac, dtype=np.float64) * len(rows)))
        del o
    res = pooled_responsiveness(hits, arms, new, list(splits))
    d = _labels_dir(r, v) / "responsiveness"
    d.mkdir(parents=True, exist_ok=True)
    summary = {}
    for cid, ids in new:
        for prof in splits:
            x = res[(prof, cid)]
            fn = d / f"{prof}__{cid.replace('/', '__')}.npz"
            np.savez(fn, frac=x["frac"].astype(np.float64), n_train=x["n_train"], source=x["source"])
            summary[f"{prof}/{cid}"] = {"n_train": x["n_train"], "source": x["source"],
                                        "n_responsive": int((x["frac"] > 0).sum())}
    _write_json(d / "index.json", {"contexts": summary, "core_responsiveness_sha256": core_pins,
                                   "labels_yaml_sha256": labels_sha, "policy_sha256": pol.sha256()})
    _receipt({"n": len(summary), "pooled": sum(1 for x in summary.values() if x["source"] != "same_context_train")})


def _resp(r: Path, v: str, profiles, cid: str) -> dict[str, dict[str, Any]]:
    import numpy as np

    rd = _labels_dir(r, v) / "responsiveness"
    out = {}
    for prof in profiles:
        z = np.load(rd / f"{prof}__{cid}.npz", allow_pickle=False)
        out[prof] = {"frac": z["frac"], "n_train": int(z["n_train"]), "source": str(z["source"])}
    return out


@gx_app.command("labels")
def gx_labels(only: Optional[list[str]] = typer.Option(None, "--only"),
              file: Optional[list[str]] = typer.Option(None, "--file"),
              draws: int = typer.Option(2000, "--draws"), nt_pseudo: int = typer.Option(200, "--nt-pseudo"),
              root: Optional[str] = typer.Option(None, "--root")) -> None:
    """P03/P04 labels (core ``build_context_labels``) for every parent of the selected extended stores (D08/D09; D11
    P03/P04 are outside GX-b, DR-031 §6)."""
    import pandas as pd

    from .data.build import store_path
    from .data.csr_store import CSRStore
    from .data.labels import build_context_labels
    from .data.outcomes import Outcomes, context_tag

    only = list(only or ["D08", "D09"])
    if "D11" in only:
        raise SystemExit("D11 P03/P04 labels are outside GX-b (DR-031 §6)")
    r = resolve_root(root)
    pol, _, _ = _frozen_policy(draws)
    v, splits = _gx_splits(r)
    hgnc, kn = _knowledge(r)
    out = {}
    for sid, fname, stem, fmt, ctx, npz in _gx_label_contexts(r, only, file):
        cid = f"{sid}__{stem}__{context_tag(ctx)}"
        resp = _resp(r, v, splits, cid)
        tabs = r / "canonical" / sid / "_tables"
        cons = pd.read_parquet(tabs / f"{stem}.constructs.parquet")
        feats = pd.read_parquet(tabs / f"{stem}.features.parquet")
        dest = _labels_dir(r, v) / sid / f"{npz.stem}.parquet"
        panels = _panels_dir(r, v) / sid / f"{npz.stem}.parquet"
        rep = build_context_labels(sid, stem, ctx, CSRStore(store_path(r, sid, fname)), cons, feats, fmt,
                                   Outcomes(npz), splits, resp, kn, hgnc.symbol, pol, v, dest, nt_pseudo=nt_pseudo,
                                   panels_path=panels, approved=hgnc.approved)
        out[dest.name] = {k: rep[k] for k in ("n_rows", "n_parents", "labels_sha256")} | {
            "nt_null": rep["nt_null"].get("frac_panels_with_directional_call")}
    _receipt(out)


@gx_app.command("interactions")
def gx_interactions(draws: int = typer.Option(2000, "--draws"), root: Optional[str] = typer.Option(None, "--root")) -> None:
    """P07/P08 for D08 exp6 (core ``build_interaction_labels`` on the P03 panels of G06 held-out doubles)."""
    import pandas as pd

    from .data.build import store_path
    from .data.combination import build_interaction_labels
    from .data.csr_store import CSRStore

    r = resolve_root(root)
    pol, _, _ = _frozen_policy(draws)
    v, splits = _gx_splits(r)
    files = _gx_cfg()["families"]["P08_D08"]["files"]
    out = {}
    for sid, fname, stem, fmt, ctx, npz in _gx_label_contexts(r, ["D08"], files):
        tabs = r / "canonical" / sid / "_tables"
        pan = pd.read_parquet(_panels_dir(r, v) / sid / f"{npz.stem}.parquet")
        rep = build_interaction_labels(sid, stem, ctx, CSRStore(store_path(r, sid, fname)),
                                       pd.read_parquet(tabs / f"{stem}.constructs.parquet"),
                                       pd.read_parquet(tabs / f"{stem}.features.parquet"), fmt, pan, splits, pol,
                                       _labels_dir(r, v) / "P08" / f"{sid}.{npz.stem}.parquet",
                                       _panels_dir(r, v) / "P07P08" / f"{sid}.{npz.stem}.parquet")
        out[f"{sid}/{npz.stem}"] = {k: rep[k] for k in ("stats", "labels_sha256", "class_distribution_i010")}
    _receipt(out)


@gx_app.command("doses")
def gx_doses(file: Optional[list[str]] = typer.Option(None, "--file"), draws: int = typer.Option(2000, "--draws"),
             only: Optional[list[str]] = typer.Option(None, "--only", help="accepted for job arrays; D11 only"),
             root: Optional[str] = typer.Option(None, "--root")) -> None:
    """P09 for D11 (core ``build_dose_labels`` with the Tahoe dose order 50/500/5000 nM; plate-confounded)."""
    import pandas as pd

    from .data.build import store_path
    from .data.csr_store import CSRStore
    from .data.dose import build_dose_labels
    from .data.outcomes import Outcomes, context_tag

    if only and set(only) != {"D11"}:
        raise SystemExit("gx doses builds D11 P09 only")
    r = resolve_root(root)
    pol, _, _ = _frozen_policy(draws)
    v, splits = _gx_splits(r)
    fam = _gx_cfg()["families"]["P09_D11"]
    out = {}
    for sid, fname, stem, fmt, ctx, npz in _gx_label_contexts(r, ["D11"], file):
        cid = f"{sid}__{stem}__{context_tag(ctx)}"
        resp = _resp(r, v, [p for p in fam["profiles"] if p in splits], cid)
        tabs = r / "canonical" / sid / "_tables"
        rep = build_dose_labels(sid, stem, ctx, CSRStore(store_path(r, sid, fname)),
                                pd.read_parquet(tabs / f"{stem}.constructs.parquet"),
                                pd.read_parquet(tabs / f"{stem}.features.parquet"), fmt, Outcomes(npz), splits, resp,
                                pol, v, _labels_dir(r, v) / "P09" / f"{npz.stem}.parquet",
                                _panels_dir(r, v) / "P09" / f"{npz.stem}.parquet", profiles=tuple(fam["profiles"]),
                                dose_order=tuple(float(x) for x in fam["dose_order_nM"]), row_extra=fam["row_extra"])
        out[npz.stem] = {k: rep[k] for k in ("stats", "shape_distribution")}
    _receipt(out)


@gx_app.command("titration")
def gx_titration(draws: int = typer.Option(2000, "--draws"), root: Optional[str] = typer.Option(None, "--root")) -> None:
    """P09t for D09: per-level labels and shapes over KD-1 level order (G08ti / G08te)."""
    import pandas as pd

    from .data.build import store_path
    from .data.csr_store import CSRStore
    from .data.outcomes import Outcomes, context_tag
    from .data.titration import build_titration_labels

    r = resolve_root(root)
    pol, _, _ = _frozen_policy(draws)
    v, splits = _gx_splits(r)
    hgnc, _ = _knowledge(r)
    strength = pd.read_parquet(gx_dir(r) / "D09_strength.parquet")
    out = {}
    for sid, fname, stem, fmt, ctx, npz in _gx_label_contexts(r, ["D09"]):
        cid = f"{sid}__{stem}__{context_tag(ctx)}"
        profs = [p for p in ("G08ti", "G08te") if p in splits]
        tabs = r / "canonical" / sid / "_tables"
        rep = build_titration_labels(sid, stem, ctx, CSRStore(store_path(r, sid, fname)),
                                     pd.read_parquet(tabs / f"{stem}.constructs.parquet"),
                                     pd.read_parquet(tabs / f"{stem}.features.parquet"), fmt, Outcomes(npz),
                                     strength[strength.context_key == ctx], splits, _resp(r, v, profs, cid), pol, v,
                                     _labels_dir(r, v) / "P09t" / f"{npz.stem}.parquet",
                                     _panels_dir(r, v) / "P09t" / f"{npz.stem}.parquet", hgnc, profiles=tuple(profs))
        out[npz.stem] = {k: rep[k] for k in ("stats", "shape_distribution")}
    _receipt(out)


def _p06_pairs(r: Path) -> list[dict[str, Any]]:
    """D11 contrast pairs from the frozen gx.yaml rule (anchor vs every other D11 file), in field-map order."""
    from .data.build import context_of, file_specs

    fam = _gx_cfg()["families"]["P06_D11"]
    specs = [(fname, meta, fmt) for sid, fname, meta, fmt in file_specs(["D11"], _ext())]
    ctx = {meta["cellosaurus"]: context_of(meta, fmt, {})[0] for _, meta, fmt in specs}
    a = ctx[fam["anchor"]]
    return [{"id": f"tahoe_{fam['anchor']}_vs_{c}", "role": fam["role"], "match": fam["match"],
             "shift": "cell line (same study, plate-matched DMSO_TF in each line; dose confounded with plate)",
             "a": {"source": "D11", "context_key": a}, "b": {"source": "D11", "context_key": k}}
            for c, k in ctx.items() if c != fam["anchor"]]


@gx_app.command("contrasts")
def gx_contrasts(pair: Optional[list[str]] = typer.Option(None, "--pair"),
                 index: Optional[int] = typer.Option(None, "--index", help="0-based pair index (job arrays)"),
                 draws: int = typer.Option(2000, "--draws"), root: Optional[str] = typer.Option(None, "--root")) -> None:
    """P06 for D11 (core ``build_pair_labels``; match compound_dose; margins as core)."""
    import pandas as pd

    from .data.build import store_path
    from .data.contrast import ContextSide, build_pair_labels
    from .data.csr_store import CSRStore
    from .data.labels import eligible_mask, parents_of
    from .data.outcomes import ContextControls, Outcomes, context_inputs, context_tag

    r = resolve_root(root)
    pol, _, _ = _frozen_policy(draws)
    v, splits = _gx_splits(r)
    hgnc, kn = _knowledge(r)
    pairs = _p06_pairs(r)
    if index in (None, 0):  # one writer per job array (identical content; avoids a shared .tmp race)
        _write_json(gx_dir(r) / "P06_pairs.json", pairs)
    if index is not None:
        pairs = [pairs[index]]
    where = {(sid, ctx): (fname, stem, fmt, npz) for sid, fname, stem, fmt, ctx, npz in _gx_label_contexts(r, ["D11"])}

    def side(sel: dict) -> ContextSide:
        fname, stem, fmt, npz = where[(sel["source"], sel["context_key"])]
        tabs = r / "canonical" / sel["source"] / "_tables"
        cons = pd.read_parquet(tabs / f"{stem}.constructs.parquet")
        cons = cons[cons.context_key == sel["context_key"]].reset_index(drop=True)
        feats = pd.read_parquet(tabs / f"{stem}.features.parquet")
        st = CSRStore(store_path(r, sel["source"], fname))
        ids, proj, lib = context_inputs(st, feats, fmt)
        o = Outcomes(npz)
        if ids != o.hgnc_ids:
            raise SystemExit(3)
        return ContextSide(sel["source"], stem, sel["context_key"], st, parents_of(cons, sel["source"], stem), ids,
                           proj, lib, ContextControls(st, cons, fmt, proj, lib), eligible_mask(o, pol), o.m0)

    out = {}
    a_side = None
    for p in pairs:
        if pair and p["id"] not in pair:
            continue
        if (p["a"]["source"], p["a"]["context_key"]) not in where or (p["b"]["source"], p["b"]["context_key"]) not in where:
            out[p["id"]] = {"status": "blocked_missing_outcomes"}
            continue
        a_side = a_side or side(p["a"])
        b = side(p["b"])
        resp = {}
        for tag, sd in (("a", a_side), ("b", b)):
            rr = _resp(r, v, splits, f"{sd.sid}__{sd.stem}__{context_tag(sd.context_key)}")
            for prof in splits:
                resp[(prof, tag)] = rr[prof]
        rep = build_pair_labels(p, a_side, b, splits, resp, kn, pol, v, _labels_dir(r, v) / "P06" / f"{p['id']}.parquet",
                                _panels_dir(r, v) / "P06" / f"{p['id']}.parquet", approved=hgnc.approved)
        out[p["id"]] = {k: rep[k] for k in ("n_matched_pairs", "stats", "labels_sha256")}
        del b
    _receipt(out)


# ---------------------------------------------------------------------------------------------------- reports

def _shares(labels) -> dict[str, Any]:
    from collections import Counter

    cnt = Counter(labels)
    det = {k: int(cnt.get(k, 0)) for k in ("up", "down", "equivalent_mean")}
    nd = sum(det.values())
    n = sum(cnt.values())
    shares = {k: (det[k] / nd if nd else 0.0) for k in det}
    return {"n_rows": n, "n_determinate": nd, "determinate_frac": nd / n if n else 0.0, "counts": det,
            "class_shares": shares, "unresolved": int(cnt.get("unresolved", 0)),
            "ineligible": int(cnt.get("ineligible", 0))}


def contrast_primary_column() -> str:
    """Label column of the frozen primary contrast margin (configs/contrasts.yaml), e.g. 0.15 -> label_c015."""
    import yaml

    m = float(yaml.safe_load((PKG_ROOT / "configs" / "contrasts.yaml").read_text())["primary_contrast_margin"])
    return f"label_c{round(m * 100):03d}"


def read_label_partitions(paths, cols: list[str], parts: list[str], filt=None):
    """Rows of the given partitions from label parquets. A context that yields no series writes a zero-row file with
    no columns (e.g. a D11 cell line without one complete QC-passing dose series): it holds no labels, so it is
    skipped and its file name returned, never read as a schema error and never silently counted."""
    import pandas as pd
    import pyarrow.parquet as pq

    frames, empty = [], []
    for p in paths:
        if pq.read_metadata(p).num_rows == 0:
            empty.append(Path(p).name)
            continue
        df = pd.read_parquet(p, columns=cols, filters=[("partition", "in", parts)])
        frames.append(df if filt is None else filt(df))
    return (pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=cols)), empty


@gx_app.command("sufficiency")
def gx_sufficiency(root: Optional[str] = typer.Option(None, "--root")) -> None:
    """Class sufficiency per family x source at epsilon 0.10 from TRAIN/DEV rows only (test is never read), the
    labels-summarize rule: each of up/down/equivalent_mean >= 10% of determinate labels."""
    import pandas as pd

    r = resolve_root(root)
    cfg = _gx_cfg()["class_sufficiency"]
    v, _ = _gx_splits(r)
    L = _labels_dir(r, v)
    parts = list(cfg["partitions"])
    thr = float(cfg["min_class_share"])
    out: dict[str, Any] = {"rule": "each of up/down/equivalent_mean >= 10% of determinate labels (train/dev rows)",
                           "partitions_read": parts, "families": {}}

    def put(fam: str, sid: str, rec: dict[str, Any]) -> None:
        rec["class_sufficient"] = bool(rec["n_determinate"]) and min(rec["class_shares"].values()) >= thr
        out["families"].setdefault(fam, {})[sid] = rec

    def read(paths, cols, filt=None):
        df, empty = read_label_partitions(paths, cols, parts, filt)
        out.setdefault("empty_label_files", []).extend(empty)
        return df

    for sid in ("D08", "D09", "D11"):
        ps = sorted(p for p in (L / sid).glob("*.parquet")) if (L / sid).exists() else []
        if not ps:
            continue
        df = read(ps, ["profile", "partition", "eligible", "label_e010", "condition_id"])
        p03 = df[df.eligible & (df.profile == cfg["profile_for_p03"])]
        put("P03", sid, _shares(p03.label_e010) | {"n_files": len(ps), "profile": cfg["profile_for_p03"]})
        if sid == "D08":  # P07: the P03 labels of combination arms (order 2) in the combination profile
            cons = pd.read_parquet(r / "canonical" / "D08" / "_tables" / "GSM4367984_exp6.constructs.parquet")
            combos = set(cons.loc[cons.order == 2, "condition_id"])
            d7 = df[df.eligible & (df.profile == "G06") & df.condition_id.isin(combos)]
            put("P07", sid, _shares(d7.label_e010) | {"profile": "G06"})
    p8 = sorted((L / "P08").glob("D08.*.parquet")) if (L / "P08").exists() else []
    if p8:
        df = read(p8, ["profile", "partition", "eligible", "label_i010"])
        put("P08", "D08", _shares(df[df.eligible].label_i010) | {"label": "label_i010 (interaction)"})
    p9 = sorted((L / "P09").glob("*.parquet")) if (L / "P09").exists() else []
    p9 = [p for p in p9 if not p.name.endswith(".shapes.parquet")]
    if p9:
        df = read(p9, ["profile", "partition", "eligible", "label_e010"])
        put("P09", "D11", _shares(df[df.eligible].label_e010) | {
            "note": "G08 folds have no dev: train-partition dose rows of held-out series", "dose_plate_confounded": True})
        sh = pd.concat([pd.read_parquet(p.with_name(p.stem + ".shapes.parquet")) for p in p9], ignore_index=True)
        out["families"]["P09"]["D11"]["shape_distribution_all_partitions_counts_only"] = {
            k: int(x) for k, x in sh["shape"].value_counts().items()}
    p9t = sorted((L / "P09t").glob("*.parquet")) if (L / "P09t").exists() else []
    p9t = [p for p in p9t if not p.name.endswith(".shapes.parquet")]
    if p9t:
        df = read(p9t, ["profile", "partition", "eligible", "label_e010"])
        put("P09t", "D09", _shares(df[df.eligible].label_e010) | {"note": "train-partition level rows (no dev)"})
    p6 = sorted((L / "P06").glob("*.parquet")) if (L / "P06").exists() else []
    if p6:
        prim = contrast_primary_column()  # the verdict is at the primary margin (DR-037 rule, DR-031 §6)
        sens = [c for c in ("label_c010", "label_c015", "label_c020") if c != prim]
        df = read(p6, ["profile", "partition", "eligible_c", prim, *sens])
        d6 = df[df.eligible_c & (df.profile == cfg["profile_for_p03"])]
        put("P06", "D11", _shares(d6[prim]) | {"label": f"{prim} (contrast, primary margin)", "n_pairs": len(p6),
                                               "sensitivity": {c: _shares(d6[c]) for c in sens}})
    sha = _write_json(gx_dir(r) / "class_sufficiency.json", out)
    _receipt({f"{f}/{s}": {"sufficient": x["class_sufficient"], "n_det": x["n_determinate"],
                           "shares": {k: round(y, 3) for k, y in x["class_shares"].items()}}
              for f, per in out["families"].items() for s, x in per.items()} | {"sha256": sha})


@gx_app.command("receipt")
def gx_receipt(root: Optional[str] = typer.Option(None, "--root")) -> None:
    """GX-b gate receipt: per-source store/table/outcome pins and counts, lineage/splits/labels/sufficiency pins."""
    import pandas as pd

    from .data.build import file_specs, store_path

    r = resolve_root(root)
    rec: dict[str, Any] = {"gate": "GX-b", "decision": "DR-031", "sources": {}}
    for sid, fname, meta, fmt in file_specs(None, _ext()):
        sp = store_path(r, sid, fname)
        e: dict[str, Any] = {"store": "missing"}
        if (sp / "manifest.json").exists():
            man = json.loads((sp / "manifest.json").read_text())
            imp = (r / "canonical" / sid / "_import" / fname).with_suffix(".import.json")
            e = {"n_cells": man["n_cells"], "n_cells_source": man["n_cells_source"], "nnz": man["nnz"],
                 "max_count": man["max_count"], "integral_nonnegative_proven": man["integral_nonnegative_proven"],
                 "manifest_sha256": _sha_file(sp / "manifest.json"),
                 "import_sha256": json.loads(imp.read_text()).get("sha256") if imp.exists() else None}
            tabs = r / "canonical" / sid / "_tables"
            cp = tabs / f"{sp.name}.constructs.parquet"
            if cp.exists():
                c = pd.read_parquet(cp)
                tr = c[~c.is_control]
                e["constructs_sha256"] = _sha_file(cp)
                e["n_contexts"] = int(c.context_key.nunique())
                e["control_cells"] = int(c.loc[c.is_control, "n_cells"].sum())
                e["treated_constructs"] = int(len(tr))
                e["qc_pass_constructs"] = int(tr.qc_pass.sum())
                e["qc_pass_primary"] = int((tr.qc_pass & tr.primary_construct).sum())
                e["treated_cells_qc_pass"] = int(tr.loc[tr.qc_pass, "n_cells"].sum())
                tj = tabs / f"{sp.name}.qc.json"
                if tj.exists():
                    q = json.loads(tj.read_text())
                    e["library_crosscheck_passes"] = q.get("library", {}).get("passes")
                    e["library_frac_equal"] = q.get("library", {}).get("frac_equal")
                    e["n_features_mapped"] = q.get("features", {}).get("n_mapped")
            outs = sorted((r / "derived" / "outcomes" / sid).glob(f"{sp.name}*.json"))
            e["outcomes"] = {p.stem: {k: json.loads(p.read_text()).get(k) for k in
                                      ("outcomes_sha256", "n_conditions", "n_control_cells", "policy_sha256")}
                             for p in outs if p.stem == sp.name or p.stem.startswith(sp.name + ".")}
        rec["sources"][f"{sid}/{fname}"] = e
    g = gx_dir(r)
    for name in ("sources_check.json", "D09_strength.parquet", "class_sufficiency.json", "lineage/lineage_report.json",
                 "lineage/material.json", "lineage/targets.json", "P06_pairs.json"):
        p = g / name
        rec.setdefault("artifacts", {})[name] = _sha_file(p) if p.exists() else None
    for p in sorted(g.glob("splits/*/index.json")):
        rec.setdefault("artifacts", {})[str(p.relative_to(g))] = _sha_file(p)
    lab = sorted(g.glob("labels/*/**/*.parquet"))
    rec["n_label_files"] = len(lab)
    rec["labels_digest"] = hashlib.sha256("".join(f"{p.relative_to(g)}:{_sha_file(p)}\n" for p in lab).encode()).hexdigest()
    lp = PKG_ROOT / "configs" / "labels.yaml"
    rec["labels_yaml_sha256"] = _sha_file(lp) if lp.exists() else None
    sha = _write_json(g / "gxb_receipt.json", rec)
    _receipt({"receipt": str(g / "gxb_receipt.json"), "sha256": sha, "n_sources": len(rec["sources"]),
              "n_label_files": rec["n_label_files"]})
