"""`perturb-eval` command line (spec §20). Commands are registered as their work package lands.

Every mutating command supports --dry-run, refuses to overwrite a different immutable artifact, and
prints a machine-readable receipt.
"""

from __future__ import annotations

import hashlib
import importlib
import json
import platform
import shutil
from collections import Counter
import sys
from pathlib import Path
from typing import Any, Optional

import typer

from . import __version__
from .paths import PKG_ROOT, RootNotConfigured, resolve_root

app = typer.Typer(no_args_is_help=True, add_completion=False, help="Perturb-Eval benchmark CLI")
schemas_app = typer.Typer(no_args_is_help=True, help="Typed schema export")
app.add_typer(schemas_app, name="schemas")
models_app = typer.Typer(no_args_is_help=True, help="Checkpoint fetch and per-file locks")
app.add_typer(models_app, name="models")
sources_app = typer.Typer(no_args_is_help=True, help="Source acquisition, verification, locking, inspection")
app.add_typer(sources_app, name="sources")
data_app = typer.Typer(no_args_is_help=True, help="Canonical stores, identifier mapping, constructs and QC (G2)")
app.add_typer(data_app, name="data")
splits_app = typer.Typer(no_args_is_help=True, help="Split profiles G01-G10 on measured conditions (G3)")
app.add_typer(splits_app, name="splits")
labels_app = typer.Typer(no_args_is_help=True, help="Private P03 gold: panels, simultaneous intervals, labels (G3)")
app.add_typer(labels_app, name="labels")
tasks_app = typer.Typer(no_args_is_help=True, help="Task generation: public assets, episodes, private gold (G4)")
app.add_typer(tasks_app, name="tasks")
baselines_app = typer.Typer(no_args_is_help=True, help="Outcome-trained non-LLM baselines, train-only fits (G3)")
app.add_typer(baselines_app, name="baselines")
run_app = typer.Typer(no_args_is_help=True, help="Model runs: predict phase (GPU) of predict-then-package (G5/G6)")
app.add_typer(run_app, name="run")


def _deterministic_numerics(ctx: typer.Context) -> None:
    """Data-construction commands refuse to run without the pinned BLAS kernel and one thread (DR-017)."""
    if ctx.resilient_parsing or "--help" in sys.argv:
        return
    from .determinism import NondeterministicNumerics, require

    try:
        require()
    except NondeterministicNumerics as e:
        print(f"[determinism] refused: {e}", file=sys.stderr)
        raise SystemExit(2)


from .gx_cli import gx_app  # noqa: E402  (GX-b extended sources; DR-031)

app.add_typer(gx_app, name="gx")
report_app = typer.Typer(no_args_is_help=True, help="Results-package tables (spec §23)")
app.add_typer(report_app, name="report")


@report_app.command("exposure-matrix")
def report_exposure_matrix(out: str = typer.Option(..., "--out", help="path of exposure_matrix.csv")) -> None:
    """System component x source exposure, status, evidence and unresolved questions (configs/exposure; T-L09)."""
    from .analysis.exposure import Exposure

    ex = Exposure()
    p = Path(out)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(ex.matrix_csv())
    _receipt({"exposure_matrix": str(p), "rows": len(ex.matrix_rows()), "config_sha256": ex.sha256})

@report_app.command("headline-eligibility")
def report_headline_eligibility(root: Optional[str] = typer.Option(None, "--root"),
                                out: Optional[str] = typer.Option(None, "--out", help="default: the rules' artifact")
                                ) -> None:
    """Headline eligibility per family x source (DR-053 option A): Kish effective clusters per class from TRAIN/DEV
    label rows (test is never read); count_sufficient iff every class has >= 30; DR-037 shares as class_balance."""
    from .analysis import headline as H

    r = resolve_root(root)
    rules = H.load_rules()
    p = Path(out) if out else r / rules["artifact"]
    res = H.build(r, rules)
    sha = H.write(res, p)
    _receipt({"artifact": str(p), "sha256": sha, "rules_sha256": res["rules_sha256"], **res["summary"],
              "cells": {k: {"status": c.get("status"), "headline": c.get("headline_eligible"),
                            "keff_min": round(c["count"]["min_kish_eff_clusters"], 1) if "count" in c else None,
                            "binding": (c.get("count") or {}).get("binding_class")}
                        for k, c in res["cells"].items()}})


for _grp in (data_app, splits_app, labels_app, tasks_app, baselines_app, gx_app):
    _grp.callback()(_deterministic_numerics)


def _receipt(obj: dict) -> None:
    typer.echo(json.dumps(obj, indent=2, sort_keys=True, default=str))


@app.command()
def doctor(root: Optional[str] = typer.Option(None, "--root"), backend: str = typer.Option("singularity")) -> None:
    """Report interpreter, package/Harbor versions, backend executables and optional gaps."""
    rep: dict = {"perturb_eval": __version__, "python": sys.version.split()[0], "platform": platform.platform()}
    try:
        rep["root"] = str(resolve_root(root))
    except RootNotConfigured as e:
        rep["root"] = f"UNRESOLVED: {e}"
    for mod in ("harbor", "pydantic", "numpy", "scipy", "pandas", "pyarrow", "h5py", "anndata", "fastapi",
                "uvicorn", "anthropic", "httpx"):
        try:
            m = importlib.import_module(mod)
            rep[mod] = getattr(m, "__version__", "present")
        except Exception:
            rep[mod] = "MISSING"
    rep["torch_loaded_by_core"] = "torch" in sys.modules or "transformers" in sys.modules
    rep["backend"] = backend
    rep["executables"] = {x: shutil.which(x) for x in ("apptainer", "singularity", "docker", "podman", "sbatch")}
    if sys.version_info < (3, 12):
        rep["warning"] = "orchestration requires Python 3.12 (Harbor 0.27)"
    if rep.get("harbor") not in ("0.27.0",):
        rep["harbor_pin_ok"] = False
    _receipt(rep)


@schemas_app.command("export")
def schemas_export(output: Path = typer.Option(PKG_ROOT / "schemas", "--output"),
                   allow_breaking: bool = typer.Option(False, help="Only with a decision record"),
                   dry_run: bool = typer.Option(False, "--dry-run")) -> None:
    from .schemas.export import build_all, export

    if dry_run:
        _receipt({"would_write": [str(output / f"{k}.schema.json") for k in build_all()]})
        return
    _receipt({"written": export(output, allow_breaking=allow_breaking)})


@sources_app.command("acquire")
def sources_acquire(root: Optional[str] = typer.Option(None, "--root"),
                    only: Optional[list[str]] = typer.Option(None, "--only", help="source ids"),
                    role: Optional[list[str]] = typer.Option(None, "--role", help="primary | lineage_copy"),
                    dry_run: bool = typer.Option(False, "--dry-run")) -> None:
    """Copy/download, verify publisher + prior checksums (mismatch = hard stop), lock read-only."""
    from .data.sources import acquire, load_plan

    r = resolve_root(root)
    if dry_run:
        _receipt({k: [e["name"] for e in v] for k, v in load_plan().items() if not only or k in only})
        return
    res = acquire(r, only=only, roles=role)
    _receipt({k: {"sha256": v.get("sha256"), "checks": v.get("checks")} for k, v in res.items()})


@sources_app.command("lock")
def sources_lock(root: Optional[str] = typer.Option(None, "--root")) -> None:
    """Merge acquisition receipts into locks/sources.lock.json."""
    from .data.sources import write_lock

    lock = write_lock(resolve_root(root), PKG_ROOT / "locks" / "sources.lock.json")
    _receipt({"entries": len(lock["entries"])})


@sources_app.command("inspect")
def sources_inspect(root: Optional[str] = typer.Option(None, "--root")) -> None:
    """h5py schema inspection of every acquired h5ad (X/raw/layers/obs/var, sampled integrality)."""
    from .data.inspect import inspect_all

    r = resolve_root(root)
    _receipt(inspect_all(r, r / "raw" / "_inspect"))


def _hub_roots() -> list[Path]:
    import yaml

    reg = yaml.safe_load((PKG_ROOT / "configs" / "models" / "systems.yaml").read_text())
    return [Path(p) for p in reg.get("hf_hub_roots", [reg["hf_hub_root"]])]


@models_app.command("resolve")
def models_resolve(only: Optional[list[str]] = typer.Option(None, "--only")) -> None:
    """Hash every file of each pinned snapshot into locks/models/<system>.json (changed bytes = hard stop)."""
    from .models.resolve import resolve_all

    _receipt(resolve_all(_hub_roots(), only=only))


@models_app.command("fetch")
def models_fetch(system: list[str] = typer.Option(..., "--system"),
                 root: Optional[str] = typer.Option(None, "--root")) -> None:
    """Download pinned revisions of registered (non-gated) systems into $PE/models/hf_hub (weights as safetensors)."""
    import yaml
    from huggingface_hub import snapshot_download

    reg = yaml.safe_load((PKG_ROOT / "configs" / "models" / "systems.yaml").read_text())["systems"]
    cache = resolve_root(root) / "models" / "hf_hub"
    out = {}
    for sid in system:
        s = reg[sid]
        if s.get("blocked"):
            out[sid] = s["blocked"]
            continue
        p = snapshot_download(s["repo"], revision=s["revision"], cache_dir=str(cache),
                              allow_patterns=["*.json", "*.safetensors", "*.model", "*.txt", "*.md", "*.jinja",
                                              "tokenizer*", "*.py"])
        out[sid] = p
    _receipt(out)


@data_app.command("build-stores")
def data_build_stores(only: Optional[list[str]] = typer.Option(None, "--only"),
                      file: Optional[list[str]] = typer.Option(None, "--file"),
                      scratch: Optional[str] = typer.Option(None, "--scratch"),
                      root: Optional[str] = typer.Option(None, "--root")) -> None:
    """Construct-sorted uint16 CSR stores for every field-mapped file (receipt checks must all pass)."""
    from .data.build import build_stores

    _receipt(build_stores(resolve_root(root), only=only, files=file, scratch_root=Path(scratch) if scratch else None))


@data_app.command("tables")
def data_tables(only: Optional[list[str]] = typer.Option(None, "--only"),
                hgnc: Optional[str] = typer.Option(None, "--hgnc"),
                root: Optional[str] = typer.Option(None, "--root")) -> None:
    """Feature (HGNC) and construct tables with QC per store; writes $PE/canonical/<sid>/_tables/."""
    from .data.build import file_specs, process_file, store_path
    from .data.hgnc import HGNC

    r = resolve_root(root)
    h = HGNC(Path(hgnc) if hgnc else r / "raw" / "REF_HGNC" / "hgnc_complete_set.txt")
    out = {}
    for sid, fname, meta, fmt in file_specs(only):
        if not (store_path(r, sid, fname) / "manifest.json").exists():
            out[f"{sid}/{fname}"] = "store not built"
            continue
        rep = process_file(r, sid, fname, meta, fmt, h)
        out[f"{sid}/{fname}"] = {"features": {k: rep["features"][k] for k in ("n_features", "n_mapped")},
                                 "constructs": {k: rep["constructs"][k] for k in
                                                ("n_targets", "n_targets_primary_qc_pass", "n_control_cells")},
                                 "library_passes": rep["library"]["passes"]}
    _receipt(out)


@data_app.command("outcomes")
def data_outcomes(only: Optional[list[str]] = typer.Option(None, "--only"),
                  file: Optional[list[str]] = typer.Option(None, "--file"),
                  draws: int = typer.Option(2000, "--draws"),
                  out_root: Optional[str] = typer.Option(None, "--out-root",
                                                         help="write under <out-root>/derived/outcomes (G3 rerun check)"),
                  root: Optional[str] = typer.Option(None, "--root")) -> None:
    """Private per-context outcomes (Δ̂, s.e., detection, self-target) on the mapped universe (G3)."""
    import pandas as pd

    from .data.build import file_specs, store_path
    from .data.csr_store import CSRStore
    from .data.effects import LabelPolicy
    from .data.outcomes import compute_context, outcome_path

    r = resolve_root(root)
    pol = LabelPolicy(bootstrap_draws=draws)
    out = {}
    for sid, fname, meta, fmt in file_specs(only):
        if file and fname not in file:
            continue
        sp = store_path(r, sid, fname)
        tables = r / "canonical" / sid / "_tables"
        c = pd.read_parquet(tables / f"{sp.name}.constructs.parquet")
        f = pd.read_parquet(tables / f"{sp.name}.features.parquet")
        ctxs = sorted(c.context_key.unique())
        store = CSRStore(sp)
        for ctx in ctxs:
            dest = outcome_path(Path(out_root) if out_root else r, sid, sp.name, ctx, len(ctxs))
            rep = compute_context(store, c[c.context_key == ctx].reset_index(drop=True), f, fmt, pol, dest,
                                  source_id=sid, context_key=ctx)
            out[f"{sid}/{fname}/{dest.name}"] = {k: rep[k] for k in ("context_key", "n_conditions", "n_universe",
                                                                    "n_control_cells", "outcomes_sha256", "timing_s")}
    _receipt(out)


@data_app.command("cards")
def data_cards(only: Optional[list[str]] = typer.Option(None, "--only"),
               root: Optional[str] = typer.Option(None, "--root")) -> None:
    """Render docs/dataset_cards/<SID>.md from configs/datasets.yaml and locked $PE artifacts (deterministic)."""
    from .data.cards import write_cards

    _receipt(write_cards(resolve_root(root), PKG_ROOT / "docs" / "dataset_cards", only))


@data_app.command("exposure")
def data_exposure(root: Optional[str] = typer.Option(None, "--root")) -> None:
    """T-L10: development-exposure status/level for every QC-passing condition from the locked inventory."""
    import pandas as pd

    from .data.build import file_specs, store_path
    from .data.exposure import condition_table, load_index
    from .data.hgnc import HGNC

    r = resolve_root(root)
    hgnc = HGNC(r / "raw" / "REF_HGNC" / "hgnc_complete_set.txt")
    idx = load_index(PKG_ROOT / "locks" / "exposure" / "inventory.v1.json", lambda s: hgnc.resolve(s).hgnc_id)
    tables = {}
    for sid, fname, meta, fmt in file_specs(None):
        stem = store_path(r, sid, fname).name
        cp = r / "canonical" / sid / "_tables" / f"{stem}.constructs.parquet"
        if cp.exists():
            tables[(sid, stem)] = pd.read_parquet(cp)
    df = condition_table(idx, tables)
    d = r / "derived" / "exposure"
    d.mkdir(parents=True, exist_ok=True)
    df.to_parquet(d / "conditions.parquet", index=False)
    summ = {f"{sid}/{st}/{ctx}": {k: int(v) for k, v in g.level.fillna("none").value_counts().sort_index().items()}
            for (sid, st, ctx), g in df.groupby(["source_id", "store", "context_key"])}
    rep = {"inventory_full_sha256": idx.version_sha, "n_conditions": len(df),
           "by_status": dict(df.status.value_counts()), "by_source_context_level": summ,
           "unresolved_inventory_symbols": dict(idx.unresolved_symbols)}
    (d / "summary.json").write_text(json.dumps(rep, indent=1, sort_keys=True, default=int))
    _receipt(rep)


LEGACY_JOINS = {  # PerturbQA subset -> candidate source screens (K562 provenance uncertain: checked against both)
    "k562": [("D02", "K562_essential_raw_singlecell_01"), ("D02", "K562_gwps_raw_singlecell_01")],
    "k562_set": [("D02", "K562_essential_raw_singlecell_01"), ("D02", "K562_gwps_raw_singlecell_01")],
    "rpe1": [("D02", "rpe1_raw_singlecell_01")],
    "hepg2": [("D03", "GSE264667_hepg2_raw_singlecell_01")],
    "jurkat": [("D03", "GSE264667_jurkat_raw_singlecell_01")],
}


@data_app.command("legacy-checks")
def data_legacy_checks(subset: Optional[list[str]] = typer.Option(None, "--subset"),
                       root: Optional[str] = typer.Option(None, "--root")) -> None:
    """B7 (train direction-sign agreement > 90%, hard stop otherwise) and train DE separation (reported)."""
    import pandas as pd

    from .data.hgnc import HGNC
    from .data.legacy_checks import B7_THRESHOLD, b7_direction, b7_set_direction, de_separation
    from .data.outcomes import Outcomes

    r = resolve_root(root)
    hgnc = HGNC(r / "raw" / "REF_HGNC" / "hgnc_complete_set.txt")
    ds = r / "raw" / "D01" / "perturbqa_datasets"
    res: dict[str, Any] = {"threshold": B7_THRESHOLD, "subsets": {}}
    for sub, cands in LEGACY_JOINS.items():
        if subset and sub not in subset:
            continue
        for sid, stem in cands:
            npz = r / "derived" / "outcomes" / sid / f"{stem}.npz"
            if not npz.exists():
                res["subsets"].setdefault(sub, {})[stem] = {"status": "outcomes_missing"}
                continue
            o = Outcomes(npz)
            c = pd.read_parquet(r / "canonical" / sid / "_tables" / f"{stem}.constructs.parquet")
            if sub == "k562_set":  # cluster-level rows: set-level direction check (no gene-level DE rows)
                res["subsets"].setdefault(sub, {})[stem] = {
                    "outcomes_sha256": hashlib.sha256(npz.read_bytes()).hexdigest(),
                    "b7": b7_set_direction(ds, hgnc, o, c)}
                continue
            res["subsets"].setdefault(sub, {})[stem] = {
                "outcomes_sha256": hashlib.sha256(npz.read_bytes()).hexdigest(),
                "b7": b7_direction(ds, sub, hgnc, o, c), "de_separation": de_separation(ds, sub, hgnc, o, c)}
    # a subset passes B7 when its best-provenance candidate screen passes (provenance is reported, not assumed)
    for sub, per in res["subsets"].items():
        vals = [v["b7"]["sign_agreement"] for v in per.values() if "b7" in v]
        res["subsets"][sub]["_b7_best"] = max(vals) if vals else None
        res["subsets"][sub]["_b7_passes"] = bool(vals) and max(vals) > B7_THRESHOLD
    out = r / "derived" / "legacy" / "b7.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(res, indent=1, sort_keys=True, default=str)
    out.write_text(data)
    _receipt({"b7": str(out), "sha256": hashlib.sha256(data.encode()).hexdigest(),
              "summary": {k: {"best": v["_b7_best"], "passes": v["_b7_passes"]} for k, v in res["subsets"].items()}})


@splits_app.command("build")
def splits_build(root: Optional[str] = typer.Option(None, "--root")) -> None:
    """Assign every configured profile from G2 construct tables + lineage graphs (no outcome is read)."""
    import pandas as pd

    from .data.build import file_specs, store_path
    from .data.hgnc import HGNC
    from .data.lineage_build import load_graph
    from .evidence.knowledge import Knowledge
    from .splits.build import build_all, load_profiles, units_from_tables, write

    r = resolve_root(root)
    cfg = load_profiles()
    tables = {}
    for sid, fname, meta, fmt in file_specs():
        stem = store_path(r, sid, fname).name
        tp = r / "canonical" / sid / "_tables" / f"{stem}.constructs.parquet"
        if tp.exists():
            tables[(sid, stem)] = pd.read_parquet(tp)
    units = units_from_tables(tables, cfg["study_of"])
    ex_path = r / "derived" / "exposure" / "conditions.parquet"
    if not ex_path.exists():
        raise SystemExit("run `perturb-eval data exposure` first (T-L10 exposure must be attached to every unit)")
    ex = pd.read_parquet(ex_path)
    from .data.exposure import LEVEL_ORDER
    from .data.lineage_build import cond_node

    worst: dict[str, str] = {}
    for row in ex.itertuples(index=False):
        n = cond_node(row.source_id, row.store, row.intervention_key, row.context_key)
        lev = row.level if isinstance(row.level, str) else None
        cur = worst.get(n)
        if lev and (cur is None or cur == "none" or LEVEL_ORDER.index(lev) < LEVEL_ORDER.index(cur)):
            worst[n] = lev
        elif cur is None:
            worst[n] = "none"
    for u in units:
        lev = worst.get(u.node)
        if lev is None:
            raise SystemExit(f"unit {u.node} has no exposure row (stale exposure table?)")
        u.exposure = "audited_no_known_overlap" if lev == "none" else f"development_exposed:{lev}"
    mat = load_graph(r / "derived" / "lineage" / "material.json")
    tgt = load_graph(r / "derived" / "lineage" / "targets.json")
    missing = [u.node for u in units if u.node not in mat.nodes]
    if missing:
        raise SystemExit(f"{len(missing)} units absent from the G2 material lineage graph (stale G2?): {missing[:3]}")
    ref = r / "raw" / "REF_HGNC"
    hgnc = HGNC(ref / "hgnc_complete_set.txt")
    kn = Knowledge(r / "raw" / "REF_REACTOME" / "ReactomePathways.gmt.zip",
                   r / "raw" / "REF_REACTOME" / "ReactomePathwaysRelation.txt", hgnc,
                   hierarchy_csv=ref / "hgnc_hierarchy.csv", gene_has_family_csv=ref / "hgnc_gene_has_family.csv")
    fam_cfg = next((p["family"] for p in cfg["profiles"].values() if p.get("family")), {"max_group_size": 50})
    hids = {t for u in units for t in u.targets if t.startswith("HGNC:")}
    out = build_all(units, mat, tgt, kn.family_of(hids, max_group_size=fam_cfg["max_group_size"]), cfg)
    idx = write(out, r / "derived" / "splits", units, cfg["split_version"])
    _receipt({k: {"counts": v["counts"], "passes_audits": v["passes_audits"], "digest": (v["digest"] or "")[:16]}
              for k, v in idx["profiles"].items()} | {"n_units": idx["n_units"], "units_sha256": idx["units_sha256"]})
    if not all(v["passes_audits"] in (True, None) for v in idx["profiles"].values()):
        raise SystemExit(3)  # T-L01 / target leakage = hard stop


def _label_contexts(r: Path, only: Optional[list[str]] = None, files: Optional[list[str]] = None):
    """(sid, fname, stem, fmt, context_key, outcomes npz) for every built outcomes file."""
    from .data.build import file_specs, store_path
    from .data.outcomes import outcome_index

    for sid, fname, meta, fmt in file_specs(only):
        if files and fname not in files:
            continue
        stem = store_path(r, sid, fname).name
        for ctx, npz in sorted(outcome_index(r, sid).items()):
            if npz.name == f"{stem}.npz" or npz.name.startswith(stem + "."):
                yield sid, fname, stem, fmt, ctx, npz


def _splits(r: Path) -> tuple[str, dict[str, dict[str, str]]]:
    from .splits.build import load_profiles

    v = load_profiles()["split_version"]
    d = r / "derived" / "splits" / v
    out = {}
    for p in sorted(d.glob("G*.json")):
        rec = json.loads(p.read_text())
        if rec.get("status") == "built":
            out[rec["profile"]] = rec["assignment"]
    if not out:
        raise SystemExit(f"no built splits under {d}")
    return v, out


@labels_app.command("responsiveness")
def labels_responsiveness(draws: int = typer.Option(2000, "--draws"),
                          root: Optional[str] = typer.Option(None, "--root")) -> None:
    """Training responsiveness per (profile, context) from TRAIN arms only (pooled across contexts if none)."""
    import numpy as np
    import pandas as pd

    from .data.effects import LabelPolicy
    from .data.labels import parents_of
    from .data.outcomes import Outcomes, context_tag
    from .data.labels import responsiveness_by_profile

    r = resolve_root(root)
    v, splits = _splits(r)
    pol = LabelPolicy(bootstrap_draws=draws)
    ctxs = []
    for sid, fname, stem, fmt, ctx, npz in _label_contexts(r):
        cons = pd.read_parquet(r / "canonical" / sid / "_tables" / f"{stem}.constructs.parquet")
        ctxs.append({"cid": f"{sid}/{stem}/{context_tag(ctx)}", "outcomes": Outcomes(npz),
                     "parents": parents_of(cons[cons.context_key == ctx], sid, stem)})
    res = responsiveness_by_profile(ctxs, splits, pol)
    d = r / "derived" / "labels" / v / "responsiveness"
    d.mkdir(parents=True, exist_ok=True)
    summary = {}
    for (prof, cid), rec in sorted(res.items()):
        fn = d / f"{prof}__{cid.replace('/', '__')}.npz"
        np.savez(fn, frac=rec["frac"].astype(np.float64), n_train=rec["n_train"], source=rec["source"])
        summary[f"{prof}/{cid}"] = {"n_train": rec["n_train"], "source": rec["source"],
                                    "n_responsive": int((rec["frac"] > 0).sum())}
    (d / "index.json").write_text(json.dumps(summary, indent=1, sort_keys=True))
    _receipt({"n": len(summary), "pooled": sum(1 for x in summary.values() if x["source"] != "same_context_train")})


@labels_app.command("build")
def labels_build(only: Optional[list[str]] = typer.Option(None, "--only"),
                 file: Optional[list[str]] = typer.Option(None, "--file"),
                 draws: int = typer.Option(2000, "--draws"),
                 nt_pseudo: int = typer.Option(200, "--nt-pseudo"),
                 root: Optional[str] = typer.Option(None, "--root")) -> None:
    """P03 labels for every parent of the selected stores (all profiles), plus the NT pseudo-arm null."""
    import numpy as np
    import pandas as pd

    from .data.csr_store import CSRStore
    from .data.effects import LabelPolicy
    from .data.hgnc import HGNC
    from .data.labels import build_context_labels
    from .data.outcomes import Outcomes, context_tag
    from .evidence.knowledge import Knowledge

    r = resolve_root(root)
    v, splits = _splits(r)
    pol = LabelPolicy(bootstrap_draws=draws)
    ref = r / "raw" / "REF_HGNC"
    hgnc = HGNC(ref / "hgnc_complete_set.txt")
    kn = Knowledge(r / "raw" / "REF_REACTOME" / "ReactomePathways.gmt.zip",
                   r / "raw" / "REF_REACTOME" / "ReactomePathwaysRelation.txt", hgnc,
                   hierarchy_csv=ref / "hgnc_hierarchy.csv", gene_has_family_csv=ref / "hgnc_gene_has_family.csv")
    rd = r / "derived" / "labels" / v / "responsiveness"
    out = {}
    for sid, fname, stem, fmt, ctx, npz in _label_contexts(r, only, file):
        cid = f"{sid}__{stem}__{context_tag(ctx)}"
        resp = {}
        for prof in splits:
            z = np.load(rd / f"{prof}__{cid}.npz", allow_pickle=False)
            resp[prof] = {"frac": z["frac"], "n_train": int(z["n_train"]), "source": str(z["source"])}
        tabs = r / "canonical" / sid / "_tables"
        cons = pd.read_parquet(tabs / f"{stem}.constructs.parquet")
        feats = pd.read_parquet(tabs / f"{stem}.features.parquet")
        dest = r / "derived" / "labels" / v / sid / f"{npz.stem}.parquet"
        panels = r / "derived" / "panels" / v / sid / f"{npz.stem}.parquet"  # outcome-blind, label-free
        rep = build_context_labels(sid, stem, ctx, CSRStore(store_path_of(r, sid, fname)), cons, feats, fmt,
                                   Outcomes(npz), splits, resp, kn, hgnc.symbol, pol, v, dest, nt_pseudo=nt_pseudo,
                                   panels_path=panels, approved=hgnc.approved)
        out[dest.name] = {k: rep[k] for k in ("n_rows", "n_parents", "labels_sha256")} | {
            "nt_null": rep["nt_null"].get("frac_panels_with_directional_call")}
    _receipt(out)


@labels_app.command("programs")
def labels_programs(only: Optional[list[str]] = typer.Option(None, "--only"),
                    file: Optional[list[str]] = typer.Option(None, "--file"),
                    draws: int = typer.Option(2000, "--draws"),
                    n_pseudo: int = typer.Option(200, "--n-pseudo"),
                    root: Optional[str] = typer.Option(None, "--root")) -> None:
    """P05 program labels (profile-independent) for every parent of the selected stores; margin from controls only."""
    import pandas as pd
    import yaml

    from .data.csr_store import CSRStore
    from .data.effects import LabelPolicy
    from .data.hgnc import HGNC
    from .data.programs import build_context_program_labels, load_programs

    r = resolve_root(root)
    v, _ = _splits(r)
    cfg = yaml.safe_load((PKG_ROOT / "configs" / "programs.yaml").read_text())
    hgnc = HGNC(r / "raw" / "REF_HGNC" / "hgnc_complete_set.txt")
    gmt = r / cfg["reactome"]["path"]
    if hashlib.sha256(gmt.read_bytes()).hexdigest() != cfg["reactome"]["gmt_sha256"]:
        print(f"[programs] HARD STOP: {gmt} sha256 differs from configs/programs.yaml", file=sys.stderr)
        raise SystemExit(3)  # pinned GMT changed under us: checksum mismatch = hard stop
    progs = load_programs(cfg, r, lambda s: hgnc.resolve(s).hgnc_id)
    pol = LabelPolicy(bootstrap_draws=draws)
    pi = r / "derived" / "public_assets" / v / "programs" / "index.json"
    pub_idx = {(a["source_id"], a["store"], a["context_key"]): a
               for a in (json.loads(pi.read_text()).values() if pi.exists() else [])}
    out = {}
    for sid, fname, stem, fmt, ctx, npz in _label_contexts(r, only, file):
        tabs = r / "canonical" / sid / "_tables"
        dest = r / "derived" / "labels" / v / sid / f"{npz.stem}.programs.parquet"
        # written under a staging name and renamed only after it reproduces the public definition: a label file that
        # disagrees with (or has no) public program asset never sits where a gold builder would read it
        tmp = dest.with_name(f"{npz.stem}.programs.unverified.parquet")
        rep = build_context_program_labels(sid, stem, ctx, CSRStore(store_path_of(r, sid, fname)),
                                           pd.read_parquet(tabs / f"{stem}.constructs.parquet"),
                                           pd.read_parquet(tabs / f"{stem}.features.parquet"), fmt, progs, pol, tmp,
                                           min_members=int(cfg["min_members_in_universe"]), n_pseudo=n_pseudo)
        pub = pub_idx.get((sid, stem, ctx))
        if pub is None:
            tmp.unlink(missing_ok=True)
            tmp.with_suffix(".json").unlink(missing_ok=True)
            out[dest.name] = {"skipped": "no public program asset for this context (labels not verifiable)"}
            print(f"[programs] skip {sid}/{stem}/{ctx}: no public program asset", file=sys.stderr)
            continue
        if (abs(pub["eps"]["eps_prog"] - rep["eps"]["eps_prog"]) > 0
                or sorted(pub["programs"]) != sorted(rep["programs"])):
            tmp.unlink(missing_ok=True)
            tmp.with_suffix(".json").unlink(missing_ok=True)
            a, b = set(pub["programs"]), set(rep["programs"])
            print(f"[programs] HARD STOP {sid}/{stem}/{ctx}: public eps_prog {pub['eps']['eps_prog']!r} vs labels "
                  f"{rep['eps']['eps_prog']!r}; programs public-only {sorted(a - b)[:5]} labels-only "
                  f"{sorted(b - a)[:5]} (n {len(a)} vs {len(b)})", file=sys.stderr)
            raise SystemExit(3)  # labels and the public program definition disagree: scorer cannot reproduce gold
        tmp.replace(dest)
        tmp.with_suffix(".json").replace(dest.with_suffix(".json"))
        out[dest.name] = {k: rep[k] for k in ("n_programs", "n_parents", "program_labels_sha256",
                                              "class_distribution_x100")} | {"eps_prog": rep["eps"]["eps_prog"],
                                                                            "n_dropped": len(rep["dropped_programs"])}
    _receipt(out)


@labels_app.command("contrasts")
def labels_contrasts(pair: Optional[list[str]] = typer.Option(None, "--pair"),
                     draws: int = typer.Option(2000, "--draws"),
                     root: Optional[str] = typer.Option(None, "--root")) -> None:
    """P06 matched-context contrast labels + label-free panels for every configured context pair."""
    import numpy as np
    import pandas as pd
    import yaml

    from .data.contrast import ContextSide, build_pair_labels
    from .data.csr_store import CSRStore
    from .data.effects import LabelPolicy
    from .data.hgnc import HGNC
    from .data.labels import eligible_mask, parents_of
    from .data.outcomes import ContextControls, Outcomes, context_inputs, context_tag
    from .evidence.knowledge import Knowledge

    r = resolve_root(root)
    v, splits = _splits(r)
    cfg = yaml.safe_load((PKG_ROOT / "configs" / "contrasts.yaml").read_text())
    pol = LabelPolicy(bootstrap_draws=draws)
    ref = r / "raw" / "REF_HGNC"
    hgnc = HGNC(ref / "hgnc_complete_set.txt")
    kn = Knowledge(r / "raw" / "REF_REACTOME" / "ReactomePathways.gmt.zip",
                   r / "raw" / "REF_REACTOME" / "ReactomePathwaysRelation.txt", hgnc,
                   hierarchy_csv=ref / "hgnc_hierarchy.csv", gene_has_family_csv=ref / "hgnc_gene_has_family.csv")
    where = {(sid, ctx): (fname, stem, fmt, npz) for sid, fname, stem, fmt, ctx, npz in _label_contexts(r)}
    rd = r / "derived" / "labels" / v / "responsiveness"
    sides: dict[tuple[str, str], ContextSide] = {}

    def side(sel: dict) -> ContextSide:
        key = (sel["source"], sel["context_key"])
        if key not in sides:
            if len(sides) >= 2:  # keep at most two contexts' control matrices resident
                sides.pop(next(iter(sides)))
            fname, stem, fmt, npz = where[key]
            tabs = r / "canonical" / sel["source"] / "_tables"
            cons = pd.read_parquet(tabs / f"{stem}.constructs.parquet")
            cons = cons[cons.context_key == sel["context_key"]].reset_index(drop=True)
            feats = pd.read_parquet(tabs / f"{stem}.features.parquet")
            st = CSRStore(store_path_of(r, sel["source"], fname))
            ids, proj, lib = context_inputs(st, feats, fmt)
            o = Outcomes(npz)
            if ids != o.hgnc_ids:
                raise SystemExit(3)
            sides[key] = ContextSide(sel["source"], stem, sel["context_key"], st, parents_of(cons, sel["source"], stem),
                                     ids, proj, lib, ContextControls(st, cons, fmt, proj, lib), eligible_mask(o, pol),
                                     o.m0)
        return sides[key]

    out = {}
    for p in cfg["pairs"]:
        if pair and p["id"] not in pair:
            continue
        if (p["a"]["source"], p["a"]["context_key"]) not in where or (p["b"]["source"], p["b"]["context_key"]) not in where:
            out[p["id"]] = {"status": "blocked_missing_outcomes"}
            continue
        a, b = side(p["a"]), side(p["b"])
        resp = {}
        for prof in splits:
            for tag, sd in (("a", a), ("b", b)):
                z = np.load(rd / f"{prof}__{sd.sid}__{sd.stem}__{context_tag(sd.context_key)}.npz", allow_pickle=False)
                resp[(prof, tag)] = {"frac": z["frac"], "n_train": int(z["n_train"]), "source": str(z["source"])}
        rep = build_pair_labels(p, a, b, splits, resp, kn, pol, v,
                                r / "derived" / "labels" / v / "P06" / f"{p['id']}.parquet",
                                r / "derived" / "panels" / v / "P06" / f"{p['id']}.parquet", approved=hgnc.approved)
        out[p["id"]] = {k: rep[k] for k in ("n_matched_pairs", "stats", "labels_sha256")}
    _receipt(out)


@labels_app.command("interactions")
def labels_interactions(only: Optional[list[str]] = typer.Option(["D04"], "--only"),
                        draws: int = typer.Option(2000, "--draws"),
                        root: Optional[str] = typer.Option(None, "--root")) -> None:
    """P08 interaction labels (and the label-free P07/P08 panels) for held-out doubles of combination stores,
    reusing each double's outcome-blind P03 panel. Requires ``labels build`` for the store first."""
    import pandas as pd

    from .data.combination import build_interaction_labels
    from .data.csr_store import CSRStore
    from .data.effects import LabelPolicy

    r = resolve_root(root)
    v, splits = _splits(r)
    pol = LabelPolicy(bootstrap_draws=draws)
    out = {}
    for sid, fname, stem, fmt, ctx, npz in _label_contexts(r, only):
        tabs = r / "canonical" / sid / "_tables"
        pan = pd.read_parquet(r / "derived" / "panels" / v / sid / f"{npz.stem}.parquet")
        rep = build_interaction_labels(sid, stem, ctx, CSRStore(store_path_of(r, sid, fname)),
                                       pd.read_parquet(tabs / f"{stem}.constructs.parquet"),
                                       pd.read_parquet(tabs / f"{stem}.features.parquet"), fmt, pan, splits, pol,
                                       r / "derived" / "labels" / v / "P08" / f"{sid}.{npz.stem}.parquet",
                                       r / "derived" / "panels" / v / "P07P08" / f"{sid}.{npz.stem}.parquet")
        out[f"{sid}/{npz.stem}"] = {k: rep[k] for k in ("stats", "labels_sha256", "class_distribution_i010")}
    _receipt(out)


@labels_app.command("doses")
def labels_doses(only: Optional[list[str]] = typer.Option(["D06"], "--only"),
                 draws: int = typer.Option(2000, "--draws"),
                 root: Optional[str] = typer.Option(None, "--root")) -> None:
    """P09 dose-series labels, shapes and label-free panels (G08i/G08e) for every chemical context."""
    import numpy as np
    import pandas as pd

    from .data.csr_store import CSRStore
    from .data.dose import build_dose_labels
    from .data.effects import LabelPolicy
    from .data.outcomes import Outcomes, context_tag

    r = resolve_root(root)
    v, splits = _splits(r)
    pol = LabelPolicy(bootstrap_draws=draws)
    rd = r / "derived" / "labels" / v / "responsiveness"
    out = {}
    for sid, fname, stem, fmt, ctx, npz in _label_contexts(r, only):
        cid = f"{sid}__{stem}__{context_tag(ctx)}"
        resp = {}
        for prof in ("G08i", "G08e"):
            if prof in splits:
                z = np.load(rd / f"{prof}__{cid}.npz", allow_pickle=False)
                resp[prof] = {"frac": z["frac"], "n_train": int(z["n_train"]), "source": str(z["source"])}
        tabs = r / "canonical" / sid / "_tables"
        rep = build_dose_labels(sid, stem, ctx, CSRStore(store_path_of(r, sid, fname)),
                                pd.read_parquet(tabs / f"{stem}.constructs.parquet"),
                                pd.read_parquet(tabs / f"{stem}.features.parquet"), fmt, Outcomes(npz), splits, resp,
                                pol, v, r / "derived" / "labels" / v / "P09" / f"{npz.stem}.parquet",
                                r / "derived" / "panels" / v / "P09" / f"{npz.stem}.parquet")
        out[npz.stem] = {k: rep[k] for k in ("stats", "shape_distribution")}
    _receipt(out)


@labels_app.command("summarize")
def labels_summarize(draws: int = typer.Option(2000, "--draws"), freeze: bool = typer.Option(False, "--freeze"),
                     root: Optional[str] = typer.Option(None, "--root")) -> None:
    """G3 label gates from TRAIN/DEV rows only (test rows are filtered out at read time): parity with stored
    outcomes, NT null <= 5%, epsilon yield study, class sufficiency per source; --freeze writes configs/labels.yaml."""
    from collections import Counter

    import pandas as pd
    import yaml

    from .data.effects import LabelPolicy
    from .data.labels import EPSILONS, check_parity
    from .data.outcomes import Outcomes

    r = resolve_root(root)
    v, _ = _splits(r)
    pol = LabelPolicy(bootstrap_draws=draws)
    yields: dict[str, dict[str, Counter]] = {}
    gates: dict[str, Any] = {"parity": {}, "nt_null": {}}
    for sid, fname, stem, fmt, ctx, npz in _label_contexts(r):
        lp = r / "derived" / "labels" / v / sid / f"{npz.stem}.parquet"
        if not lp.exists():
            gates["parity"][lp.name] = {"status": "missing"}
            continue
        df = pd.read_parquet(lp, filters=[("partition", "in", ["train", "dev"])])  # test never read
        rep = json.loads(lp.with_suffix(".json").read_text())
        gates["parity"][lp.name] = check_parity(df, Outcomes(npz), pol)
        gates["nt_null"][lp.name] = rep["nt_null"]
        d = df[df.eligible & (df.profile == "G01")]  # one profile: panels differ only by pool 1 across profiles
        for e in EPSILONS:
            col = f"label_e{int(round(e * 100)):03d}"
            yields.setdefault(sid, {}).setdefault(col, Counter()).update(d[col].tolist())
    eps_table = {}
    for sid, per in sorted(yields.items()):
        eps_table[sid] = {}
        for col, cnt in sorted(per.items()):
            n = sum(cnt.values())
            det = {k: cnt.get(k, 0) for k in ("up", "down", "equivalent_mean")}
            nd = sum(det.values())
            shares = {k: (det[k] / nd if nd else 0.0) for k in det}
            eps_table[sid][col] = {"n_eligible": n, "determinate_frac": nd / n if n else 0.0, "class_shares": shares,
                                   "class_sufficient": bool(nd) and min(shares.values()) >= 0.10}
    nt_ok = all(isinstance(x, dict) and x.get("frac_panels_with_directional_call", 1.0) <= 0.05
                for x in gates["nt_null"].values())
    par_ok = all(x.get("passes") for x in gates["parity"].values())
    summary = {"split_version": v, "policy": pol.as_dict(), "policy_sha256": pol.sha256(), "primary_epsilon": 0.10,
               "epsilon_yield_train_dev": eps_table, "nt_null_gate_passes": nt_ok, "parity_passes": par_ok,
               "gates": gates}
    out = r / "derived" / "labels" / v / "summary.json"
    out.write_text(json.dumps(summary, indent=1, sort_keys=True, default=str))
    if freeze:
        if not (nt_ok and par_ok):
            raise SystemExit("refusing to freeze labels: NT null or parity gate failed")
        frozen = {"schema_version": "1.0.0", "split_version": v, "policy": pol.as_dict(),
                  "policy_sha256": pol.sha256(), "primary_epsilon": 0.10, "sensitivity_epsilons": [0.05, 0.20],
                  "class_sufficiency_rule": "each of up/down/equivalent_mean >= 10% of determinate labels per family x source",
                  "class_sufficient_at_primary": {sid: t["label_e010"]["class_sufficient"]
                                                  for sid, t in eps_table.items() if "label_e010" in t},
                  "summary_sha256": hashlib.sha256(out.read_bytes()).hexdigest()}
        (PKG_ROOT / "configs" / "labels.yaml").write_text(
            "# Frozen label policy (G3). Written by `perturb-eval labels summarize --freeze` from train/dev only.\n"
            + yaml.safe_dump(frozen, sort_keys=True))
    _receipt({"summary": str(out), "nt_null_gate": nt_ok, "parity": par_ok,
              "primary_class_sufficient": {sid: t.get("label_e010", {}).get("class_sufficient")
                                           for sid, t in eps_table.items()}})
    if not (nt_ok and par_ok):
        raise SystemExit(3)


@baselines_app.command("evaluate")
def baselines_evaluate(partition: str = typer.Option("dev", "--partition"),
                       allow_test: bool = typer.Option(False, "--allow-test", help="final grid only (G9)"),
                       profile: Optional[list[str]] = typer.Option(None, "--profile"),
                       only: Optional[list[str]] = typer.Option(None, "--only"),
                       root: Optional[str] = typer.Option(None, "--root")) -> None:
    """Fit every baseline per (profile, context) on TRAIN arms and score one partition's P03 labels + Δ MAE.
    Support for kNN transfer spans every context of the same modality family; labels are read for one partition."""
    import pandas as pd

    from .baselines.evaluate import evaluate, write
    from .data.hgnc import HGNC
    from .data.labels import parents_of
    from .data.outcomes import Outcomes, context_tag
    from .evidence.knowledge import Knowledge

    if partition == "test" and not allow_test:
        raise SystemExit("refusing: test-partition baselines are reserved for the final grid (--allow-test, G9)")
    r = resolve_root(root)
    if partition == "test":
        _refuse_unfrozen_test(r)
    v, splits = _splits(r)
    ref = r / "raw" / "REF_HGNC"
    hgnc = HGNC(ref / "hgnc_complete_set.txt")
    kn = Knowledge(r / "raw" / "REF_REACTOME" / "ReactomePathways.gmt.zip",
                   r / "raw" / "REF_REACTOME" / "ReactomePathwaysRelation.txt", hgnc,
                   hierarchy_csv=ref / "hgnc_hierarchy.csv", gene_has_family_csv=ref / "hgnc_gene_has_family.csv")
    ctxs = []
    for sid, fname, stem, fmt, ctx, npz in _label_contexts(r, only):
        cons = pd.read_parquet(r / "canonical" / sid / "_tables" / f"{stem}.constructs.parquet")
        lp = r / "derived" / "labels" / v / sid / f"{npz.stem}.parquet"
        if not lp.exists():
            raise SystemExit(f"labels missing for {lp.name}: run `labels build` first")
        ctxs.append({"cid": f"{sid}/{stem}/{context_tag(ctx)}", "outcomes": Outcomes(npz), "context_key": ctx,
                     "parents": parents_of(cons[cons.context_key == ctx], sid, stem),
                     "labels": pd.read_parquet(lp, filters=[("partition", "==", partition)])})
    rep = evaluate(ctxs, splits, kn, partition=partition, allow_test=allow_test, profiles=profile)
    rep["split_version"] = v
    dest = write(rep, r / "derived" / "baselines" / v / f"{partition}_eval.json")
    summ = {k: {b: round(x[b]["within_gene_auroc"]["macro"], 3) for b in x if isinstance(x[b], dict)
                and "within_gene_auroc" in x[b]} for k, x in rep["results"].items()}
    _receipt({"report": str(dest), "within_gene_auroc_macro": summ})


@baselines_app.command("legacy")
def baselines_legacy(release: str = typer.Option(..., "--release"),
                     partition: list[str] = typer.Option(["dev"], "--partition"),
                     allow_test: bool = typer.Option(False, "--allow-test", help="final grid only (G9)"),
                     root: Optional[str] = typer.Option(None, "--root")) -> None:
    """P01/P02 legacy baselines fitted on ``legacy_fit_rows`` only (DR-029), scored with the vendored scorer."""
    from .baselines.legacy import evaluate_release, fit_legacy, summary_markdown
    from .data.hgnc import HGNC
    from .data.importers.perturbqa import load_all
    from .evidence.knowledge import Knowledge

    if "test" in partition and not allow_test:
        raise SystemExit("refusing: test-partition baselines are reserved for the final grid (--allow-test, G9)")
    r = resolve_root(root)
    if "test" in partition:
        _refuse_unfrozen_test(r)
    ref = r / "raw" / "REF_HGNC"
    hgnc = HGNC(ref / "hgnc_complete_set.txt")
    kn = Knowledge(r / "raw" / "REF_REACTOME" / "ReactomePathways.gmt.zip",
                   r / "raw" / "REF_REACTOME" / "ReactomePathwaysRelation.txt", hgnc,
                   hierarchy_csv=ref / "hgnc_hierarchy.csv", gene_has_family_csv=ref / "hgnc_gene_has_family.csv")
    fits = fit_legacy(load_all(r / "raw" / "D01" / "perturbqa_datasets"), lambda s_: hgnc.resolve(s_).hgnc_id, kn)
    tag = "+".join(sorted(partition))
    dest = r / "reports" / "baselines" / "legacy" / release / tag
    rep = evaluate_release(r, release, partition, fits, kn, dest=dest)
    (dest / "summary.json").write_text(json.dumps(rep, indent=1, sort_keys=True, allow_nan=False) + "\n")
    (dest / "summary.md").write_text(summary_markdown(rep))
    _receipt({"report": str(dest / "summary.json"), "episodes_scored": rep["episodes_scored"],
              "within_gene_auroc_macro": {k: (c.get("auroc") or {}).get("macro_over_groups")
                                          for k, c in rep["cells"].items()},
              "accuracy": {k: c.get("accuracy") for k, c in rep["cells"].items()}})


@baselines_app.command("episodes")
def baselines_episodes(family: list[str] = typer.Option(["P03", "P04", "P07"], "--family"),
                       partition: str = typer.Option("dev", "--partition"),
                       allow_test: bool = typer.Option(False, "--allow-test", help="final grid only (G9)"),
                       profile: Optional[list[str]] = typer.Option(None, "--profile"),
                       baseline: Optional[list[str]] = typer.Option(None, "--baseline",
                                                                    help="default: every registered baseline"),
                       variant: Optional[list[str]] = typer.Option(None, "--variant", help="P07 variants"),
                       source: Optional[str] = typer.Option(None, "--source",
                                                            help="task version under derived/tasks (default: the "
                                                                 "split version), a release name, or a directory"),
                       max_parents: Optional[int] = typer.Option(None, "--max-parents",
                                                                 help="outcome-blind salted sample per profile"),
                       episode_ids: Optional[str] = typer.Option(None, "--episode-ids",
                                                                 help="file of episode ids (one per line or a JSON "
                                                                      "list): restrict to a frozen cohort"),
                       out: Optional[str] = typer.Option(None, "--out"),
                       write_profiles: bool = typer.Option(False, "--write-profiles",
                                                          help="also write every P04 profile .npz"),
                       no_cells: bool = typer.Option(False, "--no-cells", help="skip aggregate.cells_of"),
                       only: Optional[list[str]] = typer.Option(None, "--only",
                                                                help="sources loaded as fit contexts (default all, "
                                                                     "as `baselines evaluate`)"),
                       root: Optional[str] = typer.Option(None, "--root")) -> None:
    """P03/P04/P07 baselines as per-episode submissions on the PUBLIC episodes, fitted per (profile, context) on
    TRAIN arms (as `baselines evaluate`), scored with the vendored scorer into aggregation rows (DR-036 comparators)."""
    from .baselines.episodes import load_inputs, run_episodes
    from .baselines.models import BASELINES

    if partition == "test" and not allow_test:
        raise SystemExit("refusing: test-partition baselines are reserved for the final grid (--allow-test, G9)")
    r = resolve_root(root)
    if partition == "test":
        _refuse_unfrozen_test(r)
    ids = None
    if episode_ids:
        txt = Path(episode_ids).read_text().strip()
        ids = json.loads(txt) if txt.startswith("[") else [x.strip() for x in txt.splitlines() if x.strip()]
    ctxs, splits, kn, v = load_inputs(r, only)
    src = source or v
    tag = "+".join(sorted(profile)) if profile else "all"
    if max_parents is not None:
        tag += f"_sample{max_parents}"
    dest = Path(out) if out else r / "derived" / "baselines" / v / "episodes" / Path(src).name / partition / tag
    run = run_episodes(r, src, family, partition, baseline or BASELINES, profile, dest, allow_test, contexts=ctxs,
                       splits=splits, knowledge=kn, variants=variant, max_parents=max_parents, episode_ids=ids,
                       write_profiles=write_profiles, with_cells=not no_cells)
    rep = run.report

    def _pick(s: dict) -> dict:
        if "q01" in s:
            return {"episodes": s["n_episodes"], "q01_failed": s["q01"]["n_eligible"] - s["q01"]["n_scored"],
                    "all_pearson": s["q01"]["mean_all_pearson"], "skill_vs_no_change": s["q01"]["skill_vs_no_change"],
                    "skill_vs_mean_shift": s["q01"].get("skill_mse_vs_mean_shift"),
                    "q02_signed_p50": s["q02"]["mean_normalized_signed_precision_at_50"]}
        return {"episodes": s["n_episodes"], "eligible": s["n_eligible"], "failed": s["n_failed"],
                "balanced_accuracy": s.get("balanced_accuracy")}
    _receipt({"report": str(dest / "summary.json"), "selection": rep["selection"]["n_parents"],
              "summary": {k: _pick(s) for k, s in rep["summary"].items()},
              "dev_best": {k: x["best"] for k, x in rep["dev_best"].items()}, "seconds": rep["seconds"]})


@tasks_app.command("assets")
def tasks_assets(only: Optional[list[str]] = typer.Option(None, "--only"),
                 library_only: bool = typer.Option(False, "--library-only",
                                                   help="only (re)write controls/library.json; asset bytes untouched"),
                 root: Optional[str] = typer.Option(None, "--root")) -> None:
    """Matched-control pseudobulk assets (control cells only) for every store context / plate group."""
    import pandas as pd

    from .data.build import file_specs, store_path
    from .data.csr_store import CSRStore
    from .data.hgnc import HGNC
    from .splits.build import load_profiles
    from .tasks.assets import build_control_assets, write_index

    r = resolve_root(root)
    v = load_profiles()["split_version"]
    hgnc = HGNC(r / "raw" / "REF_HGNC" / "hgnc_complete_set.txt")
    out = r / "derived" / "public_assets" / v / "controls"
    recs = []
    if library_only:
        from .tasks.assets import control_library_sizes

        lp = out / "library.json"
        lib = json.loads(lp.read_text()) if lp.exists() else {}
        for sid, fname, meta, fmt in file_specs(only):
            sp = store_path(r, sid, fname)
            tabs = r / "canonical" / sid / "_tables"
            lib.update(control_library_sizes(CSRStore(sp), pd.read_parquet(tabs / f"{sp.name}.constructs.parquet"),
                                             fmt, sid, sp.name))
        idx = json.loads((out / "index.json").read_text())
        missing = sorted(set(idx) - set(lib))
        lp.write_text(json.dumps(lib, indent=1, sort_keys=True))
        _receipt({"n_handles": len(lib), "assets_without_library": missing[:20], "path": str(lp)})
        return
    for sid, fname, meta, fmt in file_specs(only):
        sp = store_path(r, sid, fname)
        tabs = r / "canonical" / sid / "_tables"
        recs += build_control_assets(CSRStore(sp), pd.read_parquet(tabs / f"{sp.name}.constructs.parquet"),
                                     pd.read_parquet(tabs / f"{sp.name}.features.parquet"), fmt, sid, sp.name,
                                     lambda h: hgnc.by_id[h]["symbol"] if h in hgnc.by_id else None, out)
    write_index(out, recs)
    _receipt({"n_assets": len(recs), "index": str(out / "index.json")})


@tasks_app.command("programs")
def tasks_programs(only: Optional[list[str]] = typer.Option(None, "--only"),
                   draws: int = typer.Option(2000, "--draws"),
                   n_pseudo: int = typer.Option(200, "--n-pseudo"),
                   root: Optional[str] = typer.Option(None, "--root")) -> None:
    """PUBLIC P05 program definitions per store context: members in the mapped universe, control-only standardizer
    and null margin eps_prog. Runs under the private-read guard: control cells of the canonical store only."""
    from .access import forbid_private_reads
    from .tasks.build import private_roots

    r = resolve_root(root)
    forbid_private_reads(private_roots(r))
    import pandas as pd
    import yaml

    from .data.build import file_specs, store_path
    from .data.csr_store import CSRStore
    from .data.effects import LabelPolicy
    from .data.hgnc import HGNC
    from .data.programs import build_program_asset, load_programs
    from .splits.build import load_profiles
    from .tasks.assets import write_index

    v = load_profiles()["split_version"]
    cfg = yaml.safe_load((PKG_ROOT / "configs" / "programs.yaml").read_text())
    gmt = r / cfg["reactome"]["path"]
    if hashlib.sha256(gmt.read_bytes()).hexdigest() != cfg["reactome"]["gmt_sha256"]:
        raise SystemExit(3)
    hgnc = HGNC(r / "raw" / "REF_HGNC" / "hgnc_complete_set.txt")
    progs = load_programs(cfg, r, lambda s: hgnc.resolve(s).hgnc_id)
    pol = LabelPolicy(bootstrap_draws=draws)
    out = r / "derived" / "public_assets" / v / "programs"
    recs = []
    for sid, fname, meta, fmt in file_specs(only):
        sp = store_path(r, sid, fname)
        tabs = r / "canonical" / sid / "_tables"
        cons = pd.read_parquet(tabs / f"{sp.name}.constructs.parquet")
        feats = pd.read_parquet(tabs / f"{sp.name}.features.parquet")
        st = CSRStore(sp)
        for ctx in sorted(cons.context_key.unique()):
            c = cons[cons.context_key == ctx]
            if not c.is_control.any() or not ((~c.is_control) & c.qc_pass & c.primary_construct).any():
                continue
            rec = build_program_asset(sid, sp.name, ctx, st, cons, feats, fmt, progs, pol, out,
                                      min_members=int(cfg["min_members_in_universe"]), n_pseudo=n_pseudo)
            recs.append(rec)
            print(f"[programs] {sid}/{sp.name} {ctx}: {len(rec['programs'])} programs, "
                  f"eps_prog={rec['eps']['eps_prog']:.4f}, dropped={len(rec['dropped_programs'])}", flush=True)
    write_index(out, recs)
    _receipt({"n_assets": len(recs), "index": str(out / "index.json")})


@tasks_app.command("support")
def tasks_support(family: str = typer.Option("P06", "--family"),
                  root: Optional[str] = typer.Option(None, "--root")) -> None:
    """Export measured TRAINING support responses requested by a family's label-free panels (P06 source_supported).
    Each export passes SupportPolicy(purpose=retrieve): a dev/test arm raises ProhibitedSupport (exit 3)."""
    import pandas as pd

    from .baselines.support import ProhibitedSupport, SupportPolicy
    from .data.outcomes import Outcomes, outcome_index
    from .tasks.support import audit_support, export_support, write_support_index

    r = resolve_root(root)
    v, splits = _splits(r)
    if family == "P06":
        rows = pd.concat([pd.read_parquet(p, columns=["profile", "variant", "condition_supported", "node_supported",
                                                      "source_supported", "context_supported"])
                          for p in sorted((r / "derived" / "panels" / v / "P06").glob("*.parquet"))])
        rows = rows[rows.variant == "source_supported"].drop_duplicates()
    elif family in ("P07", "P08", "P07P08"):
        cc = ["profile", "condition_a", "node_a", "condition_b", "node_b", "source_id", "context_key",
              "single_support_ok"]
        x = pd.concat([pd.read_parquet(p, columns=cc)
                       for p in sorted((r / "derived" / "panels" / v / "P07P08").glob("*.parquet"))])
        x = x[x.single_support_ok]
        rows = pd.concat([x.rename(columns={f"condition_{s}": "condition_supported", f"node_{s}": "node_supported"})
                          [["profile", "condition_supported", "node_supported", "source_id", "context_key"]]
                          for s in ("a", "b")]).rename(columns={"source_id": "source_supported",
                                                               "context_key": "context_supported"}).drop_duplicates()
    elif family == "P09":
        import json as _json

        recs_ = []
        for p in sorted((r / "derived" / "panels" / v / "P09").glob("*.parquet")):
            x = pd.read_parquet(p, columns=["profile", "source_id", "context_key", "doses"]).drop_duplicates()
            for row in x.itertuples(index=False):
                for d in _json.loads(row.doses).values():
                    if d["partition"] == "train":
                        recs_.append({"profile": row.profile, "condition_supported": d["condition_id"],
                                      "node_supported": d["node"], "source_supported": row.source_id,
                                      "context_supported": row.context_key})
        rows = pd.DataFrame(recs_).drop_duplicates() if recs_ else pd.DataFrame(
            columns=["profile", "condition_supported", "node_supported", "source_supported", "context_supported"])
    else:
        raise SystemExit(f"support export for {family} not implemented")
    summary = {}
    try:
        for (prof, sid, ctx), g in rows.groupby(["profile", "source_supported", "context_supported"], sort=True):
            o = Outcomes(outcome_index(r, sid)[ctx])
            out = r / "derived" / "public_assets" / v / "support" / prof
            recs = export_support(o, zip(g.condition_supported, g.node_supported), SupportPolicy(prof, splits[prof]),
                                  out)
            write_support_index(out, recs)
            summary[f"{prof}/{sid}/{ctx}"] = len(recs)
    except ProhibitedSupport as e:
        print(f"[support] HARD STOP: {e}", file=sys.stderr)
        raise SystemExit(3)
    bad = []
    for idx in sorted((r / "derived" / "public_assets" / v / "support").glob("*/index.json")):
        bad += audit_support(json.loads(idx.read_text()), splits)
    if bad:
        print(f"[support] HARD STOP: {len(bad)} exported handles are not TRAIN under the current splits", file=sys.stderr)
        raise SystemExit(3)
    _receipt({"exports": summary, "audit": "passed"})


@run_app.command("cellgemma-hf-plan")
def run_cellgemma_hf_plan(run_id: str = typer.Option(..., "--run-id"), family: list[str] = typer.Option(..., "--family"),
                          partition: list[str] = typer.Option([], "--partition"),
                          view_filter: list[str] = typer.Option([], "--episode-view"),
                          limit: Optional[int] = typer.Option(None, "--limit"),
                          sample_seed: int = typer.Option(0, "--sample-seed"),
                          episode_ids_file: Optional[str] = typer.Option(None, "--episode-ids"),
                          draws: list[int] = typer.Option([0], "--draw"), view: str = typer.Option("full", "--view"),
                          extra_draw_ids: Optional[str] = typer.Option(None, "--extra-draw-ids"),
                          extra_draws: list[int] = typer.Option([], "--extra-draw"),
                          audit_fraction: float = typer.Option(0.02, "--audit-fraction"),
                          tag: str = typer.Option("main", "--tag"),
                          task_set: str = typer.Option("v0.1.0", "--task-set"),
                          root: Optional[str] = typer.Option(None, "--root")) -> None:
    """DR-004 planning pass (CPU): every CellGemma generation a `run predict` with the SAME arguments will read, incl.
    its live-audit regenerations, not yet in the run's cache -> runs/<run>/cellgemma/plans/hf_needed.<tag>.jsonl
    (input of slurm/pe_cellgemma_prod.sbatch). Public episodes only; nothing is generated or written to the cache."""
    from .hashing import live_audit_selected
    from .models import cellgemma as _cg
    from .models.cellgemma_plan import engine_name as _cg_engine
    from .models.manifest import model_manifest_sha256, system_config_sha256
    from .runs.predict import build_request
    from .services.cellgemma_engine import CellGemmaEngine

    r = resolve_root(root)
    system = "cellgemma_e4b"
    eng_name = _cg_engine()
    if eng_name != "hf-cellgemma":
        raise SystemExit(f"configs/models/cellgemma.yaml generation_engine is not hf_batch ({eng_name})")
    man, cfg_sha = model_manifest_sha256(system), system_config_sha256(system, eng_name)
    items, _ = _predict_items(r, family, partition, view_filter, limit, sample_seed, episode_ids_file, draws,
                              extra_draw_ids, extra_draws, task_set, freeze_system=system)
    coll: dict = {}
    eng = CellGemmaEngine(_cellgemma_runtime(r, run_id, None, None, None, collector=coll), None)
    st: Counter = Counter()
    n_audit = 0
    for it in items:
        req = build_request(it, run_id=run_id, system_id=system, system_config_sha256=cfg_sha,
                            model_manifest_sha256=man, view=view, max_generated_tokens=_cg.MAX_NEW_TOKENS,
                            timeout_s=1800.0)
        st[eng.predict(req).status] += 1
        if live_audit_selected(req.request_id, audit_fraction):
            n_audit += 1
            eng.predict(req.model_copy(update={"bypass_ledger": True}))
    d = r / "runs" / run_id / "cellgemma" / "plans"
    d.mkdir(parents=True, exist_ok=True)
    out = d / f"hf_needed.{tag}.jsonl"
    rows = [coll[k] for k in sorted(coll)]
    out.write_text("".join(json.dumps(x, sort_keys=True) + "\n" for x in rows))
    _receipt({"run_id": run_id, "system_config_sha256": cfg_sha, "n_requests": len(items), "n_audit_requests": n_audit,
              "request_status_placeholder": dict(st), "n_needed": len(rows),
              "n_needed_audit": sum(1 for x in rows if x["audit"]),
              "by_decoder": dict(Counter(x["decoder"] for x in rows)), "plan": str(out)})


@run_app.command("predict")
def run_predict(system: str = typer.Option(..., "--system"), run_id: str = typer.Option(..., "--run-id"),
                family: list[str] = typer.Option(..., "--family"),
                partition: list[str] = typer.Option([], "--partition"), view_filter: list[str] = typer.Option(
                    [], "--episode-view", help="filter on the episode's meta view (e.g. metadata_only)"),
                limit: Optional[int] = typer.Option(None, "--limit", help="seeded sample per family"),
                sample_seed: int = typer.Option(0, "--sample-seed"),
                episode_ids_file: Optional[str] = typer.Option(None, "--episode-ids"),
                draws: list[int] = typer.Option([0], "--draw"), view: str = typer.Option("full", "--view"),
                extra_draw_ids: Optional[str] = typer.Option(
                    None, "--extra-draw-ids", help="file of episode ids that also get every --extra-draw"),
                extra_draws: list[int] = typer.Option([], "--extra-draw"),
                base_url: Optional[str] = typer.Option(None, "--base-url"),
                api_key_file: Optional[str] = typer.Option(None, "--api-key-file"),
                served_model: Optional[str] = typer.Option(None, "--served-model"),
                concurrency: int = typer.Option(32, "--concurrency"),
                audit_fraction: float = typer.Option(0.02, "--audit-fraction"),
                task_set: str = typer.Option("v0.1.0", "--task-set", help="task store under derived/tasks/: v0.1.0 "
                                             "(released families), v0.1.0-calib (train-only calibration set) or "
                                             "v0.1.0-view-<view> (paired DGN view)"),
                writer: str = typer.Option("local", "--writer"), hardware: Optional[str] = typer.Option(None, "--hardware"),
                tool_run_id: Optional[str] = typer.Option(
                    None, "--tool-run-id", help="composite systems: the finished cellgemma_e4b run whose profile "
                    "cache supplies the tool block (locked per run)"),
                root: Optional[str] = typer.Option(None, "--root")) -> None:
    """Ledger every planned (episode, draw) of a chat system through the front-end core (exit 3 = hard stop)."""
    import secrets

    from .data.hgnc import HGNC
    from .hashing import sha256_obj
    from .models.manifest import (ManifestError, model_manifest_sha256, serve_spec, serving, system_class,
                                  system_config_sha256)
    from .models.prompting import PublicAssets
    from .runs.predict import PlanItem, ServedConfigMismatch, check_served, run_plan, select_episodes
    from .schemas.episode import Episode
    from .services.app import FrontEnd, FrontEndConfig
    from .services.openai_engine import ChatEngine

    r = resolve_root(root)
    is_cg = system_class(system) == "cellgemma"
    is_cw = system_class(system) == "cellwhisperer"
    is_c2s = system in (serving().get("profile_systems") or {})
    is_comp = system_class(system) == "composite"
    if is_cw:
        from .models.manifest import load_lock, registry
        from .services.cw_engine import CWClient, check_cw_served, cw_parity_status
        from .services.cw_engine import engine_name as cw_engine_name

        cw_reg = registry()["systems"][system]
        engine_name = cw_engine_name(cw_reg)
    else:
        from .models.cellgemma_plan import engine_name as _cg_engine

        engine_name = (_cg_engine() if is_cg else "vllm-c2s" if is_c2s else "vllm-composite" if is_comp
                       else "vllm-chat")
    cg_hf = is_cg and engine_name == "hf-cellgemma"
    if not cg_hf and not (base_url and api_key_file and served_model):
        print("[predict] --base-url, --api-key-file and --served-model are required for a served system",
              file=sys.stderr)
        raise SystemExit(2)
    try:
        ss = serve_spec(system)
        srv_all = serving()
        man, cfg_sha = model_manifest_sha256(system), system_config_sha256(system, engine_name)
        key = Path(api_key_file).read_text().strip() if api_key_file else None
        if cg_hf:  # DR-004: no server; generations were made by the locked HF reference (pe_cellgemma_prod.sbatch)
            from .models.manifest import load_lock, verify_snapshot

            if base_url:
                raise ManifestError("hf-cellgemma is served from its pre-generated cache; do not pass --base-url")
            probs = verify_snapshot(load_lock(system))
            if probs:
                raise ServedConfigMismatch("snapshot differs from lock: " + "; ".join(probs[:5]))
            srv = None
            served = {"engine": "hf_batch", "snapshot": load_lock(system)["snapshot"], "mode": "cache_only"}
        elif is_cw:  # served == declared: the worker's /health identity vs the lock and the cw_worker block
            srv = srv_all["cw_worker"]
            cw_client = CWClient(base_url, key, timeout=1800.0)
            try:
                cw_ident = cw_client.health()
            except Exception as e:  # noqa: BLE001 - an unreachable worker cannot be verified
                raise ServedConfigMismatch(f"CellWhisperer worker identity unavailable: {e}") from e
            probs = check_cw_served(cw_ident, load_lock(system), srv)
            if probs:
                raise ServedConfigMismatch("; ".join(probs[:12]))
            cw_parity = cw_parity_status(system)  # DR-020: carried by every CW result (hard stop if undeclared)
            served = {k: cw_ident.get(k) for k in ("worker_version", "snapshot", "ckpt_sha256", "versions",
                                                    "code_sha256", "device", "batching", "decoding")}
        else:
            comp = srv_all["composite_systems"][system] if is_comp else None
            srv = None if is_cg else (srv_all["profile_systems"][system] if is_c2s
                                      else srv_all["chat_systems"][comp["chat"] if is_comp else system])
            import os as _os

            bad_env = {k: _os.environ.get(k) for k, v in (srv_all["vllm_defaults"].get("env") or {}).items()
                       if _os.environ.get(k) != str(v)}
            if bad_env:
                raise ManifestError(f"serving env differs from the declared vllm_defaults.env: {bad_env}")
            served = check_served(base_url, key, served_model, ss["path"], ss["max_model_len"])
    except (ManifestError, ServedConfigMismatch) as e:
        print(f"[predict] HARD STOP (served != declared): {e}", file=sys.stderr)
        raise SystemExit(3)
    v = "v0.1.0"
    if is_comp:  # the tool source is part of the run's identity: one CellGemma run per composite run, locked
        if not tool_run_id:
            print("[predict] composite systems need --tool-run-id (a finished cellgemma_e4b run)", file=sys.stderr)
            raise SystemExit(2)
        tsrc = {"tool": comp["tool"], "tool_run_id": tool_run_id,
                "cache_dir": str(r / "runs" / tool_run_id / "cellgemma")}
        if not (Path(tsrc["cache_dir"]) / "profiles").is_dir():
            print(f"[predict] HARD STOP: no CellGemma profile cache at {tsrc['cache_dir']}", file=sys.stderr)
            raise SystemExit(3)
        lockp = r / "runs" / run_id / "composite" / f"{system}.tool_source.json"
        if lockp.exists() and json.loads(lockp.read_text()) != tsrc:
            print(f"[predict] HARD STOP: {lockp} names another tool source ({lockp.read_text().strip()}); a run "
                  "cannot mix CellGemma sources", file=sys.stderr)
            raise SystemExit(3)
        lockp.parent.mkdir(parents=True, exist_ok=True)
        if not lockp.exists():
            lockp.write_text(json.dumps(tsrc, sort_keys=True) + "\n")
    from .registry import load_systems as _ls

    own_profile = (_ls()["systems"].get(system) or {}).get("split_profile")  # DR-024: adapted systems
    items, extra_ids = _predict_items(r, family, partition, view_filter, limit, sample_seed, episode_ids_file, draws,
                                      extra_draw_ids, extra_draws, task_set, split_profile=own_profile,
                                      freeze_system=system)
    run_dir = r / "runs" / run_id
    hg = HGNC(r / "raw" / "REF_HGNC" / "hgnc_complete_set.txt")

    def gene_id_of(g: str):
        g = g.strip()
        if g in hg.by_id:
            return g
        return hg.approved.get(g) or hg.approved.get(g.upper())

    if is_cw:
        from .services.cw_engine import CWEngine, ZStore

        assets = PublicAssets(r / "derived" / "public_assets" / v)
        zs = None if cw_reg["drop_embedding"] else ZStore(run_dir / "cellwhisperer" / "z", cw_client, assets, hg,
                                                          cw_ident)
        eng = CWEngine(system, cw_reg, srv, srv_all["cw_tracks"][cw_reg["track"]], cw_client, zs, cw_ident,
                       report_path=run_dir / "parse" / f"{system}.{writer}.jsonl", hardware=hardware,
                       parity=cw_parity)
        max_gen = int(srv["max_new_tokens"])
    elif is_cg:
        from .models import cellgemma as _cg
        from .models.calibration import Calibrator
        from .models.cellgemma_plan import cellgemma_cfg
        from .models.manifest import LOCK_DIR
        from .services.cellgemma_engine import CellGemmaEngine

        cal_name = cellgemma_cfg().get("calibrator")
        cal = Calibrator.from_json((LOCK_DIR.parent / "calibrators" / cal_name).read_text()) if cal_name else None
        cg_rt = _cellgemma_runtime(r, run_id, base_url, key, served_model)
        eng = CellGemmaEngine(cg_rt, cal, report_path=run_dir / "parse" / f"{system}.{writer}.jsonl",
                              hardware=hardware)
        max_gen = _cg.MAX_NEW_TOKENS
    elif is_c2s:
        from .models.calibration import Calibrator
        from .models.manifest import LOCK_DIR
        from .services.c2s_engine import C2SEngine, C2SRuntime

        cal = (Calibrator.from_json((LOCK_DIR.parent / "calibrators" / srv["calibrator"]).read_text())
               if srv.get("calibrator") else None)
        rt = C2SRuntime(system, r / "derived" / "public_assets" / v, run_dir / system, man, ss["max_model_len"],
                        base_url=base_url, api_key=key, served_model=served_model, decoding=srv["decoding"],
                        top_genes=int(srv["top_genes"]))
        eng = C2SEngine(rt, cal, report_path=run_dir / "parse" / f"{system}.{writer}.jsonl", hardware=hardware)
        max_gen = ss["max_model_len"]
    elif is_comp:
        from .services.composite_engine import CompositeEngine

        eng = CompositeEngine(system, base_url, key, served_model, srv,
                              PublicAssets(r / "derived" / "public_assets" / v),
                              _cellgemma_runtime(r, tool_run_id, None, None, None), comp, gene_id_of=gene_id_of,
                              report_path=run_dir / "parse" / f"{system}.{writer}.jsonl", hardware=hardware)
        max_gen = int(srv["max_new_tokens"])
    else:
        eng = ChatEngine(system, base_url, key, served_model, srv, PublicAssets(r / "derived" / "public_assets" / v),
                         gene_id_of=gene_id_of, report_path=run_dir / "parse" / f"{system}.{writer}.jsonl",
                         hardware=hardware)
        max_gen = int(srv["max_new_tokens"])
    core = FrontEnd(FrontEndConfig(run_id=run_id, system_id=system, system_config_sha256=cfg_sha,
                                   model_manifest_sha256=man, token=secrets.token_hex(16), run_dir=run_dir,
                                   writer=writer), eng)
    summ = run_plan(core, items, run_id=run_id, system_id=system, system_config_sha256=cfg_sha,
                    model_manifest_sha256=man, view=view, max_generated_tokens=max_gen,
                    timeout_s=1800.0, concurrency=concurrency, audit_fraction=audit_fraction,
                    log=lambda s: print(s, flush=True))
    summ.update(families=family, task_set=task_set, partitions=partition, episode_views=view_filter, limit=limit, draws=draws,
                extra_draws=extra_draws, n_extra_draw_episodes=len(extra_ids),
                served_model=served, hgnc_sha256=hg.sha256, engine=eng.name, config_engine=engine_name,
                writer=writer)
    if is_comp:
        summ.update(tool_source=tsrc, composite=comp)
    if not is_cw:  # every system's summary carries its declared parity outcome (DR-023; CW sets its own below)
        from .models.parity_status import parity_outcome as _po

        _par = _po(system)
        summ.update(parity_status=_par["parity_status"], parity=_par)
    if is_cg:  # DR-004: the engine that generated every profile, and the vLLM parity outcome that chose it
        from .models.cellgemma_plan import generation_engine as _cg_gen
        from .models.parity_status import parity_outcome

        summ.update(generation_engine=_cg_gen(), parity=parity_outcome(system),
                    generation_accounting=cg_rt.generation_accounting())
    if is_cw:
        from .models import cw_prompting as _cwp

        summ.update(parity_status=cw_parity["parity_status"], parity=cw_parity, protocol=_cwp.CW_PROTOCOL_VERSION,
                    transport_retries=cw_client.n_retries)
    out = run_dir / "predict" / f"{system}.{writer}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summ, indent=1, sort_keys=True, default=str))
    _receipt({k: summ[k] for k in ("n_requests", "status", "failure_codes", "tokens", "generation_wall_s",
                                    "live_audit", "infra_errors", "parity_status") if k in summ})
    if summ["infra_errors"]:
        raise SystemExit(4)


def _cellgemma_runtime(r: Path, run_id: str, base_url: Optional[str], key: Optional[str],
                       served_model: Optional[str], engine: Optional[str] = None, collector: Optional[dict] = None):
    from .models.cellgemma_plan import cellgemma_cfg
    from .models.manifest import load_lock, model_manifest_sha256
    from .services.cellgemma_engine import CellGemmaRuntime

    v = "v0.1.0"
    return CellGemmaRuntime(Path(load_lock("cellgemma_e4b")["snapshot"]), cellgemma_cfg(),
                            r / "derived" / "public_assets" / v, r / "runs" / run_id / "cellgemma",
                            model_manifest_sha256("cellgemma_e4b"), base_url=base_url, api_key=key,
                            served_model=served_model, engine=engine, collector=collector)


def _refuse_unfrozen_test(r: Path, systems: Optional[list[str]] = None) -> None:
    """T-H09 for host-side test work with no model system (baselines): the text protocol, scorer and every frozen
    config must equal ``configs/runs/final_freeze.json`` (exit 3)."""
    from .runs.freeze import check as freeze_check

    probs = freeze_check(r, systems or [])
    if probs:
        print(f"[freeze] HARD STOP (T-H09, final-test freeze): {'; '.join(probs[:12])}", file=sys.stderr)
        raise SystemExit(3)


def _predict_items(r: Path, family: list[str], partition: list[str], view_filter: list[str], limit: Optional[int],
                   sample_seed: int, episode_ids_file: Optional[str], draws: list[int],
                   extra_draw_ids: Optional[str], extra_draws: list[int],
                   task_set: str = "v0.1.0", split_profile: Optional[str] = None,
                   freeze_system: Optional[str] = None) -> tuple[list, set[str]]:
    """The (episode, draw) plan of a predict run; shared by `run predict` and `run cellgemma-hf-plan`.

    ``split_profile`` (a system registered with one, DR-024): every selected episode must belong to that profile and,
    when partitions are given, sit in one of them *under that profile*. Anything else refuses the whole plan.
    ``freeze_system``: a plan that touches a test episode is final-test execution and runs only if the system, the
    text protocol, the scorer and every frozen config equal ``configs/runs/final_freeze.json`` (T-H09; exit 3)."""
    from .hashing import sha256_obj
    from .runs.freeze import check as freeze_check
    from .runs.freeze import touches_test
    from .runs.predict import PlanItem, profile_scope_violations, select_episodes
    from .schemas.episode import Episode

    if task_set not in ("v0.1.0", "v0.1.0-calib") and not task_set.startswith("v0.1.0-view-"):
        raise SystemExit(f"unknown task set {task_set}")
    task_root = r / "derived" / "tasks" / task_set
    ids = set(Path(episode_ids_file).read_text().split()) if episode_ids_file else None
    extra_ids = set(Path(extra_draw_ids).read_text().split()) if extra_draw_ids else set()
    items = []
    test_touched = False
    for fam in family:
        sel = select_episodes(task_root, fam, partition or None, view_filter or None, limit, sample_seed, ids)
        test_touched = test_touched or touches_test([m for _, m in sel], partition or None)
        if split_profile:
            bad = profile_scope_violations([m for _, m in sel], split_profile, partition or None)
            if bad:
                raise SystemExit(f"{fam}: {len(bad)} selected episode(s) lie outside split profile {split_profile}"
                                 f"{' partitions ' + ','.join(partition) if partition else ''} (DR-024), e.g. "
                                 f"{bad[:3]}")
        for ep, m in sel:
            e = Episode.model_validate(ep)
            ds = list(draws) + ([d for d in extra_draws if d not in draws] if e.episode_id in extra_ids else [])
            for d in ds:
                items.append(PlanItem(e, sha256_obj(e), d, fam))
    if test_touched:
        if not freeze_system:
            raise SystemExit("refusing: this plan touches test episodes and names no system to check against the "
                             "final freeze (T-H09)")
        probs = freeze_check(r, [freeze_system])
        if probs:
            print(f"[predict] HARD STOP (T-H09, final-test freeze): {'; '.join(probs[:12])}", file=sys.stderr)
            raise SystemExit(3)
    return items, extra_ids


def _plan_specs(rt, rows: list[dict], hg) -> list[tuple[dict, object]]:
    from .schemas.episode import Intervention

    out = []
    for row in rows:
        it = Intervention.model_validate(row["intervention"])
        sym = {t: hg.by_id[t]["symbol"] for t in it.targets if t in hg.by_id}
        out.append((row, rt.spec([it], row["handle"], sym)))
    return out


@models_app.command("cellgemma-plan")
def models_cellgemma_plan(purpose: str = typer.Option("parity", "--purpose", help="parity | calibration"),
                          n: int = typer.Option(60, "--n"), run_id: str = typer.Option(..., "--run-id"),
                          profile: list[str] = typer.Option([], "--profile", help="split profiles that must agree"),
                          root: Optional[str] = typer.Option(None, "--root")) -> None:
    """Write a CellGemma profile plan (native inputs only; label-free) and the HF prompts file for it."""
    from .data.hgnc import HGNC
    from .models.cellgemma_plan import measured_conditions, select

    r = resolve_root(root)
    rows = select(measured_conditions(r), purpose, n if purpose == "parity" else None, profiles=profile or None)
    rt = _cellgemma_runtime(r, run_id, None, None, None)
    hg = HGNC(r / "raw" / "REF_HGNC" / "hgnc_complete_set.txt")
    d = r / "runs" / run_id / "cellgemma" / "plans"
    d.mkdir(parents=True, exist_ok=True)
    plan, prompts, skipped = [], [], Counter()
    for row, spec in _plan_specs(rt, rows, hg):
        if spec is None:
            skipped["unsupported_or_no_decoder"] += 1
            continue
        pr = rt.prompt(spec)
        plan.append({**row, "key": spec.key, "text": spec.text, "notes": spec.notes,
                     "prompt_sha256": hashlib.sha256(pr.encode()).hexdigest()})
        prompts.append({"id": spec.key, "prompt": pr})
    dedup = {p["key"]: p for p in plan}
    (d / f"{purpose}.plan.jsonl").write_text("".join(json.dumps(x, sort_keys=True) + "\n" for x in dedup.values()))
    seen, pr_rows = set(), []
    for x in prompts:
        if x["id"] not in seen:
            seen.add(x["id"])
            pr_rows.append(x)
    (d / f"{purpose}.prompts.jsonl").write_text("".join(json.dumps(x) + "\n" for x in pr_rows))
    _receipt({"purpose": purpose, "n_rows": len(rows), "n_profiles": len(dedup), "skipped": dict(skipped),
              "by_decoder": dict(Counter(x["decoder"] for x in dedup.values())),
              "by_source": dict(Counter(x["source_id"] for x in dedup.values())),
              "plan": str(d / f"{purpose}.plan.jsonl")})


@models_app.command("cellgemma-parity")
def models_cellgemma_parity(run_id: str = typer.Option(..., "--run-id"),
                            root: Optional[str] = typer.Option(None, "--root")) -> None:
    """HF-vs-vLLM distributional parity report (criteria: configs/models/parity.yaml). Exit 1 if it fails."""
    from .models.cellgemma_parity import analyze

    r = resolve_root(root)
    run_dir = r / "runs" / run_id
    rows = [json.loads(x) for x in (run_dir / "cellgemma" / "plans" / "parity.plan.jsonl").read_text().splitlines()
            if x.strip()]
    rt = _cellgemma_runtime(r, run_id, None, None, None)
    rep = analyze(run_dir, rt, rows, run_dir / "cellgemma" / "hf" / "parity.hf.jsonl")
    card = run_dir / "cellgemma" / "hf" / "card.json"
    if card.exists():
        c = json.loads(card.read_text())
        rep["card_example"] = {k: v for k, v in c.items() if k not in ("text", "text_head")}
    (run_dir / "cellgemma" / "parity.json").write_text(json.dumps(rep, indent=1, sort_keys=True))
    _receipt({k: rep[k] for k in ("n_profiles", "passed", "failures")} | {
        "metrics": {m: {k: v for k, v in x.items() if k in ("cross_mean", "within_hf_mean", "within_vllm_mean",
                                                             "D_mean", "D_ci", "passed")}
                    for m, x in rep["metrics"].items()}, "rates": rep["rates"],
        "card_example": rep.get("card_example")})
    if not rep["passed"]:
        raise SystemExit(1)


def _profile_runtime(r: Path, system: str, run_id: str, base_url: Optional[str], key: Optional[str],
                     served_model: Optional[str]):
    from .models.manifest import model_manifest_sha256, serve_spec, serving, system_class

    if system_class(system) == "cellgemma":
        return _cellgemma_runtime(r, run_id, base_url, key, served_model)
    from .services.c2s_engine import C2SRuntime

    blk = serving()["profile_systems"][system]
    return C2SRuntime(system, r / "derived" / "public_assets" / "v0.1.0", r / "runs" / run_id / system,
                      model_manifest_sha256(system), int(blk["max_model_len"]), base_url=base_url, api_key=key,
                      served_model=served_model, decoding=blk["decoding"], top_genes=int(blk["top_genes"]))


def _plan_rows_specs(r: Path, system: str, rt, plan: str) -> list:
    from .data.hgnc import HGNC
    from .models.manifest import system_class

    hg = HGNC(r / "raw" / "REF_HGNC" / "hgnc_complete_set.txt")
    rows = [json.loads(x) for x in Path(plan).read_text().splitlines() if x.strip()]
    out = []
    for row, spec in _plan_specs(rt, rows, hg):
        if system_class(system) == "cellgemma" and (spec is None or spec.key != row["key"]):
            print(f"[profile] HARD STOP: plan row {row['condition_id']} key changed "
                  f"({row['key'][:12]} -> {spec.key[:12] if spec else None})", file=sys.stderr)
            raise SystemExit(3)
        if spec is not None:
            out.append((row, spec))
    return out


@models_app.command("profile-prompts")
def models_profile_prompts(system: str = typer.Option(..., "--system"), run_id: str = typer.Option(..., "--run-id"),
                           plan: str = typer.Option(..., "--plan"), out: str = typer.Option(..., "--out"),
                           root: Optional[str] = typer.Option(None, "--root")) -> None:
    """Export the exact prompts of a plan for one profile system ({id: profile key, prompt}); offline."""
    r = resolve_root(root)
    rt = _profile_runtime(r, system, run_id, None, None, None)
    rows = _plan_rows_specs(r, system, rt, plan)
    seen, lines = set(), []
    for _row, sp in rows:
        if sp.key not in seen:
            seen.add(sp.key)
            lines.append(json.dumps({"id": sp.key, "prompt": rt.prompt(sp)}) + "\n")
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text("".join(lines))
    _receipt({"system": system, "n_prompts": len(lines), "out": out})


@models_app.command("calibrate")
def models_calibrate(system: str = typer.Option(..., "--system"), run_id: str = typer.Option(..., "--run-id"),
                     family: list[str] = typer.Option(["P01", "P02"], "--family"),
                     task_set: str = typer.Option("v0.1.0-calib", "--task-set"),
                     name: str = typer.Option("legacy.v1", "--name", help="calibrator version: locks/calibrators/"
                                              "<system>.<name>.json (frozen; a refit needs a new name)"),
                     root: Optional[str] = typer.Option(None, "--root")) -> None:
    """Plan B5: fit the train-only closed-class calibrator of a profile system (CellGemma, C2S) from the cached native
    profiles of the TRAIN calibration set (run `run predict --task-set v0.1.0-calib --partition train` first). Features
    are captured from the real engine readout; folds group by perturbation; L2 by out-of-fold log loss. Writes the
    frozen calibrator and a report; naming it in the system config is a separate, deliberate step."""
    from collections import Counter

    from .access import assert_train_only, check_path
    from .models import calibrate as C
    from .models.manifest import LOCK_DIR, model_manifest_sha256, serving, system_class, system_config_sha256
    from .runs.predict import build_request
    from .services.engine import EngineUnavailable

    if task_set != "v0.1.0-calib":
        raise SystemExit("calibrators are fitted on the train-only calibration task set only")
    r = resolve_root(root)
    cls = system_class(system)
    if cls == "cellgemma":
        from .models.cellgemma_plan import engine_name
        from .services.cellgemma_engine import CellGemmaEngine as Eng

        eng_name = engine_name()
    elif system in (serving().get("profile_systems") or {}):  # the same test `run predict` uses (classes c2s_*)
        from .services.c2s_engine import C2SEngine as Eng

        eng_name = "vllm-c2s"
    else:
        raise SystemExit(f"{system}: only profile systems (cellgemma, c2s) have calibrators")
    man, cfg_sha = model_manifest_sha256(system), system_config_sha256(system, eng_name)
    items, _ = _predict_items(r, family, ["train"], ["baseline_profile"], None, 0, None, [0], None, [], task_set)
    rt = _profile_runtime(r, system, run_id, None, None, None)  # no server: cache-only
    eng = Eng(rt, None)
    eng.capture = []
    st: Counter = Counter()
    for it in items:
        req = build_request(it, run_id=run_id, system_id=system, system_config_sha256=cfg_sha,
                            model_manifest_sha256=man, view="full", max_generated_tokens=16384, timeout_s=1800.0)
        try:
            st[eng.predict(req).status] += 1
        except EngineUnavailable as e:
            st["profile_not_cached"] += 1
            if st["profile_not_cached"] <= 3:
                print(f"[calibrate] missing profile: {e}", file=sys.stderr)
    golds, gold_sha = {}, {}
    for fam in family:
        gp = check_path(r / "derived" / "tasks" / task_set / fam / "private" / "gold.jsonl", "fit_train")
        rows = [json.loads(x) for x in gp.read_text().splitlines() if x.strip()]
        assert_train_only([g["provenance"]["partition"] for g in rows], f"{system} calibration ({fam})")
        golds.update({g["episode_id"]: g for g in rows})
        gold_sha[fam] = hashlib.sha256(gp.read_bytes()).hexdigest()
    if st["profile_not_cached"]:
        print(f"[calibrate] {st['profile_not_cached']} of {len(items)} episodes lack cached profiles; fitting on the "
              "rest (reported)", file=sys.stderr)
    cal, rep = C.fit_all(eng.capture, golds)
    rep.update(system=system, run_id=run_id, task_set=task_set, families=family, name=name,
               system_config_sha256_at_capture=cfg_sha, model_manifest_sha256=man, episodes=dict(st),
               n_episodes=len(items), gold_sha256=gold_sha)
    print(json.dumps({k: rep[k] for k in ("episodes", "n_captured", "calibrator_sha256")}, sort_keys=True))
    for kind, kr in rep["kinds"].items():
        msg = {k: kr.get(k) for k in ("status", "n_rows", "n_clusters", "class_counts", "l2")}
        for arm in ("cv_fitted", "cv_uncalibrated", "cv_base_rate"):
            if arm in kr:
                msg[arm] = {m: round(v, 4) for m, v in kr[arm].items() if isinstance(v, float)}
        print(f"[calibrate] {kind}: {json.dumps(msg, sort_keys=True)}")
    if cal is None:
        print("[calibrate] nothing fitted", file=sys.stderr)
        raise SystemExit(1)
    lock = LOCK_DIR.parent / "calibrators" / f"{system}.{name}.json"
    C.write(cal, rep, lock, r / "runs" / run_id / "calibration" / f"{system}.{name}.report.json")
    print(f"[calibrate] wrote {lock} (sha256 {cal.sha256()[:12]}); name it in the system config to use it")


@models_app.command("c2s-parity")
def models_c2s_parity(system: str = typer.Option(..., "--system"), run_id: str = typer.Option(..., "--run-id"),
                      plan: str = typer.Option(..., "--plan"), root: Optional[str] = typer.Option(None, "--root")) -> None:
    """C2S HF-vs-vLLM greedy parity report (criteria: configs/models/parity.yaml `c2s`). Exit 1 if it fails."""
    from .models.c2s_parity import analyze

    r = resolve_root(root)
    rt = _profile_runtime(r, system, run_id, None, None, None)
    rows = _plan_rows_specs(r, system, rt, plan)
    specs = {}
    for row, sp in rows:
        sp.notes = {**sp.notes, "decoder": row.get("decoder")}
        specs[sp.key] = sp
    sysdir = r / "runs" / run_id / system
    rep = analyze(sysdir, rt, [row for row, _ in rows], specs)
    (sysdir / "parity.json").write_text(json.dumps(rep, indent=1, sort_keys=True))
    _receipt({k: rep[k] for k in ("n_prompts", "passed", "failures", "metrics")} | {"celltype": rep.get("celltype")})
    if not rep["passed"]:
        raise SystemExit(1)


@run_app.command("freeze")
def run_freeze(system: list[str] = typer.Option(..., "--system", help="every system of the final grid"),
               release: list[str] = typer.Option(..., "--release", help="every release the final grid packages"),
               check_only: bool = typer.Option(False, "--check", help="compare against the recorded freeze; write nothing"),
               root: Optional[str] = typer.Option(None, "--root")) -> None:
    """T-H09 (DR-044): record the final-test freeze once (configs/runs/final_freeze.json, O_EXCL), or --check it."""
    from .runs import freeze as fz

    r = resolve_root(root)
    if check_only:
        probs = fz.check(r, system, release)
        _receipt({"freeze": str(fz.FREEZE_PATH), "frozen": not probs, "problems": probs})
        raise SystemExit(0 if not probs else 3)
    try:
        rec = fz.write(r, system, release)
    except fz.FreezeRefusal as e:
        print(f"[freeze] refused: {e}", file=sys.stderr)
        raise SystemExit(3)
    _receipt({"freeze": str(fz.FREEZE_PATH), "systems": sorted(rec["systems"]),
              "excluded_systems": rec["excluded_systems"], "releases": rec["releases"], "scorer": rec["scorer"]})


@run_app.command("pilot-plan")
def run_pilot_plan(name: str = typer.Option("pilot_g6", "--name"), root: Optional[str] = typer.Option(None, "--root")) -> None:
    """Freeze the G6 dev-pilot selection (outcome-blind, paired views) under runs/_plans/<name>/ (exit 3 if a
    family's frozen selection would change)."""
    from .runs.pilot import PlanChanged, write_plan

    try:
        _receipt(write_plan(resolve_root(root), name))
    except PlanChanged as e:
        print(f"[pilot-plan] HARD STOP: {e}", file=sys.stderr)
        raise SystemExit(3)


@run_app.command("final-plan")
def run_final_plan(root: Optional[str] = typer.Option(None, "--root")) -> None:
    """Freeze the G9 final-grid cohorts (configs/runs/final_g9.yaml, DR-054) under runs/_plans/final_g9/: TEST units,
    outcome-blind salted order, pilot-lineage and inventory exposure filtered from gold provenance only (exit 3 if a
    written cohort or id file would change)."""
    from .runs.final import write_plan as _write_final
    from .runs.pilot import PlanChanged

    try:
        _receipt(_write_final(resolve_root(root)))
    except PlanChanged as e:
        print(f"[final-plan] HARD STOP: {e}", file=sys.stderr)
        raise SystemExit(3)


@run_app.command("freeze-comparators")
def run_freeze_comparators(run_id: str = typer.Option(..., "--run-id"),
                           report: str = typer.Option(..., "--report",
                                                      help="summary.json of a FULL dev `baselines episodes` run"),
                           root: Optional[str] = typer.Option(None, "--root")) -> None:
    """Freeze the registry's B* comparators (dev-best baseline + fit-manifest sha) to runs/<run>/primary/
    comparators.json before any test prediction of that run (DR-044, DR-054; exit 3 if it would change or the run
    has begun)."""
    from .runs.final import freeze_comparators
    from .runs.pilot import PlanChanged

    try:
        rec = freeze_comparators(resolve_root(root), run_id, Path(report))
    except PlanChanged as e:
        print(f"[freeze-comparators] HARD STOP: {e}", file=sys.stderr)
        raise SystemExit(3)
    _receipt({k: {"best": v["best"], "values": v["values"], "fit_manifest_sha256": v["fit_manifest_sha256"]}
              for k, v in rec["comparators"].items()} | {"fixed": rec["fixed_comparators"]})


@run_app.command("pilot-exposure")
def run_pilot_exposure(name: str = typer.Option("pilot_g6", "--name"), root: Optional[str] = typer.Option(None, "--root")) -> None:
    """Freeze the lineage components the pilot showed to models (T-L10; excluded from every G9 test cohort) to
    derived/exposure/<name>.lineage.json."""
    from .runs.pilot import exposed_lineage

    r = resolve_root(root)
    res = exposed_lineage(r, name)
    out = r / "derived" / "exposure" / f"{name}.lineage.json"
    out.write_text(json.dumps(res, indent=1, sort_keys=True))
    _receipt({k: res[k] for k in ("plan", "n_components", "by_family", "components_sha256")} | {"out": str(out)})


@run_app.command("profile-generate")
def run_profile_generate(system: str = typer.Option(..., "--system"),
                         run_id: str = typer.Option(..., "--run-id"), plan: Optional[str] = typer.Option(None, "--plan"),
                         draws: list[int] = typer.Option([0], "--draw"),
                         base_url: str = typer.Option(..., "--base-url"),
                         api_key_file: str = typer.Option(..., "--api-key-file"),
                         served_model: str = typer.Option(..., "--served-model"),
                         concurrency: int = typer.Option(64, "--concurrency"),
                         celltype: Optional[str] = typer.Option(None, "--celltype",
                                                                help="C2S card example inputs {id, sentence}"),
                         writer: str = typer.Option("local", "--writer"),
                         hardware: Optional[str] = typer.Option(None, "--hardware"),
                         root: Optional[str] = typer.Option(None, "--root")) -> None:
    """Generate (or reuse) the native profiles of a plan on the served system (exit 3 = served != declared)."""
    import time as _t
    import urllib.request
    from concurrent.futures import ThreadPoolExecutor, as_completed

    from .models.manifest import ManifestError, serve_spec
    from .runs.predict import ServedConfigMismatch, check_served

    r = resolve_root(root)
    try:
        ss = serve_spec(system)
        key = Path(api_key_file).read_text().strip()
        served = check_served(base_url, key, served_model, ss["path"], ss["max_model_len"])
    except (ManifestError, ServedConfigMismatch) as e:
        print(f"[profile] HARD STOP (served != declared): {e}", file=sys.stderr)
        raise SystemExit(3)
    rt = _profile_runtime(r, system, run_id, base_url, key, served_model)
    sysdir = r / "runs" / run_id / ("cellgemma" if system == "cellgemma_e4b" else system)
    sysdir.mkdir(parents=True, exist_ok=True)
    from .models.parity_status import parity_outcome

    summ: dict = {"run_id": run_id, "system": system, "served_model": served, "hardware": hardware, "writer": writer,
                  "parity": parity_outcome(system)}
    if celltype:
        from .engines.c2s_hf import CARD_CELLTYPE

        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        res = []
        for x in (json.loads(y) for y in Path(celltype).read_text().splitlines() if y.strip()):
            words = x["sentence"].split()
            prompt = CARD_CELLTYPE.format(num_genes=len(words), organism=x.get("organism", "Homo sapiens"),
                                          cell_sentence=" ".join(words))
            body = {"model": served_model, "prompt": prompt, "max_tokens": 20, "temperature": 0.0, "n": 1}
            req = urllib.request.Request(f"{base_url}/v1/completions", data=json.dumps(body).encode(), method="POST",
                                         headers={"content-type": "application/json", "authorization": f"Bearer {key}"})
            with opener.open(req, timeout=600) as resp:
                j = json.loads(resp.read())
            res.append({"id": x["id"], "answer": j["choices"][0]["text"].strip(),
                        "finish_reason": j["choices"][0].get("finish_reason"),
                        "completion_tokens": (j.get("usage") or {}).get("completion_tokens")})
        (sysdir / f"celltype.vllm.{writer}.jsonl").write_text("".join(json.dumps(x) + "\n" for x in res))
        summ["celltype"] = [x["answer"] for x in res]
    n_err = 0
    if plan:
        specs = [sp for _row, sp in _plan_rows_specs(r, system, rt, plan)]
        jobs = [(sp, d) for sp in {sp.key: sp for sp in specs}.values() for d in draws]
        t0, n_new, fin, toks = _t.monotonic(), 0, Counter(), []
        with ThreadPoolExecutor(concurrency) as ex:
            futs = {ex.submit(rt.generation, sp, d): (sp.key, d) for sp, d in jobs}
            for k, f in enumerate(as_completed(futs), 1):
                try:
                    rec, now = f.result()
                    n_new += int(now)
                    fin[rec.get("finish_reason")] += 1
                    toks.append(rec.get("completion_tokens") or 0)
                except Exception as e:  # noqa: BLE001 - infra errors are counted and fail the job (exit 4)
                    n_err += 1
                    print(f"[profile] {futs[f][0][:12]} d{futs[f][1]}: {type(e).__name__}: {e}", flush=True)
                if k % 25 == 0 or k == len(jobs):
                    print(f"[profile] {k}/{len(jobs)} new={n_new} err={n_err} {_t.monotonic() - t0:.0f}s", flush=True)
        summ.update(plan=plan, n_profiles=len({sp.key for sp in specs}), draws=draws, n_jobs=len(jobs),
                    generated_now=n_new, errors=n_err, finish_reasons=dict(fin),
                    completion_tokens={"sum": int(sum(toks)), "mean": (sum(toks) / len(toks)) if toks else None,
                                       "max": max(toks) if toks else None},
                    wall_s=round(_t.monotonic() - t0, 1))
    (sysdir / f"generate.{writer}.json").write_text(json.dumps(summ, indent=1, sort_keys=True, default=str))
    _receipt({k: v for k, v in summ.items() if k not in ("served_model",)})
    if n_err:
        raise SystemExit(4)


def store_path_of(r: Path, sid: str, fname: str) -> Path:
    from .data.build import store_path

    return store_path(r, sid, fname)


harbor_app = typer.Typer(no_args_is_help=True, help="Harbor task trees rendered from an immutable release (G4)")
app.add_typer(harbor_app, name="harbor")


@tasks_app.command("build")
def tasks_build(release: str = typer.Option(..., "--release", help="release name under $PE/releases"),
                family: list[str] = typer.Option(..., "--family"),
                root: Optional[str] = typer.Option(None, "--root"),
                dry_run: bool = typer.Option(False, "--dry-run")) -> None:
    """Assemble an immutable release from built families (spec §20 `tasks build`): strict validation, every episode's
    oracle graded through the real verifier, referenced public assets hash-checked and copied. Hard stop = exit 3."""
    from .release_build import ReleaseHardStop, assemble

    fams, sets = [], {}
    for f in family:  # "P03" or "P03@v0.1.0-view-metadata_only" (a paired-view task set, DGN)
        fam, _, ts = f.partition("@")
        fams.append(fam)
        if ts:
            sets[fam] = ts
    try:
        res = assemble(resolve_root(root), release, fams, dry_run=dry_run, task_sets=sets or None,
                       log=lambda m: print(m, file=sys.stderr, flush=True))
    except ReleaseHardStop as e:
        print(f"HARD STOP {e}", file=sys.stderr)
        raise typer.Exit(3)
    _receipt(res)


@harbor_app.command("render")
def harbor_render(release: str = typer.Option(..., "--release"),
                  backend: str = typer.Option("singularity", "--backend", help="singularity | docker"),
                  family: list[str] = typer.Option(..., "--family"),
                  partition: list[str] = typer.Option(..., "--partition", help="dev | test (repeatable)"),
                  episode_ids: Optional[str] = typer.Option(None, "--episode-ids", help="file, one id per line"),
                  subset: Optional[str] = typer.Option(None, "--subset", help="subset directory name"),
                  root: Optional[str] = typer.Option(None, "--root"),
                  dry_run: bool = typer.Option(False, "--dry-run")) -> None:
    """Render Harbor task trees for a release subset (merkle verified first; immutable subset directory)."""
    from .release import ReleaseConflictError
    from .release_build import ReleaseHardStop, render_subset

    if backend not in ("singularity", "docker"):
        raise typer.BadParameter("backend must be singularity or docker")
    ids = None
    if episode_ids:
        ids = [x.strip() for x in Path(episode_ids).read_text().splitlines() if x.strip()]
    try:
        res = render_subset(resolve_root(root), release, backend=backend, families=family, partitions=partition,
                            episode_ids=ids, subset=subset, dry_run=dry_run,
                            log=lambda m: print(m, file=sys.stderr, flush=True))
    except (ReleaseHardStop, ReleaseConflictError) as e:
        print(f"HARD STOP {e}", file=sys.stderr)
        raise typer.Exit(3)
    _receipt(res)


def main() -> None:  # pragma: no cover
    app()


if __name__ == "__main__":  # pragma: no cover
    main()
