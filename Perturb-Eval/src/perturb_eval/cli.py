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
                                   panels_path=panels)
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
        rep = build_context_program_labels(sid, stem, ctx, CSRStore(store_path_of(r, sid, fname)),
                                           pd.read_parquet(tabs / f"{stem}.constructs.parquet"),
                                           pd.read_parquet(tabs / f"{stem}.features.parquet"), fmt, progs, pol, dest,
                                           min_members=int(cfg["min_members_in_universe"]), n_pseudo=n_pseudo)
        pub = pub_idx.get((sid, stem, ctx))
        if pub is not None and (abs(pub["eps"]["eps_prog"] - rep["eps"]["eps_prog"]) > 0
                                or sorted(pub["programs"]) != sorted(rep["programs"])):
            raise SystemExit(3)  # labels and the public program definition disagree: scorer cannot reproduce gold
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
                                r / "derived" / "panels" / v / "P06" / f"{p['id']}.parquet")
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


@tasks_app.command("assets")
def tasks_assets(only: Optional[list[str]] = typer.Option(None, "--only"),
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


def store_path_of(r: Path, sid: str, fname: str) -> Path:
    from .data.build import store_path

    return store_path(r, sid, fname)


def main() -> None:  # pragma: no cover
    app()


if __name__ == "__main__":  # pragma: no cover
    main()
