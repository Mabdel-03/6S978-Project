"""Task build drivers (G4). The PUBLIC phase runs as its own process (``python -m perturb_eval.tasks.build public``)
that installs ``access.forbid_private_reads`` over every private root BEFORE importing any data code, so a public
builder that tried to open outcomes, labels, gold or a private release would raise (T-L05). The PRIVATE phase (gold)
runs afterwards in a normal process and only joins private labels onto the public query maps.

Layout: ``$PE/derived/tasks/<split_version>/<family>/{public/episodes.jsonl, index/meta.jsonl,
private/gold.jsonl, build.json}``.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def private_roots(root: Path) -> list[Path]:
    d = root / "derived"
    # the raw PerturbQA CSVs carry legacy labels: public builders read the label-free legacy index instead
    # raw/D07 (PertReasonQA) carries labels and reference paths in the same records as the prompts: public builders
    # read the allowlisted M04 index instead
    return [d / "outcomes", d / "labels", d / "gold", d / "repro", d / "baselines", root / "releases",
            root / "raw" / "D01" / "perturbqa_datasets", root / "raw" / "D07"]


def legacy_index(root: Path) -> dict:
    """PRIVATE step: assert the D01 inventory (T-D01) and write the label-free row index for the public builders."""
    import pandas as pd

    from ..data.importers.perturbqa import assert_inventory, load_all
    from ..splits.build import load_profiles

    ds = root / "raw" / "D01" / "perturbqa_datasets"
    inv = assert_inventory(ds)
    rows = [{"subset": r.subset, "kind": r.kind, "pert": r.pert, "gene": r.gene, "split": r.split, "line": r.line}
            for rs in load_all(ds).values() for r in rs]
    v = load_profiles()["split_version"]
    out = root / "derived" / "panels" / v / "D01" / "legacy_rows.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_parquet(out, index=False)
    import hashlib

    return {"n_rows": len(rows), "path": str(out), "sha256": hashlib.sha256(out.read_bytes()).hexdigest(),
            "shards": inv["shards"]}


def _public_legacy(root: Path, family: str, partitions: list[str]) -> dict:
    import pandas as pd

    from ..data.hgnc import HGNC
    from ..data.importers.perturbqa import Row, shard_plan
    from ..splits.build import load_profiles
    from .common import write_jsonl
    from .legacy import (CALIB_TASK_SUFFIX, CELL_LINE, LEGACY_STORE, calib_perts, calib_shard_plan, dev_shard_plan,
                         legacy_episode, query_order)

    v = load_profiles()["split_version"]
    hgnc = HGNC(root / "raw" / "REF_HGNC" / "hgnc_complete_set.txt")
    resolve = lambda s_: hgnc.resolve(s_).hgnc_id  # noqa: E731
    sym = lambda h: hgnc.by_id[h]["symbol"] if h in hgnc.by_id else None  # noqa: E731
    assets = json.loads((root / "derived" / "public_assets" / v / "controls" / "index.json").read_text())
    by_store = {}
    for a in assets.values():
        if not a["control_group"]:
            by_store.setdefault((a["source_id"], a["store"]), a)
    df = pd.read_parquet(root / "derived" / "panels" / v / "D01" / "legacy_rows.parquet")
    kind = "de" if family == "P01" else "dir"
    calib = partitions == ["train"]
    if "train" in partitions and not calib:
        raise SystemExit("the calibration (train) partition is built alone, into its own task version")
    chosen = {}
    if calib:  # plan B5: TRAIN perturbations only (legacy_fit_rows), outcome-blind, shared across files of a cell
        allrows = {}
        for (sub_, kd_), g_ in df.groupby(["subset", "kind"], sort=True):
            allrows[(sub_, kd_)] = [Row(x.subset, x.kind, x.pert, x.gene, "?", x.split, int(x.line))
                                    for x in g_.itertuples(index=False)]
        chosen = calib_perts(allrows)
    recs = []
    for sub, g in df[df.kind == kind].groupby("subset", sort=True):
        rows = [Row(x.subset, x.kind, x.pert, x.gene, "?", x.split, int(x.line)) for x in g.itertuples(index=False)]
        by = {r.legacy_id: r for r in rows}
        ordered = query_order(rows)  # DR-029: salted, outcome-blind order inside each perturbation
        if calib:
            plans = {"train": calib_shard_plan(ordered, sub, chosen.get(CELL_LINE[sub], set()))}
        else:
            plans = {"test": shard_plan(ordered), "dev": dev_shard_plan(ordered, sub)}
        asset = by_store.get(LEGACY_STORE[sub])
        for part in partitions:
            for sh in plans.get(part, []):
                # calibration episodes exist only for profile models, which need the matched-control profile
                for view in (("baseline_profile",) if calib else ("metadata_only", "baseline_profile")):
                    recs.append(legacy_episode(sh, by, part, view, resolve, sym, asset))
    d = _task_dir(root, v + (CALIB_TASK_SUFFIX if calib else ""), family)
    n, sha_pub = write_jsonl(d / "public" / "episodes.jsonl", (r.episode for r in recs))
    _, sha_meta = write_jsonl(d / "index" / "meta.jsonl", ({"episode_id": r.episode_id, **r.meta} for r in recs))
    from collections import Counter

    rep = {"family": family, "split_version": v, "n_episodes": n, "partitions": partitions,
           "by_partition_view": {f"{p}/{w}": c for (p, w), c in Counter((r.meta["partition"], r.meta["view"])
                                                                       for r in recs).items()},
           "n_parents": len({r.episode["parent_episode_id"] for r in recs}),
           "public_sha256": sha_pub, "meta_sha256": sha_meta, "private_read_guard": [str(p) for p in private_roots(root)]}
    (d / "public_build.json").write_text(json.dumps(rep, indent=1, sort_keys=True))
    return rep


def _task_dir(root: Path, version: str, family: str) -> Path:
    return root / "derived" / "tasks" / version / family


def load_assignments(root: Path, version: str) -> dict[str, dict[str, str]]:
    """Built split profiles {profile: {node: partition}} (split membership is run metadata, not a label)."""
    out = {}
    for p in sorted((root / "derived" / "splits" / version).glob("G*.json")):
        rec = json.loads(p.read_text())
        if rec.get("status") == "built":
            out[rec["profile"]] = rec["assignment"]
    if not out:
        raise SystemExit(f"no built split profiles for {version}")
    return out


VIEW_FAMILIES = ("P03", "P05")  # P04 needs the baseline profile: it defines the scored gene universe


def view_suffix(view: str) -> str:
    """Task-set suffix of a paired diagnostic view (DGN01 = ``metadata_only``); the primary view has none."""
    return "" if view == "baseline_profile" else f"-view-{view}"


def public_phase(root: Path, family: str, partitions: list[str], only: list[str] | None,
                 view: str = "baseline_profile") -> dict:
    from ..access import forbid_private_reads

    forbid_private_reads(private_roots(root))  # installed before any data module is imported
    import pandas as pd

    from ..data.build import file_specs, store_path
    from ..data.hgnc import HGNC
    from ..data.labels import parents_of
    from ..splits.build import load_profiles
    from .common import write_jsonl
    from .measured import public_p03, public_p04, public_p05

    if family not in ("P01", "P02", "P03", "P04", "P05", "P06", "P07", "P08", "P09", "I01", "M04"):
        raise SystemExit(f"public builder for {family} not implemented in this driver")
    if view not in ("baseline_profile", "metadata_only"):
        raise SystemExit(f"unknown view {view}")
    if view != "baseline_profile" and family not in VIEW_FAMILIES:
        raise SystemExit(f"paired-view task sets are built for {VIEW_FAMILIES} only (legacy P01/P02 carry both views)")
    if family in ("P01", "P02"):
        return _public_legacy(root, family, partitions)
    if family == "I01":
        return _public_i01(root)
    if family == "M04":
        return _public_m04(root, partitions)
    if family == "P09":
        return _public_p09(root, partitions)
    if family == "P06":
        return _public_p06(root, partitions)
    if family in ("P07", "P08"):
        return _public_combination(root, family, partitions)
    v = load_profiles()["split_version"]
    hgnc = HGNC(root / "raw" / "REF_HGNC" / "hgnc_complete_set.txt")
    sym = lambda h: hgnc.by_id[h]["symbol"] if h in hgnc.by_id else None  # noqa: E731
    pa = root / "derived" / "public_assets" / v
    assets = json.loads((pa / "controls" / "index.json").read_text())
    by_ctx = {(a["source_id"], a["store"], a["context_key"], a["control_group"]): a for a in assets.values()}
    progs = {}
    if family == "P05":
        progs = {(a["source_id"], a["store"], a["context_key"]): a
                 for a in json.loads((pa / "programs" / "index.json").read_text()).values()}
    assign = load_assignments(root, v) if family in ("P04", "P05") else {}
    recs = []
    for sid, fname, meta, fmt in file_specs(only):
        stem = store_path(root, sid, fname).name
        cons = pd.read_parquet(root / "canonical" / sid / "_tables" / f"{stem}.constructs.parquet")
        aof = lambda c, g, s=sid, t=stem: by_ctx[(s, t, c, g or "")]  # noqa: E731
        if family == "P03":
            for pp in sorted((root / "derived" / "panels" / v / sid).glob(f"{stem}*.parquet")):
                recs += public_p03(sid, stem, pd.read_parquet(pp), cons, aof, sym, partitions=partitions, view=view)
            continue
        par = parents_of(cons, sid, stem)
        if family == "P04":
            recs += public_p04(sid, stem, par, cons, assign, aof, sym, partitions=partitions, view=view,
                               approved=hgnc.approved)
        else:
            have = {c for (s, t, c) in progs if (s, t) == (sid, stem)}
            par = par[par.context_key.isin(have)]
            recs += public_p05(sid, stem, par, assign, aof, lambda c, s=sid, t=stem: progs[(s, t, c)], sym,
                               partitions=partitions, view=view)
    d = _task_dir(root, v + view_suffix(view), family)
    n, sha_pub = write_jsonl(d / "public" / "episodes.jsonl", (r.episode for r in recs))
    _, sha_meta = write_jsonl(d / "index" / "meta.jsonl", ({"episode_id": r.episode_id, **r.meta} for r in recs))
    rep = {"family": family, "split_version": v, "n_episodes": n, "partitions": partitions, "view": view,
           "task_set": v + view_suffix(view),
           "n_parents": len({r.episode["parent_episode_id"] for r in recs}),
           "public_sha256": sha_pub, "meta_sha256": sha_meta, "private_read_guard": [str(p) for p in private_roots(root)]}
    (d / "public_build.json").write_text(json.dumps(rep, indent=1, sort_keys=True))
    return rep


def _public_p06(root: Path, partitions: list[str]) -> dict:
    """Runs inside the guarded public process (guard installed by ``public_phase``)."""
    import pandas as pd

    from ..data.hgnc import HGNC
    from ..splits.build import load_profiles
    from .common import write_jsonl
    from .contrast_tasks import public_p06

    v = load_profiles()["split_version"]
    hgnc = HGNC(root / "raw" / "REF_HGNC" / "hgnc_complete_set.txt")
    pa = root / "derived" / "public_assets" / v
    assets = json.loads((pa / "controls" / "index.json").read_text())
    by_ctx = {(a["source_id"], a["store"], a["context_key"], a["control_group"]): a for a in assets.values()}
    sup: dict[tuple[str, str], dict] = {}
    for idx in sorted((pa / "support").glob("*/index.json")):
        for rec in json.loads(idx.read_text()).values():
            sup[(rec["profile"], rec["condition_id"])] = rec
    cons_cache: dict[tuple[str, str], object] = {}

    def cons_of(sid: str, stem: str, cid: str):
        if (sid, stem) not in cons_cache:
            cons_cache[(sid, stem)] = pd.read_parquet(
                root / "canonical" / sid / "_tables" / f"{stem}.constructs.parquet").set_index("condition_id")
        return cons_cache[(sid, stem)].loc[cid]

    recs, skipped = [], {}
    for pp in sorted((root / "derived" / "panels" / v / "P06").glob("*.parquet")):
        r, sk = public_p06(pd.read_parquet(pp), cons_of, lambda s_, t, c, g: by_ctx[(s_, t, c, g or "")],
                           lambda prof, cid: sup.get((prof, cid)),
                           lambda h: hgnc.by_id[h]["symbol"] if h in hgnc.by_id else None, partitions=partitions)
        recs += r
        for k, n in sk.items():
            skipped[f"{pp.stem}:{k}"] = n
    d = _task_dir(root, v, "P06")
    n, sha_pub = write_jsonl(d / "public" / "episodes.jsonl", (r.episode for r in recs))
    _, sha_meta = write_jsonl(d / "index" / "meta.jsonl", ({"episode_id": r.episode_id, **r.meta} for r in recs))
    rep = {"family": "P06", "split_version": v, "n_episodes": n, "partitions": partitions, "skipped": skipped,
           "n_parents": len({r.episode["parent_episode_id"] for r in recs}),
           "public_sha256": sha_pub, "meta_sha256": sha_meta, "private_read_guard": [str(p) for p in private_roots(root)]}
    (d / "public_build.json").write_text(json.dumps(rep, indent=1, sort_keys=True))
    return rep


def _support_index(root: Path, v: str) -> dict[tuple[str, str], dict]:
    sup: dict[tuple[str, str], dict] = {}
    for idx in sorted((root / "derived" / "public_assets" / v / "support").glob("*/index.json")):
        for rec in json.loads(idx.read_text()).values():
            sup[(rec["profile"], rec["condition_id"])] = rec
    return sup


def _public_combination(root: Path, family: str, partitions: list[str]) -> dict:
    """Runs inside the guarded public process (guard installed by ``public_phase``)."""
    import pandas as pd

    from ..data.hgnc import HGNC
    from ..splits.build import load_profiles
    from .combination_tasks import public_combination
    from .common import write_jsonl

    v = load_profiles()["split_version"]
    hgnc = HGNC(root / "raw" / "REF_HGNC" / "hgnc_complete_set.txt")
    pa = root / "derived" / "public_assets" / v
    assets = json.loads((pa / "controls" / "index.json").read_text())
    by_ctx = {(a["source_id"], a["store"], a["context_key"], a["control_group"]): a for a in assets.values()}
    sup = _support_index(root, v)
    recs, skipped = [], {}
    for pp in sorted((root / "derived" / "panels" / v / "P07P08").glob("*.parquet")):
        pan = pd.read_parquet(pp)
        if not len(pan):
            continue
        sid, stem = str(pan.source_id.iloc[0]), str(pan.store.iloc[0])
        cons = pd.read_parquet(root / "canonical" / sid / "_tables" / f"{stem}.constructs.parquet").set_index(
            "condition_id")
        rr, sk = public_combination(family, pan, lambda c: cons.loc[c],
                                    lambda c, g, s_=sid, t=stem: by_ctx[(s_, t, c, g or "")],
                                    lambda prof, cid: sup.get((prof, cid)),
                                    lambda h: hgnc.by_id[h]["symbol"] if h in hgnc.by_id else None,
                                    partitions=partitions)
        recs += rr
        for k, n in sk.items():
            skipped[f"{pp.stem}:{k}"] = n
    d = _task_dir(root, v, family)
    n, sha_pub = write_jsonl(d / "public" / "episodes.jsonl", (r.episode for r in recs))
    _, sha_meta = write_jsonl(d / "index" / "meta.jsonl", ({"episode_id": r.episode_id, **r.meta} for r in recs))
    rep = {"family": family, "split_version": v, "n_episodes": n, "partitions": partitions, "skipped": skipped,
           "n_parents": len({r.episode["parent_episode_id"] for r in recs}),
           "public_sha256": sha_pub, "meta_sha256": sha_meta, "private_read_guard": [str(p) for p in private_roots(root)]}
    (d / "public_build.json").write_text(json.dumps(rep, indent=1, sort_keys=True))
    return rep


def _public_p09(root: Path, partitions: list[str]) -> dict:
    import pandas as pd

    from ..splits.build import load_profiles
    from .common import write_jsonl
    from .dose_tasks import public_p09

    from ..data.hgnc import HGNC

    v = load_profiles()["split_version"]
    hgnc = HGNC(root / "raw" / "REF_HGNC" / "hgnc_complete_set.txt")
    sym = lambda h: hgnc.by_id[h]["symbol"] if h in hgnc.by_id else None  # noqa: E731
    pa = root / "derived" / "public_assets" / v
    assets = json.loads((pa / "controls" / "index.json").read_text())
    by_ctx = {(a["source_id"], a["store"], a["context_key"], a["control_group"]): a for a in assets.values()}
    sup = _support_index(root, v)
    recs, skipped = [], {}
    for pp in sorted((root / "derived" / "panels" / v / "P09").glob("*.parquet")):
        pan = pd.read_parquet(pp)
        if not len(pan):
            continue
        sid, stem = str(pan.source_id.iloc[0]), str(pan.store.iloc[0])
        cons = pd.read_parquet(root / "canonical" / sid / "_tables" / f"{stem}.constructs.parquet").set_index(
            "condition_id")
        rr, sk = public_p09(pan, lambda c: cons.loc[c], lambda c, g, s_=sid, t=stem: by_ctx[(s_, t, c, g or "")],
                            lambda prof, cid: sup.get((prof, cid)), partitions=partitions, symbol_of=sym)
        recs += rr
        for k, n in sk.items():
            skipped[f"{pp.stem}:{k}"] = n
    d = _task_dir(root, v, "P09")
    n, sha_pub = write_jsonl(d / "public" / "episodes.jsonl", (r.episode for r in recs))
    _, sha_meta = write_jsonl(d / "index" / "meta.jsonl", ({"episode_id": r.episode_id, **r.meta} for r in recs))
    rep = {"family": "P09", "split_version": v, "n_episodes": n, "partitions": partitions, "skipped": skipped,
           "n_parents": len({r.episode["parent_episode_id"] for r in recs}),
           "public_sha256": sha_pub, "meta_sha256": sha_meta, "private_read_guard": [str(p) for p in private_roots(root)]}
    (d / "public_build.json").write_text(json.dumps(rep, indent=1, sort_keys=True))
    return rep


def _lock_entry(key: str) -> dict:
    from ..paths import PKG_ROOT

    return json.loads((PKG_ROOT / "locks" / "sources.lock.json").read_text())["entries"][key]


def _hgnc_resolver(root: Path):
    from ..data.hgnc import HGNC

    hgnc = HGNC(root / "raw" / "REF_HGNC" / "hgnc_complete_set.txt")
    return (lambda s_: hgnc.resolve(s_).hgnc_id), (lambda h: hgnc.by_id[h]["symbol"] if h in hgnc.by_id else None)


def i01_index(root: Path) -> dict:
    """PRIVATE step (I01): verify the GSE files against the lock and the 52 + 25 annotated inventory (hard stop on
    mismatch), then write the LABEL-FREE member index read by the public builder."""
    from collections import Counter

    from ..splits.build import load_profiles
    from .common import write_jsonl
    from .interpretation import InventoryMismatch, load_groups, member_index

    locked = {k: x["sha256"] for k, x in _lock_entry("D01/perturbqa_datasets")["files"].items()}
    try:
        groups = load_groups(root / "raw" / "D01" / "perturbqa_datasets", locked)
    except InventoryMismatch as e:
        print(f"[I01] HARD STOP: {e}", file=sys.stderr)
        raise SystemExit(3)
    resolve, _ = _hgnc_resolver(root)
    rows = member_index(groups, resolve)
    v = load_profiles()["split_version"]
    out = root / "derived" / "panels" / v / "I01" / "members.jsonl"
    n, sha = write_jsonl(out, rows)
    rep = {"n_groups": n, "by_kind": dict(Counter(r["kind"] for r in rows)),
           "totals_in_files": {k: len(g) for k, g in groups.items()},
           "n_members": sum(r["n_members"] for r in rows), "n_unmapped_members": sum(r["n_unmapped"] for r in rows),
           "n_duplicate_members": sum(r["n_duplicate_members"] for r in rows),
           "member_size_range": [min(r["n_members"] for r in rows), max(r["n_members"] for r in rows)],
           "path": str(out), "sha256": sha}
    (out.parent / "members_build.json").write_text(json.dumps(rep, indent=1, sort_keys=True))
    return rep


def _legacy_perts(root: Path, v: str, resolve) -> dict[str, dict[str, set[str]]]:
    import pandas as pd

    p = root / "derived" / "panels" / v / "D01" / "legacy_rows.parquet"
    if not p.exists():
        return {}
    df = pd.read_parquet(p, columns=["subset", "pert", "split"]).drop_duplicates()
    out: dict[str, dict[str, set[str]]] = {}
    for x in df.itertuples(index=False):
        cell = "k562" if x.subset in ("k562", "k562_set") else x.subset
        h = resolve(x.pert)
        if h:
            out.setdefault(cell, {}).setdefault(x.split, set()).add(h)
    return out


def m04_index(root: Path) -> dict:
    """PRIVATE step (M04): lock check of every D07 file used, allowlisted field extraction with a byte-identical
    re-render of every released test prompt, dev reconstruction from the official valid split, lineage links to our
    conditions, and the DR-018 audit (aggregates only). Writes ``derived/panels/<v>/M04/items.jsonl`` (no labels,
    no reference paths) and ``derived/audits/<v>/M04_pertreason_audit.json``."""
    import hashlib
    from collections import Counter, defaultdict

    import pandas as pd

    from ..splits.build import load_profiles
    from . import pertreason as pr
    from .common import write_jsonl

    d07 = root / "raw" / "D07" / "PertReasonQA"
    files = pr.used_files(d07)
    try:
        hashes = pr.verify_locked(d07, _lock_entry("D07/PertReasonQA")["files"],
                                  [x for ps in files.values() for x in ps])
    except pr.InventoryMismatch as e:
        print(f"[M04] HARD STOP: {e}", file=sys.stderr)
        raise SystemExit(3)
    resolve, _ = _hgnc_resolver(root)
    v = load_profiles()["split_version"]
    lidx = pr.lineage_index(pd.read_parquet(root / "derived" / "exposure" / "conditions.parquet").to_dict("records"),
                            load_assignments(root, v))
    legacy = _legacy_perts(root, v, resolve)
    rows, obs = [], []
    counts: Counter = Counter()
    excluded: Counter = Counter()
    audit = pr.AuditAccumulator()
    sig: dict[tuple[str, str], dict[str, Any]] = {}
    cross = Counter()
    links: dict[tuple[str, str], dict] = {}

    def _row(fo, path, oid, variant, f, part, recon, link):
        return {"fold": fo["fold"], "family": fo["family"], "split_cell": fo["split_cell"],
                "split_pert": fo["split_pert"], "source_file": str(path.relative_to(d07)), "orig_id": oid,
                "variant": variant, "partition": part, "prompt_reconstructed": recon,
                "prompt_sha256": hashlib.sha256(pr.render_native(f).encode()).hexdigest(), "fields": f,
                "lineage": link}

    try:
        for variant in pr.VARIANT_DIRS:
            seen: set[tuple[str, str]] = set()
            for path in files[variant]:
                fo = pr.fold_of(path.name)
                for line in path.open():
                    rec = json.loads(line)
                    if set(rec) != pr.PROMPT_KEYS:
                        raise pr.InventoryMismatch(f"{path.name}: record keys {sorted(rec)}")
                    k = (fo["fold"], str(rec["id"]))
                    if k in seen:
                        raise pr.InventoryMismatch(f"duplicate item {k} in {variant}")
                    seen.add(k)
                    counts[(variant, fo["fold"])] += 1
                    f = pr.parse_released(rec, variant)
                    if f is None:
                        excluded[f"{variant}|{fo['fold']}|template_mismatch"] += 1
                        continue
                    mod = pr.modality_of(f["pert_type"], f["perturbation_text"])
                    if k not in links:
                        links[k] = pr.link_item(f, mod, resolve, lidx, legacy)
                    s_ = {x: f[x] for x in ("cell", "pert_type", "perturbation_text", "gene", "perts", "basal",
                                            "entities")}
                    if k in sig:
                        cross["same_fields" if sig[k] == s_ else "fields_differ"] += 1
                    else:
                        sig[k] = s_
                    if variant == "no_path":
                        audit.add(fo["fold"], rec, f, mod)
                        fam = fo["family"]
                        for g, lvl in f["basal"]:
                            obs.append((f["cell"], fam, rec["basal_context"][g], lvl))
                    rows.append(_row(fo, path, k[1], variant, f, "test", False, links[k]))
        th = pr.fit_thresholds(obs)
        repro = Counter("reproduced" if pr.level_of(float(x), th[f"{c}|{fam}"]) == lvl else "not_reproduced"
                        for c, fam, x, lvl in obs)
        for path in files["valid"]:
            fo = pr.fold_of(path.name)
            for line in path.open():
                rec = json.loads(line)
                if set(rec) != {"id", "input", "output", "basal_context"}:
                    raise pr.InventoryMismatch(f"{path.name}: record keys {sorted(rec)}")
                k = (fo["fold"], str(rec["id"]))
                for variant in pr.VARIANT_DIRS:
                    counts[(variant, fo["fold"])] += 1
                    f, why = pr.reconstruct_valid(rec, fo["family"], th, variant)
                    if f is None:
                        excluded[f"{variant}|{fo['fold']}|{why}"] += 1
                        continue
                    mod = pr.modality_of(f["pert_type"], f["perturbation_text"])
                    if k not in links:
                        links[k] = pr.link_item(f, mod, resolve, lidx, legacy)
                    rows.append(_row(fo, path, k[1], variant, f, "dev", True, links[k]))
    except pr.InventoryMismatch as e:
        print(f"[M04] HARD STOP: {e}", file=sys.stderr)
        raise SystemExit(3)
    out = root / "derived" / "panels" / v / "M04" / "items.jsonl"
    n, sha = write_jsonl(out, rows)
    # lineage summary per fold (condition level = cell x perturbation)
    lin: dict[str, dict[str, Any]] = {}
    cond_seen: dict[str, set] = defaultdict(set)
    for r in rows:
        if r["variant"] != "no_path":
            continue
        f, lk = r["fields"], r["lineage"]
        cond = (f["cell"], "+".join(f["perts"]))
        s_ = lin.setdefault(r["fold"], {"n_items": 0, "n_conditions": 0, "conditions_by_source": Counter(),
                                         "items_by_source": Counter(), "exposure_conditions": Counter(),
                                         "partitions_conditions": defaultdict(Counter),
                                         "perturbqa_conditions": Counter()})
        s_["n_items"] += 1
        s_["items_by_source"][lk["source"]] += 1
        if cond in cond_seen[r["fold"]]:
            continue
        cond_seen[r["fold"]].add(cond)
        s_["n_conditions"] += 1
        s_["conditions_by_source"][lk["source"]] += 1
        for e in lk.get("exposure", []):
            s_["exposure_conditions"][e] += 1
        for prof, parts in (lk.get("partitions") or {}).items():
            for pp in parts:
                s_["partitions_conditions"][prof][pp] += 1
        if "perturbqa" in lk:
            s_["perturbqa_conditions"][lk["perturbqa"]] += 1
    lin_j = {fold: {k: (dict(x) if isinstance(x, Counter) else
                        {p: dict(c) for p, c in x.items()} if isinstance(x, defaultdict) else x)
                    for k, x in d.items()} for fold, d in lin.items()}
    rep = {"release": pr.RELEASE, "files_verified_sha256": hashes, "n_index_rows": n, "index_sha256": sha,
           "index_path": str(out),
           "records_per_variant_fold": {f"{a}|{b}": c for (a, b), c in sorted(counts.items())},
           "rows_per_partition_variant": dict(Counter(f"{r['partition']}|{r['variant']}" for r in rows)),
           "excluded": dict(sorted(excluded.items())), "cross_variant_field_consistency": dict(cross),
           "discretization_thresholds": th, "threshold_reproduction_on_released_test_prompts": dict(repro),
           "audit_per_fold": audit.report(), "lineage_per_fold": lin_j}
    ad = root / "derived" / "audits" / v
    ad.mkdir(parents=True, exist_ok=True)
    (ad / "M04_pertreason_audit.json").write_text(json.dumps(rep, indent=1, sort_keys=True, default=str))
    (out.parent / "items_build.json").write_text(json.dumps(
        {k: rep[k] for k in ("release", "n_index_rows", "index_sha256", "index_path", "rows_per_partition_variant",
                             "excluded", "cross_variant_field_consistency",
                             "threshold_reproduction_on_released_test_prompts")}, indent=1, sort_keys=True))
    return {k: rep[k] for k in ("n_index_rows", "rows_per_partition_variant", "excluded",
                                "cross_variant_field_consistency", "threshold_reproduction_on_released_test_prompts")}


def _write_public(root: Path, v: str, family: str, recs: list, partitions: list[str], extra: dict) -> dict:
    from .common import write_jsonl

    d = _task_dir(root, v, family)
    n, sha_pub = write_jsonl(d / "public" / "episodes.jsonl", (r.episode for r in recs))
    _, sha_meta = write_jsonl(d / "index" / "meta.jsonl", ({"episode_id": r.episode_id, **r.meta} for r in recs))
    rep = {"family": family, "split_version": v, "n_episodes": n, "partitions": partitions,
           "n_parents": len({r.episode["parent_episode_id"] for r in recs}),
           "public_sha256": sha_pub, "meta_sha256": sha_meta,
           "private_read_guard": [str(p) for p in private_roots(root)], **extra}
    (d / "public_build.json").write_text(json.dumps(rep, indent=1, sort_keys=True))
    return rep


def _public_i01(root: Path) -> dict:
    """Runs inside the guarded public process: reads only the label-free member index."""
    from collections import Counter

    from ..schemas.episode import Episode
    from ..splits.build import load_profiles
    from .interpretation import public_i01

    v = load_profiles()["split_version"]
    p = root / "derived" / "panels" / v / "I01" / "members.jsonl"
    if not p.exists():
        raise SystemExit("I01 member index missing: run `python -m perturb_eval.tasks.build i01-index` first")
    _, symbol_of = _hgnc_resolver(root)
    recs = [public_i01(json.loads(x), symbol_of) for x in p.read_text().splitlines()]
    for r in recs:
        Episode.model_validate(r.episode)
    if len({r.episode_id for r in recs}) != len(recs):
        raise SystemExit(3)
    return _write_public(root, v, "I01", recs, ["test"], {"by_kind": dict(Counter(r.meta["kind"] for r in recs))})


def _public_m04(root: Path, partitions: list[str]) -> dict:
    """Runs inside the guarded public process: reads only the allowlisted M04 index. Every episode must re-create
    its native prompt (sha in the index) from public bytes alone."""
    import hashlib
    from collections import Counter

    from ..schemas.episode import Episode
    from ..splits.build import load_profiles
    from .pertreason import native_prompt, public_m04

    v = load_profiles()["split_version"]
    p = root / "derived" / "panels" / v / "M04" / "items.jsonl"
    if not p.exists():
        raise SystemExit("M04 index missing: run `python -m perturb_eval.tasks.build m04-index` first")
    resolve, symbol_of = _hgnc_resolver(root)
    recs, bad = [], []
    with p.open() as fh:
        for line in fh:
            row = json.loads(line)
            if row["partition"] not in partitions:
                continue
            r = public_m04(row, resolve, symbol_of)
            Episode.model_validate(r.episode)
            if hashlib.sha256(native_prompt(r.episode).encode()).hexdigest() != row["prompt_sha256"]:
                bad.append(r.episode_id)
            recs.append(r)
    if bad or len({r.episode_id for r in recs}) != len(recs):
        print(f"[M04] HARD STOP: {len(bad)} episodes do not re-create their native prompt; "
              f"{len(recs) - len({r.episode_id for r in recs})} duplicate ids", file=sys.stderr)
        raise SystemExit(3)
    return _write_public(root, v, "M04", recs, partitions, {
        "by_partition_variant": dict(Counter(f"{r.meta['partition']}|{r.meta['variant']}" for r in recs)),
        "native_prompt_roundtrip": "all"})


def _worst_exposure(values: list[str]) -> str:
    """Most specific development exposure among the arms of one item (condition_exact is the most severe)."""
    from ..data.exposure import LEVEL_ORDER

    levels = [v.split(":", 1)[1] for v in values if v.startswith("development_exposed:")]
    if not levels:
        return "audited_no_known_overlap"
    return "development_exposed:" + min(levels, key=LEVEL_ORDER.index)


def _exposure_of(exp, cid: str) -> str:
    e = exp.loc[cid]
    return "audited_no_known_overlap" if e.status == "audited_no_known_overlap" else f"development_exposed:{e.level}"


def _labels_p03(root: Path, v: str, metas: dict) -> dict:
    import pandas as pd

    need: dict[tuple[str, str], set[str]] = {}
    for m in metas.values():
        need.setdefault((m["source_id"], m["store"]), set()).add(m["condition_id"])
    lab: dict[tuple[str, str, str], dict] = {}
    for (sid, stem), cids in sorted(need.items()):
        for lp in sorted((root / "derived" / "labels" / v / sid).glob(f"{stem}*.parquet")):
            # per-gene P03 labels only: program (P05), mechanism readout (M01/M02) and unverified files are not P03
            if lp.name.endswith((".programs.parquet", ".mechanism.parquet")) or ".unverified." in lp.name:
                continue
            df = pd.read_parquet(lp, filters=[("condition_id", "in", sorted(cids))])
            for row in df.to_dict("records"):
                lab[(row["profile"], row["condition_id"], row["gene"])] = row
    return lab


def _labels_p05(root: Path, v: str, metas: dict) -> dict:
    import pandas as pd

    need: dict[tuple[str, str], set[str]] = {}
    for m in metas.values():
        need.setdefault((m["source_id"], m["store"]), set()).add(m["condition_id"])
    lab: dict[tuple[str, str], dict] = {}
    for (sid, stem), cids in sorted(need.items()):
        for lp in sorted((root / "derived" / "labels" / v / sid).glob(f"{stem}*.programs.parquet")):
            df = pd.read_parquet(lp, filters=[("condition_id", "in", sorted(cids))])
            for row in df.to_dict("records"):
                lab[(row["condition_id"], row["program"])] = row
    return lab


SCORED_NODE_FAMILIES = ("P03", "P04", "P05", "P06", "P07", "P08", "P09")


def scored_nodes(meta: dict, family: str) -> list[str]:
    """Lineage nodes of the arm(s) whose outcome an episode scores (never its support arms)."""
    if family == "P06":
        return [meta["node_scored"]]
    if family == "P09":
        order = [str(float(d)) for d in sorted(float(k) for k in meta["doses"])]
        held = {str(float(d)) for d in meta["held_out_doses"]}
        return [nd for k, nd in zip(order, meta["nodes"]) if k in held]
    return [meta["node"]]


def add_train_elsewhere_strata(golds: list[dict], metas: dict[str, dict], family: str,
                               assignments: dict[str, dict[str, str]]) -> None:
    """strata ``train_in_profiles``: the split profiles in which a scored (held-out) arm is TRAIN, i.e. its measured
    outcome is public there (support exports, baselines, adapted training). ``none`` when it is held out everywhere.
    A frozen system is stateless across episodes, so this does not leak into a trial; it marks items that are not
    "experimentally unseen" release-wide, for adapted/retrieval systems and for the exposure tables."""
    for g in golds:
        nodes = scored_nodes(metas[g["episode_id"]], family)
        tp = sorted(p for p, a in assignments.items() if any(a.get(nd) == "train" for nd in nodes))
        for q in g["queries"]:
            q["strata"]["train_in_profiles"] = ";".join(tp) or "none"


def private_phase(root: Path, family: str, label_col: str | None = None, task_suffix: str = "") -> dict:
    import hashlib

    import numpy as np
    import pandas as pd

    from ..data.effects import LabelPolicy
    from ..data.outcomes import Outcomes, outcome_index
    from ..schemas.gold import Gold
    from ..splits.build import load_profiles
    from .common import TaskRecord, write_jsonl
    from .measured import gold_p03, gold_p04, gold_p04_arrays, gold_p05, p04_n_affected

    v = load_profiles()["split_version"]
    if task_suffix.startswith("-view-"):
        if family not in VIEW_FAMILIES:
            raise SystemExit(f"paired-view task sets exist for {VIEW_FAMILIES} only")
    elif task_suffix and family not in ("P01", "P02"):
        raise SystemExit("only the legacy families have a calibration task version")
    d = _task_dir(root, v + task_suffix, family)
    eps = [json.loads(x) for x in (d / "public" / "episodes.jsonl").read_text().splitlines()]
    metas = {m["episode_id"]: m for m in map(json.loads, (d / "index" / "meta.jsonl").read_text().splitlines())}
    exp = pd.read_parquet(root / "derived" / "exposure" / "conditions.parquet").set_index("condition_id")
    pol = LabelPolicy()
    golds, extra = [], {}
    if family == "P03":
        label_col = label_col or "label_e010"
        lab = _labels_p03(root, v, metas)
        for ep in eps:
            m = metas[ep["episode_id"]]
            golds.append(gold_p03(TaskRecord(family, ep, None, m), lab, pol, label_col=label_col,
                                  exposure=_exposure_of(exp, m["condition_id"])))
    elif family == "P05":
        label_col = label_col or "label_x100"
        lab = _labels_p05(root, v, metas)
        for ep in eps:
            m = metas[ep["episode_id"]]
            golds.append(gold_p05(TaskRecord(family, ep, None, m), lab, pol,
                                  exposure=_exposure_of(exp, m["condition_id"]), label_col=label_col))
    elif family == "P06":
        from .contrast_tasks import gold_p06

        label_col = label_col or "label_c015"
        lab: dict[tuple, dict] = {}
        for lp in sorted((root / "derived" / "labels" / v / "P06").glob("*.parquet")):
            for row in pd.read_parquet(lp).to_dict("records"):
                lab[(row["profile"], row["pair_id"], row["condition_supported"], row["condition_scored"],
                     row["gene"])] = row
        for ep in eps:
            m = metas[ep["episode_id"]]
            expo = _worst_exposure([_exposure_of(exp, m["condition_supported"]),
                                    _exposure_of(exp, m["condition_scored"])])
            golds.append(gold_p06(TaskRecord(family, ep, None, m), lab, pol, expo, contrast_col=label_col))
    elif family in ("P07", "P08"):
        from .combination_tasks import gold_combination

        if family == "P07":
            label_col = label_col or "label_e010"
            lab = _labels_p03(root, v, metas)
            lab = {(p, c, g_): row for (p, c, g_), row in lab.items()}
        else:
            label_col = label_col or "label_i010"
            lab = {}
            for lp in sorted((root / "derived" / "labels" / v / "P08").glob("*.parquet")):
                for row in pd.read_parquet(lp).to_dict("records"):
                    lab[(row["profile"], row["condition_ab"], row["gene"])] = row
        for ep in eps:
            m = metas[ep["episode_id"]]
            expo = _worst_exposure([_exposure_of(exp, c) for c in (m["condition_id"], m["condition_a"],
                                                                    m["condition_b"])])
            golds.append(gold_combination(TaskRecord(family, ep, None, m), lab, pol, expo, label_col))
    elif family == "P09":
        from .dose_tasks import gold_p09

        label_col = "label_e010"
        dl, sh = {}, {}
        for lp in sorted((root / "derived" / "labels" / v / "P09").glob("*.parquet")):
            if lp.name.endswith(".shapes.parquet"):
                for row in pd.read_parquet(lp).to_dict("records"):
                    sh[(row["profile"], row["compound_id"], row["context_key"], row["gene"])] = row
            else:
                for row in pd.read_parquet(lp).to_dict("records"):
                    dl[(row["profile"], row["condition_id"], row["gene"])] = row
        for ep in eps:
            m = metas[ep["episode_id"]]
            expo = _worst_exposure([_exposure_of(exp, c) for c in m["doses"].values()])
            golds.append(gold_p09(TaskRecord(family, ep, None, m), dl, sh, pol, expo))
    elif family in ("P01", "P02"):
        from ..data.exposure import load_index
        from ..data.hgnc import HGNC
        from ..data.importers.perturbqa import load_all
        from ..paths import PKG_ROOT
        from .legacy import CELL_LINE, gold_legacy

        label_col = "perturbqa_label"
        hgnc = HGNC(root / "raw" / "REF_HGNC" / "hgnc_complete_set.txt")
        idx = load_index(PKG_ROOT / "locks" / "exposure" / "inventory.v1.json", lambda s_: hgnc.resolve(s_).hgnc_id)
        by = {r.legacy_id: r for rs in load_all(root / "raw" / "D01" / "perturbqa_datasets").values() for r in rs}
        for ep in eps:
            m = metas[ep["episode_id"]]
            st = idx.condition_status("D01", f"cell_line={CELL_LINE[m['subset']]}",
                                      [m["pert_hgnc"]] if m["pert_hgnc"] else [], f"D01:{m['subset']}:{m['pert']}")
            expo = "audited_no_known_overlap" if st["status"] == "audited_no_known_overlap" else \
                f"development_exposed:{st['level']}"
            golds.append(gold_legacy(TaskRecord(family, ep, None, m), by, expo))
    elif family == "P04":
        label_col = "vector_gold"
        prof_dir = d / "private" / "profiles"
        prof_dir.mkdir(parents=True, exist_ok=True)
        cur_key, cur = None, None
        slot: list = [None] * len(eps)
        order = sorted(range(len(eps)), key=lambda i: (metas[eps[i]["episode_id"]]["source_id"],
                                                       metas[eps[i]["episode_id"]]["context_key"]))
        for i in order:  # one outcomes context resident at a time; gold keeps the public episode order
            ep = eps[i]
            m = metas[ep["episode_id"]]
            key = (m["source_id"], m["context_key"])
            if key != cur_key:
                cur_key, cur = key, Outcomes(outcome_index(root, m["source_id"])[m["context_key"]])
            arr = gold_p04_arrays(cur, m["condition_id"], sorted(set(m["target_ids"]) | set(m["readthrough_ids"])), pol)
            dest = prof_dir / f"{ep['episode_id']}.npz"
            tmp = prof_dir / f".{ep['episode_id']}.tmp.npz"
            np.savez(tmp, **arr)
            tmp.replace(dest)
            sha = hashlib.sha256(dest.read_bytes()).hexdigest()
            extra[ep["episode_id"]] = sha
            slot[i] = gold_p04(TaskRecord(family, ep, None, m), sha, pol, _exposure_of(exp, m["condition_id"]),
                               n_affected=p04_n_affected(arr))
        golds = slot
    elif family == "I01":
        from .interpretation import InventoryMismatch as _I01Mismatch
        from .interpretation import gold_i01, labels_by_key, load_groups

        label_col = "gse_annotation"
        locked = {k: x["sha256"] for k, x in _lock_entry("D01/perturbqa_datasets")["files"].items()}
        try:
            labels = labels_by_key(load_groups(root / "raw" / "D01" / "perturbqa_datasets", locked))
        except _I01Mismatch as e:
            print(f"[I01] HARD STOP: {e}", file=sys.stderr)
            raise SystemExit(3)
        import re

        leaks, derivable = [], []
        for ep in eps:
            m = metas[ep["episode_id"]]
            ann = labels[m["group_key"]]
            text, a = json.dumps(ep, ensure_ascii=False).lower(), ann.strip().lower()
            # Hard stop only on the annotation as a whole token/phrase (copied gold). A substring inside an input token
            # (annotation "EIF3" vs member symbols EIF3F/EIF3H) is derivable from the shown inputs, not leaked gold:
            # it is kept and stratified so a sensitivity analysis can drop it.
            if re.search(r"(?<![a-z0-9])" + re.escape(a) + r"(?![a-z0-9])", text):
                leaks.append(ep["episode_id"])
            g = gold_i01(TaskRecord(family, ep, None, m), ann)
            sub = a in text
            derivable += [ep["episode_id"]] if sub else []
            for q in g["queries"]:
                q["strata"]["annotation_substring_of_inputs"] = "true" if sub else "false"
            golds.append(g)
        if derivable:
            print(f"[I01] note: {len(derivable)} episode(s) whose annotation is a substring of a shown input token "
                  f"(stratum annotation_substring_of_inputs=true): {derivable[:5]}", file=sys.stderr)
        if leaks:
            print(f"[I01] HARD STOP: annotation text visible in public episodes {leaks[:5]}", file=sys.stderr)
            raise SystemExit(3)
    elif family == "M04":
        from . import pertreason as pr

        label_col = "pertreasonqa_label"
        d07 = root / "raw" / "D07" / "PertReasonQA"
        files = pr.used_files(d07)
        src: dict[tuple[str, str], tuple[str, list]] = {}
        try:
            pr.verify_locked(d07, _lock_entry("D07/PertReasonQA")["files"], [x for ps in files.values() for x in ps])
            for key in (*pr.VARIANT_DIRS, "valid"):
                for path in files[key]:
                    fold = pr.fold_of(path.name)["fold"]
                    for line in path.open():
                        rec = json.loads(line)
                        lab = rec["label"] if key != "valid" else rec["input"]["label"]
                        val = (lab, [list(t) for t in rec["output"]["triplets_ref"]])
                        k = (fold, str(rec["id"]))
                        if src.setdefault(k, val) != val:
                            raise pr.InventoryMismatch(f"label/reference paths differ across variants for {k}")
        except pr.InventoryMismatch as e:
            print(f"[M04] HARD STOP: {e}", file=sys.stderr)
            raise SystemExit(3)
        leaks = []
        for ep in eps:
            m = metas[ep["episode_id"]]
            lab, ref = src[(m["fold"], m["orig_id"])]
            ents = json.loads(next(e for e in ep["evidence"] if e["evidence_id"] == "entities")["text"]
                              [len(pr.ENTITY_PREFIX):])
            if m["variant"] == "no_path":
                blob = json.dumps(ep, ensure_ascii=False)
                if any(f"{a} {r} {b}" in blob for a, r, b in ref):
                    leaks.append(ep["episode_id"])
            expo = _worst_exposure((m.get("lineage") or {}).get("exposure", []))
            golds.append(pr.gold_m04(TaskRecord(family, ep, None, m), lab, ref, ents, expo))
        if leaks:
            print(f"[M04] HARD STOP: reference path visible in no_path episodes {leaks[:5]}", file=sys.stderr)
            raise SystemExit(3)
    else:
        raise SystemExit(f"private builder for {family} not implemented")
    if family in SCORED_NODE_FAMILIES:
        add_train_elsewhere_strata(golds, metas, family, load_assignments(root, v))
    for g in golds:
        Gold.model_validate(g)
    n, sha = write_jsonl(d / "private" / "gold.jsonl", golds)
    rep = {"family": family, "n_gold": n, "gold_sha256": sha, "label_column": label_col,
           "label_policy_sha256": pol.sha256(),
           "n_eligible_queries": sum(q["eligible"] for g in golds for q in g["queries"]),
           "n_queries": sum(len(g["queries"]) for g in golds)}
    if extra:
        rep["n_gold_profiles"] = len(extra)
    (d / "private_build.json").write_text(json.dumps(rep, indent=1, sort_keys=True))
    return rep


SYNTHETIC_COUNTS = {"dev": 150, "test": 600}  # per family (S02: multiples of 3, whole minimal-pair triples)
# Host index meta keeps stratification fields only; the generator's full meta (true circuit, effects, compatible
# models, identifiability, per-query plans) is answer-bearing and goes to private/meta.jsonl.
SYNTHETIC_INDEX_KEYS = ("family", "index", "partition", "motif", "topology_id", "core_topology_id", "composition_id",
                        "pair_id", "pair_role", "depth", "n_interventions", "distractors")


def synthetic_phase(root: Path, families: list[str], counts: dict[str, int] | None = None) -> dict:
    """S01-S03 from the versioned generator (no measured data). Public, index and private files are written in the
    same layout as the measured families; the generator is label-blind and deterministic (byte-identical rerun)."""
    from collections import Counter

    from ..schemas.gold import Gold
    from ..splits.build import load_profiles
    from ..synthetic.generate import generate
    from .common import write_jsonl

    v = load_profiles()["split_version"]
    counts = counts or SYNTHETIC_COUNTS
    out = {}
    for fam in families:
        recs = []
        for part, n in counts.items():
            recs += generate(fam, part, n)
        ids = [r.episode_id for r in recs]
        if len(set(ids)) != len(ids):
            raise SystemExit(f"{fam}: duplicate episode ids across partitions")
        for r in recs:
            Gold.model_validate(r.gold)
        d = _task_dir(root, v, fam)
        n, sha_pub = write_jsonl(d / "public" / "episodes.jsonl", (r.episode for r in recs))
        _, sha_meta = write_jsonl(d / "index" / "meta.jsonl", (
            {"episode_id": r.episode_id, **{k: r.meta[k] for k in SYNTHETIC_INDEX_KEYS if k in r.meta}}
            for r in recs))
        write_jsonl(d / "private" / "meta.jsonl", ({"episode_id": r.episode_id, **r.meta} for r in recs))
        _, sha_gold = write_jsonl(d / "private" / "gold.jsonl", (r.gold for r in recs))
        rep = {"family": fam, "split_version": v, "n_episodes": n, "counts": counts,
               "by_partition": dict(Counter(r.meta.get("partition") for r in recs)),
               "n_queries": sum(len(r.episode["queries"]) for r in recs),
               "n_eligible_queries": sum(q["eligible"] for r in recs for q in r.gold["queries"]),
               "public_sha256": sha_pub, "meta_sha256": sha_meta, "gold_sha256": sha_gold}
        (d / "public_build.json").write_text(json.dumps(rep, indent=1, sort_keys=True))
        (d / "private_build.json").write_text(json.dumps({"family": fam, "n_gold": n, "gold_sha256": sha_gold},
                                                         indent=1, sort_keys=True))
        out[fam] = rep
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=["public", "private", "legacy-index", "synthetic", "i01-index", "m04-index"])
    ap.add_argument("--root", required=True)
    ap.add_argument("--family", default="P03")
    ap.add_argument("--partition", action="append", default=None)
    ap.add_argument("--only", action="append", default=None)
    ap.add_argument("--label-column", default=None)
    ap.add_argument("--calib", action="store_true", help="legacy calibration set: TRAIN partition, own task version")
    ap.add_argument("--view", default="baseline_profile",
                    help="P03/P05 paired diagnostic view (metadata_only = DGN01), built as its own task set")
    a = ap.parse_args(argv)
    root = Path(a.root)
    if a.phase == "legacy-index":
        print(json.dumps(legacy_index(root), indent=1, sort_keys=True))
        return 0
    if a.phase in ("i01-index", "m04-index"):
        rep = i01_index(root) if a.phase == "i01-index" else m04_index(root)
        print(json.dumps(rep, indent=1, sort_keys=True, default=str))
        return 0
    if a.phase == "synthetic":
        fams = [a.family] if a.family in ("S01", "S02", "S03") else ["S01", "S02", "S03"]
        print(json.dumps(synthetic_phase(root, fams), indent=1, sort_keys=True))
        return 0
    if a.phase == "public":
        rep = public_phase(root, a.family, ["train"] if a.calib else (a.partition or ["dev", "test"]), a.only,
                           view=a.view)
    else:
        from .legacy import CALIB_TASK_SUFFIX

        rep = private_phase(root, a.family, a.label_column,
                            CALIB_TASK_SUFFIX if a.calib else view_suffix(a.view))
    print(json.dumps(rep, indent=1, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
