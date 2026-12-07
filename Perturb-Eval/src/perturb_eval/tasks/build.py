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
    return [d / "outcomes", d / "labels", d / "gold", d / "repro", d / "baselines", root / "releases",
            root / "raw" / "D01" / "perturbqa_datasets"]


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
    from .legacy import LEGACY_STORE, dev_shard_plan, legacy_episode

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
    recs = []
    for sub, g in df[df.kind == kind].groupby("subset", sort=True):
        rows = [Row(x.subset, x.kind, x.pert, x.gene, "?", x.split, int(x.line)) for x in g.itertuples(index=False)]
        by = {r.legacy_id: r for r in rows}
        plans = {"test": shard_plan(rows), "dev": dev_shard_plan(rows, sub)}
        asset = by_store.get(LEGACY_STORE[sub])
        for part in partitions:
            for sh in plans.get(part, []):
                for view in ("metadata_only", "baseline_profile"):
                    recs.append(legacy_episode(sh, by, part, view, resolve, sym, asset))
    d = _task_dir(root, v, family)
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


def public_phase(root: Path, family: str, partitions: list[str], only: list[str] | None) -> dict:
    from ..access import forbid_private_reads

    forbid_private_reads(private_roots(root))  # installed before any data module is imported
    import pandas as pd

    from ..data.build import file_specs, store_path
    from ..data.hgnc import HGNC
    from ..data.labels import parents_of
    from ..splits.build import load_profiles
    from .common import write_jsonl
    from .measured import public_p03, public_p04, public_p05

    if family not in ("P01", "P02", "P03", "P04", "P05", "P06", "P07", "P08", "P09"):
        raise SystemExit(f"public builder for {family} not implemented in this driver")
    if family in ("P01", "P02"):
        return _public_legacy(root, family, partitions)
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
                recs += public_p03(sid, stem, pd.read_parquet(pp), cons, aof, sym, partitions=partitions)
            continue
        par = parents_of(cons, sid, stem)
        if family == "P04":
            recs += public_p04(sid, stem, par, cons, assign, aof, sym, partitions=partitions)
        else:
            have = {c for (s, t, c) in progs if (s, t) == (sid, stem)}
            par = par[par.context_key.isin(have)]
            recs += public_p05(sid, stem, par, assign, aof, lambda c, s=sid, t=stem: progs[(s, t, c)], sym,
                               partitions=partitions)
    d = _task_dir(root, v, family)
    n, sha_pub = write_jsonl(d / "public" / "episodes.jsonl", (r.episode for r in recs))
    _, sha_meta = write_jsonl(d / "index" / "meta.jsonl", ({"episode_id": r.episode_id, **r.meta} for r in recs))
    rep = {"family": family, "split_version": v, "n_episodes": n, "partitions": partitions,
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

    v = load_profiles()["split_version"]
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
                            lambda prof, cid: sup.get((prof, cid)), partitions=partitions)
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
            if lp.name.endswith(".programs.parquet"):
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


def private_phase(root: Path, family: str, label_col: str | None = None) -> dict:
    import hashlib

    import numpy as np
    import pandas as pd

    from ..data.effects import LabelPolicy
    from ..data.outcomes import Outcomes, outcome_index
    from ..schemas.gold import Gold
    from ..splits.build import load_profiles
    from .common import TaskRecord, write_jsonl
    from .measured import gold_p03, gold_p04, gold_p04_arrays, gold_p05

    v = load_profiles()["split_version"]
    d = _task_dir(root, v, family)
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
            arr = gold_p04_arrays(cur, m["condition_id"], m["target_ids"], pol)
            dest = prof_dir / f"{ep['episode_id']}.npz"
            tmp = prof_dir / f".{ep['episode_id']}.tmp.npz"
            np.savez(tmp, **arr)
            tmp.replace(dest)
            sha = hashlib.sha256(dest.read_bytes()).hexdigest()
            extra[ep["episode_id"]] = sha
            slot[i] = gold_p04(TaskRecord(family, ep, None, m), sha, pol, _exposure_of(exp, m["condition_id"]))
        golds = slot
    else:
        raise SystemExit(f"private builder for {family} not implemented")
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


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=["public", "private", "legacy-index"])
    ap.add_argument("--root", required=True)
    ap.add_argument("--family", default="P03")
    ap.add_argument("--partition", action="append", default=None)
    ap.add_argument("--only", action="append", default=None)
    ap.add_argument("--label-column", default=None)
    a = ap.parse_args(argv)
    root = Path(a.root)
    if a.phase == "legacy-index":
        print(json.dumps(legacy_index(root), indent=1, sort_keys=True))
        return 0
    if a.phase == "public":
        rep = public_phase(root, a.family, a.partition or ["dev", "test"], a.only)
    else:
        rep = private_phase(root, a.family, a.label_column)
    print(json.dumps(rep, indent=1, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
