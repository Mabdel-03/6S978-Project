"""G9 final-grid cohorts (``configs/runs/final_g9.yaml``; DR-054): outcome-blind, exposure-filtered, frozen to files.

    perturb-eval run final-plan [--root R]

Per cohort: TEST episodes of one family (and split profile) in each listed task set are grouped into units by the
configured key; a unit keeps every shard and every paired view. Exposure (T-L10, registry
``exclude_development_exposed``) is read from gold PROVENANCE and per-query ``strata.exposure`` only, never from a
label: a unit touching a G6-pilot lineage component is always dropped; a unit with a ``development_exposed`` query is
dropped (``inventory: exclude``) or kept as the exposed stratum (``inventory: stratum``). Kept units are ordered by
sha256(salt | order_key | unit key) and each stage takes the first ``cap`` (nested stages). A second salted hash marks
``multi_draw_fraction`` of the units for draws 1-2.

Files under ``runs/_plans/<plan>/``: ``<cohort>.json`` (the record; written once, a change is a hard stop),
``<stage>.<task_set>.ids`` and ``<stage>.<task_set>.multi.ids`` (unions over the stage's cohorts, what
``run predict --episode-ids/--extra-draw-ids`` and packaging read), and ``summary.json``.
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import yaml

from ..paths import CONFIG_DIR
from .pilot import PlanChanged, _h

CONFIG = CONFIG_DIR / "runs" / "final_g9.yaml"


def load(path: Path = CONFIG) -> dict[str, Any]:
    return yaml.safe_load(Path(path).read_text())


def in_test(meta: dict[str, Any], profile: str | None, partition: str = "test") -> bool:
    """TEST under the cohort's profile. Membership families (P04/P05) carry {profile: partition}; others one
    ``partition`` (and ``profile``) per row."""
    if "membership" in meta and "partition" not in meta:
        mem = meta.get("membership") or {}
        return mem.get(profile) == partition if profile else partition in set(mem.values())
    if meta.get("partition") != partition:
        return False
    return profile is None or meta.get("profile") == profile


def unit_key(meta: dict[str, Any], fields: list[str], profile: str | None) -> str:
    return "|".join(str(profile) if f == "@profile" else str(meta.get(f)) for f in fields)


def _metas(root: Path, task_set: str, family: str) -> dict[str, dict[str, Any]]:
    p = root / "derived" / "tasks" / task_set / family / "index" / "meta.jsonl"
    with open(p) as f:
        return {m["episode_id"]: m for m in map(json.loads, f)}


def gold_exposure(root: Path, task_set: str, family: str, pilot: set[str],
                  inventory_field: str) -> dict[str, tuple[bool, bool]]:
    """episode_id -> (touches a pilot lineage component, has a query whose strata.exposure is inventory_field), for
    every episode of the family. Reads provenance and strata.exposure only."""
    out: dict[str, tuple[bool, bool]] = {}
    with open(root / "derived" / "tasks" / task_set / family / "private" / "gold.jsonl") as f:
        for line in f:
            g = json.loads(line)
            comps = set((g.get("provenance") or {}).get("lineage_component_ids") or [])
            inv = any(str((q.get("strata") or {}).get("exposure") or "none").split(":", 1)[0] == inventory_field
                      for q in g["queries"])
            out[g["episode_id"]] = (bool(comps & pilot), inv)
    return out


def select_cohort(root: Path, cid: str, spec: dict[str, Any], cfg: dict[str, Any], pilot: set[str],
                  cache: dict | None = None) -> dict[str, Any]:
    fam, prof = spec["family"], spec.get("profile")
    task_sets = list(spec["task_sets"])
    cache = cache if cache is not None else {}
    units: dict[str, dict[str, Any]] = {}
    for ts in task_sets:
        if ("meta", ts, fam) not in cache:
            cache[("meta", ts, fam)] = _metas(root, ts, fam)
            cache[("gold", ts, fam)] = gold_exposure(root, ts, fam, pilot, cfg["exposure"]["inventory_field"])
        metas, ex = cache[("meta", ts, fam)], cache[("gold", ts, fam)]
        cand = {e: m for e, m in metas.items() if in_test(m, prof, cfg["partition"])}
        missing = set(cand) - set(ex)
        if missing:
            raise ValueError(f"{ts}/{fam}: {len(missing)} test episodes have no gold row")
        for e, m in cand.items():
            u = units.setdefault(unit_key(m, spec["unit"], prof),
                                 {"eps": defaultdict(list), "pilot": False, "inventory": False})
            u["eps"][ts].append(e)
            u["pilot"] |= ex[e][0]
            u["inventory"] |= ex[e][1]
    policy = spec.get("inventory", "exclude")
    if policy not in ("exclude", "stratum"):
        raise ValueError(f"{cid}: inventory must be exclude or stratum, not {policy!r}")
    counts = {"units_test": len(units), "dropped_pilot_lineage": 0, "dropped_inventory": 0,
              "dropped_unpaired_view": 0, "inventory_stratum_units": 0}
    keep = []
    for k, u in units.items():
        if u["pilot"]:
            counts["dropped_pilot_lineage"] += 1
        elif u["inventory"] and policy == "exclude":
            counts["dropped_inventory"] += 1
        elif any(not u["eps"].get(ts) for ts in task_sets):
            counts["dropped_unpaired_view"] += 1
        else:
            counts["inventory_stratum_units"] += int(u["inventory"])
            keep.append(k)
    okey = spec.get("order_key", cid)
    order = sorted(keep, key=lambda k: _h(cfg["salt"], okey, k))
    frac = float(cfg["draws"]["multi_draw_fraction"])
    multi = {k for k in order if int(_h(cfg["salt"], "draws", okey, k)[:8], 16) / 0xFFFFFFFF < frac}
    stages: dict[str, Any] = {}
    for stage, cap in sorted((spec.get("caps") or {}).items()):
        take = order if cap is None else order[: int(cap)]
        stages[stage] = {"cap": cap, "n_units": len(take),
                         "episode_ids": {ts: sorted(e for k in take for e in units[k]["eps"][ts]) for ts in task_sets},
                         "multi_draw_episode_ids": {ts: sorted(e for k in take if k in multi
                                                               for e in units[k]["eps"][ts]) for ts in task_sets}}
    return {"cohort": cid, "family": fam, "profile": prof, "task_sets": task_sets, "unit": spec["unit"],
            "order_key": okey, "inventory": policy, "counts": counts | {"units_kept": len(keep)},
            "exposure_stratum": policy == "stratum" and counts["inventory_stratum_units"] > 0, "stages": stages}


def stage_cohorts(cfg: dict[str, Any], stage: str) -> list[str]:
    st = cfg["stages"][stage]
    if st["cohorts"] == "all":
        return sorted(c for c, s in cfg["cohorts"].items() if stage in (s.get("caps") or {}))
    return list(st["cohorts"])


def write_plan(root: Path, cfg: dict[str, Any] | None = None, config_path: Path = CONFIG) -> dict[str, Any]:
    cfg = cfg if cfg is not None else load(config_path)
    out = root / "runs" / "_plans" / cfg["plan_name"]
    out.mkdir(parents=True, exist_ok=True)
    pilot = set(json.loads((root / cfg["exposure"]["pilot_lineage"]).read_text())["components"])
    recs: dict[str, dict[str, Any]] = {}
    cache: dict = {}
    for cid in sorted(cfg["cohorts"], key=lambda c: (cfg["cohorts"][c]["family"], c)):  # one family at a time
        if cache and next(iter(cache))[2] != cfg["cohorts"][cid]["family"]:
            cache.clear()  # bound memory: a family's index and exposure map are dropped when the next family starts
        rec = select_cohort(root, cid, cfg["cohorts"][cid], cfg, pilot, cache)
        p = out / f"{cid}.json"
        blob = json.dumps(rec, indent=1, sort_keys=True)
        if p.exists() and p.read_text() != blob:
            raise PlanChanged(f"{p} exists with a different selection (task rebuild or config change)")
        if not p.exists():
            p.write_text(blob)
        recs[cid] = rec
    summary: dict[str, Any] = {"plan": cfg["plan_name"], "config_sha256": _h(json.dumps(cfg, sort_keys=True)),
                               "cohorts": {}, "stages": {}}
    for cid, rec in recs.items():
        summary["cohorts"][cid] = {"counts": rec["counts"], "exposure_stratum": rec["exposure_stratum"],
                                   **{f"{s}_units": v["n_units"] for s, v in rec["stages"].items()},
                                   **{f"{s}_episodes": sum(len(x) for x in v["episode_ids"].values())
                                      for s, v in rec["stages"].items()}}
    for stage in sorted(cfg["stages"]):
        ids: dict[str, set[str]] = defaultdict(set)
        mids: dict[str, set[str]] = defaultdict(set)
        fams: dict[str, set[str]] = defaultdict(set)
        for cid in stage_cohorts(cfg, stage):
            st = recs[cid]["stages"].get(stage)
            if st is None:
                raise ValueError(f"stage {stage} lists cohort {cid} without a cap for it")
            for ts, e in st["episode_ids"].items():
                ids[ts] |= set(e)
                fams[ts].add(recs[cid]["family"])
            for ts, e in st["multi_draw_episode_ids"].items():
                mids[ts] |= set(e)
        summary["stages"][stage] = {}
        for ts in sorted(ids):
            for name, s in ((f"{stage}.{ts}.ids", ids[ts]), (f"{stage}.{ts}.multi.ids", mids[ts])):
                blob = "\n".join(sorted(s)) + ("\n" if s else "")
                p = out / name
                if p.exists() and p.read_text() != blob:
                    raise PlanChanged(f"{p} exists with a different id set")
                if not p.exists():
                    p.write_text(blob)
            summary["stages"][stage][ts] = {"families": sorted(fams[ts]), "episodes": len(ids[ts]),
                                            "multi_draw_episodes": len(mids[ts]),
                                            "requests_per_system_all_draws": len(ids[ts]) + 2 * len(mids[ts])}
    (out / "summary.json").write_text(json.dumps(summary, indent=1, sort_keys=True))
    return summary


# ------------------------------------------------------------------------------------------------ B* comparators
def freeze_comparators(root: Path, run_id: str, report: Path, registry: Path | None = None) -> dict[str, Any]:
    """Freeze every registry ``B*_<family>_<profile>`` comparator to ``runs/<run_id>/primary/comparators.json``
    (registry ``comparator_rule``, DR-044): the dev-best baseline name, its fit-manifest sha (identical for dev and
    test fits, so the test comparator rows are checked against it) and every candidate's dev value.

    ``report``: ``summary.json`` of a FULL dev ``baselines episodes`` run (no ``--max-parents``, no explicit ids, no
    variant filter). Refused once the run directory holds anything but ``primary/`` (test predictions have begun).
    Written once; a different record later is a hard stop (``PlanChanged``)."""
    import hashlib

    from ..analysis.primary import REGISTRY, load_registry

    reg, reg_sha = load_registry(registry or REGISTRY)
    rep_p = Path(report)
    raw = rep_p.read_bytes()
    rep = json.loads(raw)
    if rep.get("partition") != "dev":
        raise ValueError(f"B* is chosen on dev only; {rep_p} is partition {rep.get('partition')!r}")
    sel = rep.get("selection") or {}
    if sel.get("max_parents") is not None or sel.get("explicit_episode_ids") is not None or sel.get("variants"):
        raise ValueError("B* needs the full dev partition: the report is a sample, an id subset or a variant subset")
    run_dir = root / "runs" / run_id
    begun = sorted(p.name for p in run_dir.iterdir() if p.name != "primary") if run_dir.is_dir() else []
    if begun:
        raise PlanChanged(f"{run_dir} already holds {begun}: comparators must be frozen before test predictions")
    chosen: dict[str, Any] = {}
    fixed: dict[str, str] = {}
    for comp in reg["comparisons"]:
        c = comp.get("comparator")
        if not c:
            continue
        if not c.startswith("B*_"):
            fixed[comp["id"]] = c
            continue
        fam, prof = c[len("B*_"):].split("_", 1)
        if (fam, prof) != (comp["family"], comp["profile"]):
            raise ValueError(f"{comp['id']}: comparator {c} names another cell than {comp['family']} {comp['profile']}")
        k = f"{fam}|{prof}"
        best = (rep.get("dev_best") or {}).get(k)
        if not best or best.get("best") is None:
            raise ValueError(f"{c}: the dev report has no selection for {k}")
        chosen[c] = {**best, "family": fam, "profile": prof,
                     "n_dev_parents": (sel.get("n_parents") or {}).get(k),
                     "n_dev_episodes": (sel.get("n_episodes") or {}).get(k),
                     "used_by": sorted({x["id"] for x in reg["comparisons"] if x.get("comparator") == c})}
    rec = {"run_id": run_id, "registry_id": reg["registry_id"], "registry_sha256": reg_sha,
           "rule": "registry comparator_rule (DR-044): highest DEV primary metric, ties -> earlier candidate",
           "source_report": str(rep_p), "source_report_sha256": hashlib.sha256(raw).hexdigest(),
           "scorer_version": rep.get("scorer_version"), "split_version": rep.get("split_version"),
           "comparators": chosen, "fixed_comparators": dict(sorted(fixed.items()))}
    out = run_dir / "primary" / "comparators.json"
    blob = json.dumps(rec, indent=1, sort_keys=True) + "\n"
    if out.exists():
        if out.read_text() != blob:
            raise PlanChanged(f"{out} exists with a different comparator record")
        return rec
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "x") as f:
        f.write(blob)
    return rec


def check_comparators(root: Path, run_id: str, test_report: dict[str, Any]) -> list[str]:
    """Differences between the frozen B* and a TEST ``baselines episodes`` report (name present, same fit sha)."""
    rec = json.loads((root / "runs" / run_id / "primary" / "comparators.json").read_text())
    probs = []
    for c, x in rec["comparators"].items():
        k = f"{x['family']}|{x['profile']}|{x['best']}"
        have = (test_report.get("fit_manifest_sha256") or {}).get(k)
        if have is None:
            probs.append(f"{c}: test report has no {k} fit")
        elif have != x.get("fit_manifest_sha256"):
            probs.append(f"{c}: test fit sha {have[:12]} != frozen {str(x.get('fit_manifest_sha256'))[:12]}")
    return probs
