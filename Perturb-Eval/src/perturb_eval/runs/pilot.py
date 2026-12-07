"""G6 dev-pilot selection (``configs/runs/pilot_g6.yaml``): outcome-blind, paired across views, frozen to files.

Per family: dev episodes are grouped into units by the configured pairing key (meta fields, or the public episode's
``parent_episode_id``); units are ordered by sha256(salt | family | key) and the first ``n_units`` are taken with every
episode of each unit. A second salted hash marks ``multi_draw_fraction`` of the selected units for draws 0-2.
Only meta/index fields and public episodes are read (never labels or gold). The plan is written once per family under
``runs/_plans/<plan>/``; an existing family file that would change is a hard stop (a pilot selection never moves).

Families listed in ``never_test_families`` (the measured families) admit only episodes whose condition is assigned to
TEST in no built split profile: a condition's partition differs by profile, and a dev pilot must never show us model
behaviour on a condition some profile will test. Episodes whose meta carries ``membership`` {profile: partition}
(P04, P05) are in the pilot partition when any profile puts them there.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import yaml

from ..paths import CONFIG_DIR


class PlanChanged(RuntimeError):
    pass


def _h(*parts: str) -> str:
    return hashlib.sha256("|".join(parts).encode()).hexdigest()


def load(name: str = "pilot_g6") -> dict[str, Any]:
    return yaml.safe_load((CONFIG_DIR / "runs" / f"{name}.yaml").read_text())


def test_nodes(root: Path, version: str) -> set[str]:
    """Every node assigned to TEST by some built split profile (split membership is run metadata, not a label)."""
    out: set[str] = set()
    for p in sorted((root / "derived" / "splits" / version).glob("G*.json")):
        rec = json.loads(p.read_text())
        if rec.get("status") == "built":
            out |= {n for n, part in rec["assignment"].items() if part == "test"}
    return out


def _in_partition(m: dict[str, Any], part: str) -> bool:
    if "membership" in m and "partition" not in m:
        return part in set((m.get("membership") or {}).values())
    return m.get("partition") == part


def _tested_anywhere(m: dict[str, Any], tested: set[str]) -> bool:
    return m.get("node") in tested or "test" in set((m.get("membership") or {}).values())


def select_family(task_root: Path, fam: str, spec: dict[str, Any], cfg: dict[str, Any],
                  tested: set[str] | None = None) -> dict[str, Any] | None:
    d = task_root / fam
    if not (d / "index" / "meta.jsonl").exists():
        return None
    metas = {m["episode_id"]: m for m in map(json.loads, (d / "index" / "meta.jsonl").read_text().splitlines())}
    parent: dict[str, str] = {}
    if "parent_episode_id" in spec["pair_key"]:
        with open(d / "public" / "episodes.jsonl") as f:
            for line in f:
                e = json.loads(line)
                parent[e["episode_id"]] = e["parent_episode_id"]
    never_test = fam in set(cfg.get("never_test_families") or [])
    if never_test and tested is None:
        raise ValueError(f"{fam}: never-test selection needs the split test-node set")
    units: dict[str, list[str]] = {}
    excluded = 0
    for eid, m in metas.items():
        if not _in_partition(m, cfg["partition"]):
            continue
        if never_test and _tested_anywhere(m, tested):
            excluded += 1
            continue
        key = "|".join(str(parent.get(eid) if k == "parent_episode_id" else m.get(k)) for k in spec["pair_key"])
        units.setdefault(key, []).append(eid)
    order = sorted(units, key=lambda k: _h(cfg["salt"], fam, k))[: int(spec["n_units"])]
    frac = float(cfg["draws"]["multi_draw_fraction"])
    multi = sorted(k for k in order if int(_h(cfg["salt"], "draws", fam, k)[:8], 16) / 0xFFFFFFFF < frac)
    eps = sorted(e for k in order for e in units[k])
    multi_eps = sorted(e for k in multi for e in units[k])
    out_extra = {"never_test": True, "n_episodes_excluded_test_elsewhere": excluded} if never_test else {}
    return {**out_extra, "family": fam, "n_units_available": len(units), "n_units": len(order), "n_episodes": len(eps),
            "episode_ids": eps, "multi_draw_episode_ids": multi_eps,
            "views": sorted({str(metas[e].get("view")) for e in eps})}


def write_plan(root: Path, name: str = "pilot_g6", version: str = "v0.1.0") -> dict[str, Any]:
    cfg = load(name)
    out = root / "runs" / "_plans" / name
    out.mkdir(parents=True, exist_ok=True)
    summary: dict[str, Any] = {"config_sha256": _h(json.dumps(cfg, sort_keys=True)), "families": {}, "skipped": {}}
    tested = test_nodes(root, version) if cfg.get("never_test_families") else None
    for fam, spec in cfg["families"].items():
        sel = select_family(root / "derived" / "tasks" / version, fam, spec, cfg, tested)
        if sel is None:
            summary["skipped"][fam] = "not built"
            continue
        p = out / f"{fam}.json"
        blob = json.dumps(sel, indent=1, sort_keys=True)
        if p.exists() and p.read_text() != blob:
            raise PlanChanged(f"{p} exists with a different selection (task rebuild or config change)")
        if not p.exists():
            p.write_text(blob)
        (out / f"{fam}.ids").write_text("\n".join(sel["episode_ids"]) + "\n")
        (out / f"{fam}.multi.ids").write_text("\n".join(sel["multi_draw_episode_ids"]) + ("\n" if sel[
            "multi_draw_episode_ids"] else ""))
        summary["families"][fam] = {k: sel[k] for k in ("n_units_available", "n_units", "n_episodes", "views")} | {
            "n_multi_draw_episodes": len(sel["multi_draw_episode_ids"])}
    summary["excluded"] = cfg.get("excluded", {})
    (out / "summary.json").write_text(json.dumps(summary, indent=1, sort_keys=True))
    return summary


def exposed_lineage(root: Path, name: str = "pilot_g6", version: str = "v0.1.0") -> dict[str, Any]:
    """Every lineage component the frozen pilot showed to any model (G6 dev pilot; T-L10). A pilot unit is DEV under
    the profile it was selected from but may be TEST under another profile, so every component listed here is
    development-exposed and is excluded from every G9 final-test cohort (configs/runs/pilot_g6.yaml).
    Reads private gold provenance (``lineage_component_ids``) for exposure accounting only; nothing reaches a model."""
    plan_dir = root / "runs" / "_plans" / name
    by_family: dict[str, list[str]] = {}
    for p in sorted(plan_dir.glob("*.json")):
        if p.name == "summary.json":
            continue
        sel = json.loads(p.read_text())
        fam, ids = sel["family"], set(sel["episode_ids"])
        comps: set[str] = set()
        with open(root / "derived" / "tasks" / version / fam / "private" / "gold.jsonl") as f:
            for line in f:
                if not any(i in line[:200] for i in ids) and '"episode_id"' in line[:200]:
                    continue  # cheap pre-filter; the id check below is authoritative
                g = json.loads(line)
                if g["episode_id"] in ids:
                    comps.update((g.get("provenance") or {}).get("lineage_component_ids") or [])
        by_family[fam] = sorted(comps)
    allc = sorted({c for v in by_family.values() for c in v})
    return {"plan": name, "task_set": version, "n_components": len(allc),
            "by_family": {k: len(v) for k, v in sorted(by_family.items())},
            "components_sha256": _h(*allc) if allc else None, "components": allc}


def cohort_exclusions(gold_rows: list[dict[str, Any]], exposed: set[str]) -> list[str]:
    """Episode ids whose lineage touches any pilot-exposed component (removed from a G9 final-test cohort)."""
    return sorted(g["episode_id"] for g in gold_rows
                  if exposed & set((g.get("provenance") or {}).get("lineage_component_ids") or []))
