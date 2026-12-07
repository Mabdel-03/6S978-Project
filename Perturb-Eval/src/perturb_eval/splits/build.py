"""Build every configured split profile on the real measured conditions (G3; spec §8; T-L01, T-L03).

Units are measured conditions: one per (source file, context, canonical intervention) with at least one
QC-passing arm. They are read from the G2 construct tables only (no outcome is opened). Every profile is audited:
T-L01 (hard lineage components never straddle partitions) for all, plus target-component disjointness for the
target-grouped profiles (G02, G03, G05). Outputs: ``$PE/derived/splits/<version>/<profile>.json`` and an index
with digests.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import yaml

from ..data.lineage import LineageGraph
from ..data.lineage_build import cond_node
from ..paths import CONFIG_DIR
from .assign import (SplitResult, Unit, audit, audit_targets, combination_strata, coverage, crossed, dose_fold,
                     grouped_hash, leave_group_out)


def load_profiles() -> dict[str, Any]:
    return yaml.safe_load((CONFIG_DIR / "splits" / "profiles.yaml").read_text())


def _ctx_field(context_key: str, name: str) -> str | None:
    for part in context_key.split("|"):
        k, _, v = part.partition("=")
        if k == name:
            return v
    return None


def units_from_tables(tables: dict[tuple[str, str], Any], study_of: dict[str, str]) -> list[Unit]:
    units: dict[str, Unit] = {}
    for (sid, stem), df in sorted(tables.items()):
        tr = df[(~df.is_control) & df.qc_pass & df.intervention_key.notna()]
        for r in tr.itertuples(index=False):
            node = cond_node(sid, stem, r.intervention_key, r.context_key)
            if node in units:
                continue
            kinds = sorted({c.split(":", 1)[0] for c in r.intervention_key.split("+")})
            modality = kinds[0] if len(kinds) == 1 else "mixed"
            chem = modality == "chemical"
            dose = None
            if chem:
                dv = float(r.dose_value)
                dose = f"{dv:g}{r.dose_unit}"
            targets = (r.compound_id,) if chem else tuple(sorted(str(r.hgnc_id).split("+")))
            units[node] = Unit(node=node, source_id=sid, targets=targets, modality=modality,
                               cell_line=_ctx_field(r.context_key, "cell_line"), study=study_of.get(sid),
                               dose=dose, compound=r.compound_id if chem else None)
    return [units[k] for k in sorted(units)]


def _combination(prof: dict[str, Any], units: list[Unit], material: LineageGraph, fractions, harden) -> SplitResult:
    pool = [u for u in units if u.source_id in set(prof["sources"])]
    singles = [u for u in pool if u.order == 1]
    combos = [u for u in pool if u.order >= 2]
    s = grouped_hash("G06", singles, material, salt=prof["singles_salt"], fractions=fractions, by_target=True,
                     harden_soft=harden)
    c = grouped_hash("G06", combos, material, salt=prof["combos_salt"], fractions=fractions, by_combination=True,
                     harden_soft=harden)
    res = SplitResult("G06", {**s.assignment, **c.assignment}, {**s.groups, **c.groups}, {**s.group_of, **c.group_of},
                      {"kind": "combination", "singles": s.meta, "combos": c.meta})
    seen = {t for u in singles if res.assignment[u.node] == "train" for t in u.targets}
    all_single_targets = {t for u in pool for t in u.targets}
    strata = combination_strata(res, pool, all_single_targets - seen)
    res.meta["test_combination_strata"] = dict(sorted(__import__("collections").Counter(strata.values()).items()))
    res.meta["strata"] = strata
    return res


def build_all(units: list[Unit], material: LineageGraph, targets: LineageGraph | None,
              family_of: dict[str, list[str]] | None, cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    cfg = cfg or load_profiles()
    fr = cfg["fractions"]
    harden = set(cfg.get("harden_soft", []))
    out: dict[str, Any] = {}
    done: dict[str, SplitResult] = {}
    for pid, prof in cfg["profiles"].items():
        kind = prof["kind"]
        tid = targets if prof.get("use_target_identity") else None
        if kind == "unavailable":
            out[pid] = {"profile": pid, "status": "unavailable", "reason": prof["reason"]}
            continue
        if kind == "grouped_hash":
            fam = family_of if prof.get("family") else None
            res = grouped_hash(pid, units, material, salt=prof["salt"], fractions=fr,
                               by_target=bool(prof.get("by_target")), target_identity=tid, family_of=fam,
                               harden_soft=harden, max_group_frac=prof.get("max_group_frac"))
        elif kind == "leave_group_out":
            res = leave_group_out(pid, units, material, axis=prof["axis"], held_out=prof["held_out"],
                                  salt=prof["salt"], fractions=fr, target_identity=targets,
                                  restrict_sources=prof.get("restrict_sources"))
            res.meta["control_access"] = prof.get("control_access", "control_conditioned")
            if prof.get("interpretation"):
                res.meta["interpretation"] = prof["interpretation"]
        elif kind == "crossed":
            res = crossed(pid, done[prof["target_profile"]], done[prof["context_profile"]])
        elif kind == "combination":
            res = _combination(prof, units, material, fr, harden)
        elif kind == "dose_fold":
            pool = [u for u in units if u.source_id in set(prof["sources"])]
            res = dose_fold(pid, pool, test_doses=prof["test_doses"], fold=prof["fold"])
        else:
            raise ValueError(f"{pid}: unknown split kind {kind}")
        done[pid] = res
        aud = {"T-L01_lineage_violations": audit(res, material, harden_soft=harden)}
        if prof.get("by_target") or kind == "crossed":
            aud["target_component_leaks"] = audit_targets(res, units, targets)
        cov = coverage(res, [u for u in units if u.node in res.assignment])
        out[pid] = {"profile": pid, "name": prof["name"], "status": "built", "meta": res.meta, "digest": res.digest(),
                    "counts": res.counts(), "coverage": cov, "audits": aud,
                    "passes_audits": all(not v for v in aud.values()), "assignment": dict(sorted(res.assignment.items()))}
    return out


def write(out: dict[str, Any], dest: Path, units: list[Unit], version: str) -> dict[str, Any]:
    d = dest / version
    d.mkdir(parents=True, exist_ok=True)
    index = {"version": version, "n_units": len(units),
             "units_sha256": hashlib.sha256(json.dumps([u.__dict__ for u in units], sort_keys=True).encode()).hexdigest(),
             "profiles": {}}
    (d / "units.json").write_text(json.dumps([u.__dict__ for u in units], indent=0, sort_keys=True))
    for pid, rec in out.items():
        text = json.dumps(rec, indent=1, sort_keys=True, default=list)
        (d / f"{pid}.json").write_text(text)
        index["profiles"][pid] = {"status": rec["status"], "digest": rec.get("digest"), "counts": rec.get("counts"),
                                  "passes_audits": rec.get("passes_audits"),
                                  "file_sha256": hashlib.sha256(text.encode()).hexdigest()}
    (d / "index.json").write_text(json.dumps(index, indent=1, sort_keys=True))
    return index
