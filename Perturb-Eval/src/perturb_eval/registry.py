"""Load and validate the task / source / system registries. Unresolved entries stay visibly unresolved."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from .paths import CONFIG_DIR
from .schemas.enums import Capability, ExecutionRegime, PredictionKind, TaskStatus, Track
from .schemas.episode import FAMILY_RE

ALL_FAMILIES = [f"P{i:02d}" for i in range(1, 12)] + ["I01", "I02"] + [f"M0{i}" for i in range(1, 5)] + \
               [f"S0{i}" for i in range(1, 4)]


class RegistryError(ValueError):
    pass


def _load(name: str) -> dict[str, Any]:
    return yaml.safe_load((CONFIG_DIR / name).read_text())


def load_tasks() -> dict[str, Any]:
    reg = _load("tasks.yaml")
    fams = reg["families"]
    if sorted(fams) != sorted(ALL_FAMILIES):
        raise RegistryError(f"task registry must list all 20 families; got {sorted(fams)}")
    for fid, f in fams.items():
        if not FAMILY_RE.match(fid):
            raise RegistryError(fid)
        Track(f["track"])
        st = TaskStatus(f["status"])
        for pk in f["prediction_kinds"]:
            PredictionKind(pk)
        if st in (TaskStatus.planned, TaskStatus.blocked_missing_arms, TaskStatus.blocked_missing_data,
                  TaskStatus.blocked_license) and not f.get("blocked_reason"):
            raise RegistryError(f"{fid} is {st.value} without a blocked_reason")
        if st is TaskStatus.conditional and not f.get("condition"):
            raise RegistryError(f"{fid} is conditional without a stated condition")
    for cls, caps in reg["capabilities"].items():
        for v in caps.values():
            Capability(v)
    return reg


def load_sources() -> dict[str, Any]:
    reg = _load("datasets.yaml")
    for sid, s in reg["sources"].items():
        if "unresolved" not in s:
            raise RegistryError(f"{sid} must declare `unresolved` explicitly (empty list if none)")
    return reg


def load_systems() -> dict[str, Any]:
    reg = _load("models/systems.yaml")
    for sid, s in reg["systems"].items():
        ExecutionRegime(s["regime"])
        if s.get("parent") and s["parent"] not in reg["systems"]:
            raise RegistryError(f"{sid} parent {s['parent']} not registered")
        for c in s.get("components", []) if isinstance(s.get("components"), list) else []:
            if c not in reg["systems"]:
                raise RegistryError(f"{sid} component {c} not registered")
    return reg


def unresolved_report() -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    for sid, s in load_sources()["sources"].items():
        if s["unresolved"]:
            out[f"source:{sid}"] = list(s["unresolved"])
    locks = CONFIG_DIR.parent / "locks" / "models"
    for sid, s in load_systems()["systems"].items():
        issues = []
        if str(s.get("revision", "")).upper() == "UNRESOLVED":
            issues.append("revision")
        if s.get("class") == "composite":  # no weights of its own: its manifest is its components' locks
            issues += [f"component {c} lock not yet resolved" for c in s["components"]
                       if not (locks / f"{c}.json").exists()]
        elif not (locks / f"{sid}.json").exists():
            issues.append("model lock (per-file sha256) not yet resolved")
        if issues:
            out[f"system:{sid}"] = issues
    return out
