"""Export JSON Schemas; refuse undocumented breaking changes (spec §20.1 `schemas export`)."""

from __future__ import annotations

import json
from pathlib import Path

from pydantic import TypeAdapter

from .judge import InterpretationVerdict, ReferenceReview
from . import (
    Condition, Episode, ExecutionEnvelope, Gold, JudgeVerdict, ModelManifest, ResultRow, RunConfig,
    ServiceRequest, ServiceResponse, SourceLock, Submission,
)

SCHEMAS = {
    "source": SourceLock,
    "condition": Condition,
    "episode": Episode,
    "gold": Gold,
    "submission": Submission,
    "execution": ExecutionEnvelope,
    "service_request": ServiceRequest,
    "service_response": ServiceResponse,
    "model": ModelManifest,
    "run": RunConfig,
    "result": ResultRow,
    "judge_verdict": JudgeVerdict,
    "interpretation_verdict": InterpretationVerdict,
    "reference_review": ReferenceReview,
}


def build_all() -> dict[str, dict]:
    out = {}
    for name, model in SCHEMAS.items():
        out[name] = TypeAdapter(model).json_schema(mode="validation")
    return out


def _breaking(old: dict, new: dict, path: str = "") -> list[str]:
    """Conservative breaking-change detector: removed properties, newly required fields, removed enum values."""
    issues: list[str] = []
    if not isinstance(old, dict) or not isinstance(new, dict):
        return issues
    op, np_ = old.get("properties", {}), new.get("properties", {})
    for k in op:
        if k not in np_:
            issues.append(f"{path}/{k}: property removed")
    newly_req = set(new.get("required", [])) - set(old.get("required", []))
    for k in sorted(newly_req):
        issues.append(f"{path}/{k}: newly required")
    if "enum" in old and "enum" in new:
        for v in old["enum"]:
            if v not in new["enum"]:
                issues.append(f"{path}: enum value {v!r} removed")
    for key in ("properties", "$defs"):
        for k, sub in old.get(key, {}).items():
            if k in new.get(key, {}):
                issues.extend(_breaking(sub, new[key][k], f"{path}/{key}/{k}"))
    return issues


def export(outdir: Path, allow_breaking: bool = False) -> dict[str, str]:
    outdir.mkdir(parents=True, exist_ok=True)
    written = {}
    problems: list[str] = []
    for name, schema in build_all().items():
        p = outdir / f"{name}.schema.json"
        text = json.dumps(schema, indent=2, sort_keys=True) + "\n"
        if p.exists() and not allow_breaking:
            old = json.loads(p.read_text())
            problems += [f"{name}: {i}" for i in _breaking(old, schema)]
        written[name] = text
    if problems:
        raise RuntimeError("undocumented breaking schema changes:\n" + "\n".join(problems))
    for name, text in written.items():
        (outdir / f"{name}.schema.json").write_text(text)
    return {k: str(outdir / f"{k}.schema.json") for k in written}
