"""RegMech run planner (spec 14, REQ-HARBOR-006/007): plan YAML -> Harbor job specs rendered by `dnaharness.jobs`,
an expected ledger (one row per task x agent entry, including declared-unsupported cells) and allocations.sh.

    python -m dnaharness.bm.regmech.cli jobs render --plan configs/regmech/plans/smoke_cpu.yaml

Rules: the plan names `purpose` and a published release `<family>/<release>`; eval plans require a frozen release.
Attempts are separate agent entries (attempt_index k, label ...:a<k>); every rendered job has n_attempts 1 and
retry.max_retries 0, and allocations export DNAH_RESUME_FILTER="" (Harbor's in-job retry deletes the failed trial
directory; infra retries go through `regmech retry --infra-only`, which archives first). Ledgers live under
$R/regmech/runs/<run_id>/, never inside Harbor job dirs.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import yaml

from dnaharness import config

from .contracts import ContractError

REPO = Path(__file__).resolve().parents[4]
CAPS = REPO / "configs" / "regmech" / "models.yaml"
PLUMBING_ARMS = {"oracle", "nop", "regmech_probe"}


def runs_root() -> Path:
    return Path(config.path("root")) / "regmech" / "runs"


def load_caps(path: Optional[Path] = None) -> dict:
    return yaml.safe_load(Path(path or CAPS).read_text())


def supported(model: Optional[str], cond: dict, caps: dict) -> Tuple[bool, Optional[str]]:
    if model is None:                                 # plumbing arms run everywhere
        return True, None
    mc = caps["models"].get(model)
    if mc is None:
        return False, "model_not_in_capability_registry"
    if mc.get("unsupported_reason"):                  # declared unsupported as a whole (e.g. chatnt)
        return False, mc["unsupported_reason"]
    facts = {"native_dna": mc.get("native_dna", False), "representation": cond["representation"],
             "track": cond["track"], "answer_protocol": cond["answer_protocol"]}
    for rule in caps.get("unsupported_rules", []):
        if all(facts.get(k) == v for k, v in rule["when"].items()):
            return False, rule["reason"]
    if mc.get("conditions_only") and cond["condition_id"] not in mc["conditions_only"]:
        return False, "declared_conditions_only"
    if mc.get("tracks_only") and cond["track"] not in mc["tracks_only"]:
        return False, "declared_tracks_only"
    return True, None


def _release(plan: dict) -> Tuple[Path, dict, List[dict]]:
    family, rel = plan["release"].split("/")
    root = Path(config.path("datasets")) / family / rel
    man = json.loads((root / "release_manifest.json").read_text())
    if plan["purpose"] == "eval" and not man.get("frozen"):
        raise ContractError("eval plans need a frozen release (regmech freeze)")
    if plan["purpose"] != man["purpose"]:
        raise ContractError(f"plan purpose {plan['purpose']} != release purpose {man['purpose']}")
    rows = [json.loads(x) for x in (root / "_meta" / "index.jsonl").read_text().splitlines()]
    return root, man, rows


def plan_hash(plan: dict) -> str:
    return hashlib.sha256(json.dumps(plan, sort_keys=True).encode()).hexdigest()


def per_model(plan: dict, key: str, model: Optional[str], default):
    """A plan knob given either as a scalar or as {model: value, default: value} (chunk sizes and concurrency differ
    between a 1.7B and a TP2 32B model, so one chunk size cannot fit every allocation's time limit)."""
    v = plan.get(key, default)
    if isinstance(v, dict):
        return v.get(model, v.get("default", default))
    return v


def render_plan(plan_path: str, run_id: Optional[str] = None, jobs_dir: Optional[Path] = None) -> dict:
    from dnaharness import jobs as J
    from .episodes import load_conditions
    plan = yaml.safe_load(Path(plan_path).read_text())
    for k in ("name", "purpose", "release", "cells"):
        if k not in plan:
            raise ContractError(f"plan lacks {k}")
    root, man, rows = _release(plan)
    conds_all = load_conditions()
    cond_ids = sorted(man["conditions"]) if plan.get("conditions", "all") == "all" else list(plan["conditions"])
    caps = load_caps()
    run_id = run_id or f"{plan['name']}-{plan_hash(plan)[:8]}"
    rdir = runs_root() / run_id
    rdir.mkdir(parents=True, exist_ok=True)
    (rdir / "specs").mkdir(exist_ok=True)
    jdir = Path(jobs_dir) if jobs_dir else Path(config.path("jobs")) / "regmech" / run_id
    attempts = int(plan.get("attempts", 1))
    policy = plan.get("policy")
    # agent entries grouped by serving model (one serve block per job)
    groups: Dict[str, List[dict]] = {}
    for cell in plan["cells"]:
        arm, model = cell["arm"], cell.get("model")
        n_att = 1 if arm in PLUMBING_ARMS else int(cell.get("attempts", attempts))
        for k in range(n_att):
            kw = dict(cell.get("kwargs", {}))
            label = f"{arm}:{model or '-'}:a{k}"
            if arm == "regmech_direct":
                kw.update({"attempt_index": k, "label": label, "policy": cell.get("policy", policy),
                           "capability_id": f"{model}@{plan['release']}"})
            entry = {"arm": arm, "label": label, "attempt_index": k, "kwargs": kw,
                     "model": model if arm not in ("oracle", "nop") else None}
            gkey = "plumbing" if arm in ("oracle", "nop", "regmech_probe") else model
            groups.setdefault(gkey, []).append(entry)
    ledger, specs, alloc = [], [], ["#!/bin/bash", f"# allocations for run {run_id} (plan {plan_path})", "set -euo pipefail",
                                    f'cd "{REPO}"',
                                    'export DNAH_RESUME_FILTER=""']
    by_cond: Dict[str, List[dict]] = {}
    for r in rows:
        by_cond.setdefault(r["condition"], []).append(r)
    for gkey, entries in sorted(groups.items()):
        model = None if gkey == "plumbing" else gkey
        max_tasks = int(per_model(plan, "max_tasks_per_job", model, 4000))
        execution = (plan.get("execution_override") or {}).get(model) or (caps["models"].get(model) or {}).get("execution")
        if model is not None and execution in ("batch", "control"):
            _plan_batch(plan, run_id, model, entries, cond_ids, conds_all, caps, by_cond, ledger, specs, alloc,
                        control=execution == "control")
            continue
        ok_conds = []
        for cid in cond_ids:
            ok, why = supported(model, {**conds_all[cid], "condition_id": cid}, caps)
            for e in entries:
                for r in by_cond.get(cid, []):
                    if not ok:
                        ledger.append(_ledger_row(run_id, None, e, r, expected=False, reason=why))
            if ok and by_cond.get(cid):
                ok_conds.append(cid)
        if not ok_conds:
            continue
        n_tasks = sum(len(by_cond[c]) for c in ok_conds)
        n_chunks = max(1, math.ceil(n_tasks * len(entries) / max_tasks))
        cells = [{"arm": e["arm"], "model": e["model"] or "none", "kwargs": e["kwargs"]} for e in entries]
        spec = {"name": f"{run_id}-{gkey}".replace("/", "_"), "purpose": plan["purpose"],
                "serve": {"models": [] if model is None or model.startswith("mock-") else [model],
                          "policy": plan.get("serve_policy", "sampled"),
                          **({"gpus": plan.get("gpus", {}).get(model, 1)} if model else {})},
                "datasets": [f"{plan['release']}/{c}" for c in ok_conds], "n_attempts": 1, "max_retries": 0,
                "n_concurrent_trials": int(per_model(plan, "n_concurrent_trials", model, 16)),
                "timeout_multiplier": float(plan.get("timeout_multiplier", 1.0)), "cells": cells}
        sp = rdir / "specs" / f"{spec['name']}.yaml"
        sp.write_text(yaml.safe_dump(spec, sort_keys=False))
        for i in range(n_chunks):
            chunk = f"{i}/{n_chunks}" if n_chunks > 1 else None
            out = J.render(str(sp), chunk, str(jdir))
            hc = yaml.safe_load((out / "harbor_config.yaml").read_text())
            if hc["retry"]["max_retries"] != 0 or hc["n_attempts"] != 1:
                raise ContractError("rendered job must have max_retries 0 and n_attempts 1")
            chunk_names = None
            if chunk:
                chunk_names = {n for d in hc["datasets"] for n in d.get("task_names", [])}
            for e in entries:
                for cid in ok_conds:
                    for r in by_cond[cid]:
                        if chunk_names is None or r["task_name"] in chunk_names:
                            ledger.append(_ledger_row(run_id, out.name, e, r, expected=True))
            specs.append({"job": out.name, "job_dir": str(out), "model": model, "chunk": chunk,
                          "conditions": ok_conds, "n_entries": len(entries)})
            alloc.append(_alloc_line(plan, model, out))
    with open(rdir / "expected_ledger.jsonl", "w") as fh:
        for row in sorted(ledger, key=lambda r: (r["job"] or "", r["label"], r["task_name"])):
            fh.write(json.dumps(row, sort_keys=True) + "\n")
    (rdir / "allocations.sh").write_text("\n".join(alloc) + "\n")
    (rdir / "allocations.sh").chmod(0o755)
    (rdir / "plan.yaml").write_text(Path(plan_path).read_text())
    manifest = {"schema_version": "regmech.run.v1", "run_id": run_id, "plan_sha256": plan_hash(plan),
                "release": plan["release"], "release_merkle_sha256": man["merkle_sha256"], "purpose": plan["purpose"],
                "jobs": specs, "n_expected": sum(1 for r in ledger if r["expected"]),
                "n_unsupported": sum(1 for r in ledger if not r["expected"]), "jobs_dir": str(jdir)}
    (rdir / "run_manifest.json").write_text(json.dumps(manifest, indent=1, sort_keys=True))
    return manifest


def _plan_batch(plan, run_id, model, entries, cond_ids, conds_all, caps, by_cond, ledger, specs, alloc,
                control: bool = False) -> None:
    """Batch models (capability execution: batch): ledger rows with job = batch:<model>, one allocation per label
    (attempt) running bm.regmech.batch in slurm/regmech_batch.sbatch. Control systems (execution: control) use the
    same answer shards; ONE CPU allocation per run writes them all (bm.regmech.controls)."""
    job = f"batch:{model}"
    ok_conds = []
    for cid in cond_ids:
        ok, why = supported(model, {**conds_all[cid], "condition_id": cid}, caps)
        for e in entries:
            for r in by_cond.get(cid, []):
                ledger.append(_ledger_row(run_id, job if ok else None, e, r, expected=ok,
                                          reason=None if ok else why))
        if ok and by_cond.get(cid):
            ok_conds.append(cid)
    if not ok_conds:
        return
    specs.append({"job": job, "job_dir": None, "model": model, "chunk": None, "conditions": ok_conds,
                  "n_entries": len(entries), "execution": "batch"})
    if control:
        if not any("dnaharness.bm.regmech.controls" in a for a in alloc):
            part = plan.get("partition", {}).get(model, "ou_bcs_normal,mit_normal")
            alloc.append(f"sbatch -p {part} -J regmech-controls{_time_opt(plan, model)} "
                         f"--export=ALL,MOD=dnaharness.bm.regmech.controls,ARGS=\"--run {run_id}\" "
                         f"slurm/bm/bm_cpu_py.sbatch")
        return
    gres = plan.get("gres", {}).get(model, "gpu:l40s:1")
    part = plan.get("partition", {}).get(model, "mit_normal_gpu")
    for e in entries:
        alloc.append(f"sbatch -p {part} --gres={gres}{_time_opt(plan, model)} --export=ALL slurm/regmech_batch.sbatch "
                     f"{run_id} '{e['label']}'")


def _ledger_row(run_id, job, e, r, expected: bool, reason: Optional[str] = None) -> dict:
    return {"run_id": run_id, "job": job, "label": e["label"], "arm": e["arm"], "model": e["model"],
            "attempt_index": e["attempt_index"], "condition": r["condition"], "task_name": r["task_name"],
            "episode_id": r["episode_id"], "track": r["track"], "expected": expected, "unsupported_reason": reason}


def _time_opt(plan: dict, model: Optional[str]) -> str:
    t = (plan.get("time") or {}).get(model)
    return f" -t {t}" if t else ""


def _alloc_line(plan: dict, model: Optional[str], out: Path) -> str:
    if model is None or model.startswith("mock-"):
        mock = "REGMECH_MOCK_GATEWAY=1 " if model and model.startswith("mock-") else ""
        return f"{mock}sbatch --export=ALL slurm/regmech_cpu_harbor.sbatch {out}"
    gres = plan.get("gres", {}).get(model, "gpu:l40s:1")
    part = plan.get("partition", {}).get(model, "mit_normal_gpu")
    return f"sbatch -p {part} --gres={gres}{_time_opt(plan, model)} --export=ALL slurm/serve_and_run.sbatch {out}"
