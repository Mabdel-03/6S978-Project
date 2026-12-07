"""Harbor 0.27 job-config renderer for ORCD Singularity (plan "Job YAML").

* ``retry.max_retries = 0``: Harbor deletes a trial dir before retrying; we archive-then-resume instead.
* ``override_error_policy``: every infrastructure exception name is neither graded nor a valid reward.
  Harbor's default treats unknown names (and AgentTimeoutError) as graded valid zeros.
* No per-agent ``n_concurrent``; concurrency is the job-level ``n_concurrent_trials``.
* Agent kwargs carry only non-secret identifiers; the service token is read from a mode-600 file.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from ..services.errors import INFRA_EXCEPTION_NAMES

AGENT_IMPORT = "perturb_eval.harbor.agent:PerturbEvalAgent"
PROBE_IMPORT = "perturb_eval.harbor.probe_agent:PerturbEvalProbeAgent"
NO_REWARD = {"should_retry": False, "should_grade": False, "has_valid_reward": False}


def error_policy_override() -> dict[str, dict[str, bool]]:
    return {name: dict(NO_REWARD) for name in INFRA_EXCEPTION_NAMES}


def agent_entry(*, service: str, services_file: str, system_id: str, system_config_sha256: str,
                model_manifest_sha256: str, run_id: str, draw_index: int = 0, view: str = "full",
                mode: str = "replay", live_audit_fraction: float = 0.02, request_timeout_sec: float = 900.0,
                max_generated_tokens: int = 8192) -> dict[str, Any]:
    return {"import_path": AGENT_IMPORT, "kwargs": {
        "service": service, "services_file": services_file, "system_id": system_id,
        "system_config_sha256": system_config_sha256, "model_manifest_sha256": model_manifest_sha256,
        "run_id": run_id, "draw_index": draw_index, "view": view, "mode": mode,
        "live_audit_fraction": live_audit_fraction, "request_timeout_sec": request_timeout_sec,
        "max_generated_tokens": max_generated_tokens}}


def builtin_agent(name: str) -> dict[str, Any]:
    if name not in ("oracle", "nop"):
        raise ValueError(name)
    return {"name": name}


def probe_agent(hidden_paths: list[str], settle_s: float = 0.0) -> dict[str, Any]:
    kw: dict[str, Any] = {"hidden_paths": sorted(set(hidden_paths))}
    if settle_s:
        kw["settle_s"] = float(settle_s)
    return {"import_path": PROBE_IMPORT, "kwargs": kw}


def job_config(*, job_name: str, jobs_dir: str | Path, dataset_path: str | Path, agents: list[dict[str, Any]],
               image_cache_dir: str | Path, n_concurrent_trials: int = 24, task_names: list[str] | None = None,
               n_attempts: int = 1) -> dict[str, Any]:
    if any("n_concurrent" in a for a in agents):
        raise ValueError("per-agent n_concurrent is not allowed; use n_concurrent_trials")
    ds: dict[str, Any] = {"path": str(dataset_path)}
    if task_names:
        ds["task_names"] = list(task_names)
    return {
        "job_name": job_name,
        "jobs_dir": str(jobs_dir),
        "n_attempts": n_attempts,
        "n_concurrent_trials": n_concurrent_trials,
        "quiet": True,
        "retry": {"max_retries": 0},
        "override_error_policy": error_policy_override(),
        "environment": {"type": "singularity", "delete": True,
                        "kwargs": {"singularity_image_cache_dir": str(image_cache_dir)}},
        "agents": agents,
        "datasets": [ds],
    }


def write_job(path: Path, cfg: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(cfg, sort_keys=False))


def validate_job(cfg: dict[str, Any]) -> list[str]:
    """Parse with the pinned Harbor JobConfig and assert the safety-relevant fields survived."""
    from harbor.models.job.config import JobConfig

    jc = JobConfig.model_validate(cfg)
    problems = []
    if jc.retry.max_retries != 0:
        problems.append("max_retries != 0")
    for name in INFRA_EXCEPTION_NAMES:
        ov = jc.override_error_policy.get(name)
        if ov is None or ov.should_grade is not False or ov.has_valid_reward is not False:
            problems.append(f"error policy for {name} not overridden")
    if str(jc.environment.type.value if jc.environment.type else None) != "singularity":
        problems.append("environment type is not singularity")
    for a in jc.agents:
        if a.n_concurrent is not None:
            problems.append("per-agent n_concurrent set")
    return problems
