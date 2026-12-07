"""Infra-only retry (spec 15.4, REQ-COLLECT-004): archive, then resume.

    python -m dnaharness.bm.regmech.cli retry --run <run_id> [--include-timeout] [--dry-run]

Eligible rows:
  * execution_status environment_error or server_error (timeout too, with --include-timeout);
  * `missing` rows of rendered jobs.
A completed answer, right or wrong, is never retried.

Each eligible trial dir is MOVED, never deleted, to $R/jobs/_archive/<run_id>/<job>/<trial dir>. A row per
retried trial is appended to $R/regmech/runs/<run_id>/retries.jsonl, and allocations_retry_<k>.sh resumes the
affected jobs: `harbor jobs resume` with DNAH_RESUME_FILTER="". Harbor re-runs exactly the planned trials that
no longer have a result in the job dir, and with an empty filter it deletes nothing. collect_run then links
each new trial to its archived predecessors (retry_index, retry_of).
"""
from __future__ import annotations

import json
import shutil
import time
from pathlib import Path
from typing import Dict, List, Tuple

import yaml

from dnaharness import config

from .collect import collect_run
from .planner import _alloc_line, REPO, runs_root

INFRA = ("environment_error", "server_error")


def archive_root(run_id: str) -> Path:
    return Path(config.path("jobs")) / "_archive" / run_id


def load_retries(run_id: str) -> List[dict]:
    p = runs_root() / run_id / "retries.jsonl"
    return [json.loads(x) for x in p.read_text().splitlines()] if p.exists() else []


def retry_links(run_id: str) -> Dict[Tuple[str, str, str], List[str]]:
    """(job, label, task_name) -> archived trial dirs, oldest first."""
    out: Dict[Tuple[str, str, str], List[str]] = {}
    for r in load_retries(run_id):
        if r.get("archived_to"):
            out.setdefault((r["job"], r["label"], r["task_name"]), []).append(r["archived_to"])
    return out


def retry_infra(run_id: str, include_timeout: bool = False, dry_run: bool = False) -> dict:
    rdir = runs_root() / run_id
    man = json.loads((rdir / "run_manifest.json").read_text())
    plan = yaml.safe_load((rdir / "plan.yaml").read_text())
    res = collect_run(run_id, write=False)
    elig = set(INFRA) | ({"timeout"} if include_timeout else set())
    k = 1 + max((r["retry_round"] for r in load_retries(run_id)), default=0)
    ts = time.strftime("%Y-%m-%dT%H:%M:%S")
    rows, jobs = [], set()
    for t in res["trials"]:
        st = t["execution_status"]
        if st == "missing":
            if not t.get("job"):
                continue
            jobs.add(t["job"])
            rows.append({"retry_round": k, "ts": ts, "job": t["job"], "label": t["agent_label"],
                         "task_name": t["task_name"], "status": st, "archived_to": None})
        elif st in elig:
            src = Path(t["trial_dir"])
            dst = archive_root(run_id) / src.parent.name / src.name
            if not dry_run:
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(src), str(dst))
            jobs.add(src.parent.name)
            rows.append({"retry_round": k, "ts": ts, "job": src.parent.name, "label": t["agent_label"],
                         "task_name": t["task_name"], "status": st, "archived_to": str(dst),
                         "exception_category": t.get("exception_category")})
    by_job = {j["job"]: j for j in man["jobs"]}
    alloc = ["#!/bin/bash", f"# infra-only retry round {k} for run {run_id}", "set -euo pipefail", f'cd "{REPO}"',
             'export DNAH_RESUME_FILTER=""']
    for j in sorted(jobs):
        alloc.append(_alloc_line(plan, by_job[j]["model"], Path(by_job[j]["job_dir"])))
    out = {"run_id": run_id, "retry_round": k, "n_rows": len(rows), "jobs": sorted(jobs), "dry_run": dry_run,
           "by_status": {s: sum(r["status"] == s for r in rows) for s in sorted({r["status"] for r in rows})}}
    if not dry_run and rows:
        with open(rdir / "retries.jsonl", "a") as fh:
            for r in rows:
                fh.write(json.dumps(r, sort_keys=True) + "\n")
        p = rdir / f"allocations_retry_{k}.sh"
        p.write_text("\n".join(alloc) + "\n")
        p.chmod(0o755)
        out["allocations"] = str(p)
    return out
