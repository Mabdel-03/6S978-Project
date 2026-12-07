"""Real Harbor oracle check of a rendered release subset (gate G4: "Harbor render plus a real oracle run").

    python -m perturb_eval.harbor.oracle_check --subset-path $PE/harbor/<release>/singularity/<subset> [--nop]

Runs Harbor's built-in ``oracle`` agent (and optionally ``nop``) on every task of the subset through the ORCD
Singularity backend with the separate verifier, then checks, per task:
* the oracle trial has no exception, a verifier reward file, and passes ``release_build.oracle_ok`` (valid
  submission; reward 1.0 unless the episode is protocol-only);
* the subset's task -> episode map is complete (every rendered task produced exactly one oracle trial);
* nop trials (if run) end as ``missing_submission`` with reward 0 and are never graded as a valid answer.
The receipt goes to ``<backend dir>/_oracle_check/<subset>/<stamp>/receipt.json``; exit 0 = all passed, 1 = a check failed
(a scorer that cannot reproduce gold is a hard stop for the release), 2 = Harbor did not run.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

from ..hashing import sha256_obj
from ..paths import resolve_root
from ..release_build import oracle_ok
from .g1 import run_harbor, trials, utc
from .package import unique_out_dir
from .jobs import builtin_agent, job_config, validate_job, write_job


def evaluate(tasks: dict[str, str], ts: list[dict]) -> dict:
    """Pure check of Harbor trial records (``g1.trials``) against the subset's task map."""
    orc = [t for t in ts if t["agent"] == "oracle"]
    nop = [t for t in ts if t["agent"] == "nop"]
    by_task = Counter(t["task"].split("/")[-1] for t in orc)
    bad, scopes = [], Counter()
    for t in orc:
        mp = Path(t["dir"]) / "verifier" / "metrics.json"  # reward.json holds finite scalars only; scope is here
        m = json.loads(mp.read_text()) if mp.exists() else None
        r = {**m, **t["reward_file"]} if (m is not None and t["reward_file"] is not None) else None
        ok = t["exception"] is None and r is not None and oracle_ok(r)
        scopes[(r or {}).get("reward_scope", "none")] += 1
        if not ok:
            bad.append({"task": t["task"], "exception": t["exception"], "reward": r, "dir": t["dir"]})
    missing = sorted(set(tasks) - set(by_task))
    dup = sorted(k for k, v in by_task.items() if v != 1)
    nop_bad = [t["task"] for t in nop if t["metrics_status"] != "missing_submission"
               or (t["rewards"] or {}).get("reward") not in (0, 0.0) or (t["reward_file"] or {}).get(
                   "valid_submission") not in (0, 0.0)]
    rec = {"n_tasks": len(tasks), "n_oracle_trials": len(orc),
           "oracle_failures": bad[:50], "n_oracle_failures": len(bad), "missing_tasks": missing[:50],
           "duplicate_tasks": dup[:50], "reward_scopes": dict(scopes), "n_nop": len(nop), "nop_failures": nop_bad[:50],
           "verifier_modes": dict(Counter(t["verifier_mode"] for t in ts)),
           "trials_sha256": sha256_obj(sorted((t["task"], t["agent"], t["reward_sha256"]) for t in ts))}
    rec["passed"] = (not bad and not missing and not dup and not nop_bad and len(orc) == len(tasks)
                     and set(rec["verifier_modes"]) == {"separate"})
    return rec


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--subset-path", required=True)
    ap.add_argument("--nop", action="store_true")
    ap.add_argument("--n-concurrent", type=int, default=16)
    ap.add_argument("--timeout-s", type=int, default=6 * 3600)
    ap.add_argument("--root")
    a = ap.parse_args(argv)
    root = resolve_root(a.root)
    sub = Path(a.subset_path).resolve()
    tasks = json.loads((sub / "subset.json").read_text())["tasks"]
    out = unique_out_dir(sub.parent / "_oracle_check" / sub.name)  # outside the rendered subset (it stays as rendered)
    agents = [builtin_agent("oracle")] + ([builtin_agent("nop")] if a.nop else [])
    cache = root / "cache" / "apptainer" / "harbor"
    cache.mkdir(parents=True, exist_ok=True)
    cfg = job_config(job_name="oracle-check", jobs_dir=out / "jobs", dataset_path=sub, agents=agents,
                     image_cache_dir=cache, n_concurrent_trials=a.n_concurrent, task_names=sorted(tasks))
    probs = validate_job(cfg)
    if probs:
        print(f"[oracle-check] job config invalid: {probs}", file=sys.stderr)
        return 2
    write_job(out / "job.yaml", cfg)
    print(f"[oracle-check] {len(tasks)} tasks x {len(agents)} agents -> {out}", flush=True)
    rc = run_harbor(["run", "-c", str(out / "job.yaml")], out / "harbor.log", timeout=a.timeout_s)
    ts = trials(out / "jobs" / "oracle-check")
    if not ts:
        print(f"[oracle-check] Harbor produced no trials (rc {rc}); see {out / 'harbor.log'}", file=sys.stderr)
        return 2
    rec = evaluate(tasks, ts)
    rec.update(subset=str(sub), harbor_rc=rc)
    (out / "receipt.json").write_text(json.dumps(rec, indent=1, sort_keys=True))
    print(json.dumps({k: rec[k] for k in ("n_tasks", "n_oracle_trials", "n_oracle_failures", "reward_scopes",
                                          "n_nop", "verifier_modes", "passed")}, sort_keys=True), flush=True)
    print(f"[oracle-check] receipt {out / 'receipt.json'}", flush=True)
    return 0 if rec["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
