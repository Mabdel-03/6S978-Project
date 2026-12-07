"""Package phase of predict-then-package (DR-003): replay a finished predict run through real Harbor trials.

    python -m perturb_eval.harbor.package --run-id RUN --system SYS --subset-path $PE/harbor/<rel>/singularity/<sub>
        [--draw 0] [--view full] [--n-concurrent 24]

1. Identity (hard stops, exit 3): the predict summaries of (run, system) name exactly one system config and one model
   manifest, and both equal what the CURRENT code computes for that system. A ledger written under another config can
   never be replayed as this system.
2. Expected ledger: for every rendered task the agent's request id is recomputed (run, config, manifest, public
   episode hash, view, draw) and classified from the predict phase's per-request outcomes:
   ``packaged`` (a ledger record exists), ``declared_unsupported`` (the system returned unsupported_interface: a
   declared skip, never a trial and never a zero), ``context_overflow`` (spec §9.7, DR-045: the server refused the
   deterministic fixed-input prompt because prompt + declared generation cap exceed the native context; every call
   of the request was refused, so it is a preflight capability gap reported in coverage, never a trial and never a
   zero; a refusal mixed with model-controlled ``max_new_tokens`` exhaustion stays a packaged model failure),
   ``infra`` (service_error or never requested). Infra cells are listed and NOT packaged; the receipt marks the
   package incomplete until they are regenerated.
3. One CPU replay-only front-end (``services.serve --engine replay``) serves the ledger; Harbor runs the trusted
   ``PerturbEvalAgent`` in replay mode with ``live_audit_fraction = 0`` (the audit already ran on the GPU) and the
   separate verifier. Every trial must be served from ``ledger_replay``.
Receipt: ``runs/<run>/harbor/<system>/<stamp>/receipt.json``. Exit 0 = every packaged task produced a trial,
1 = trial-level problems (listed), 2 = Harbor/service did not run, 3 = hard stop.
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

from ..hashing import request_id as compute_request_id
from ..hashing import sha256_obj
from ..paths import resolve_root
from ..schemas.episode import Episode
from .g1 import REPO_PE, run_harbor, trials, utc
from .jobs import agent_entry, job_config, validate_job, write_job
from .render import parse_instruction_episode


class PackageHardStop(RuntimeError):
    pass


def predict_identity(run_dir: Path, system: str) -> tuple[str, str, list[dict]]:
    sums = [json.loads(p.read_text()) for p in sorted((run_dir / "predict").glob(f"{system}.*.json"))
            if not p.name.endswith(".requests.jsonl")]
    if not sums:
        raise PackageHardStop(f"no predict summary for {system} in {run_dir / 'predict'}")
    cfgs = {s["system_config_sha256"] for s in sums}
    mans = {s["model_manifest_sha256"] for s in sums}
    if len(cfgs) != 1 or len(mans) != 1:
        raise PackageHardStop(f"{system}: predict summaries disagree (configs {sorted(cfgs)}, manifests {sorted(mans)})")
    return cfgs.pop(), mans.pop(), sums


def current_identity(system: str, engine: str) -> tuple[str, str]:
    from ..models.manifest import model_manifest_sha256, system_config_sha256

    return system_config_sha256(system, engine), model_manifest_sha256(system)


def request_outcomes(run_dir: Path, system: str) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for p in sorted((run_dir / "predict").glob(f"{system}.*.requests.jsonl")):
        for line in p.read_text().splitlines():
            r = json.loads(line)
            prev = out.get(r["request_id"])
            # a later successful writer supersedes an earlier infra failure for the same request
            if prev is None or prev["status"] == "service_error":
                out[r["request_id"]] = r
    return out


def is_context_gap(record: dict | None) -> bool:
    """A ledger record whose every call was refused for fixed-input context overflow (spec §9.7). Chat engines and the
    CW log-likelihood track refuse in one call; CW generation merges per-query calls and reports a single
    ``finish_reason`` only when all of them ended the same way (``mixed:...`` otherwise)."""
    resp = (record or {}).get("response") or {}
    return (resp.get("status") == "length_limit" and (resp.get("failure") or {}).get("code") == "context_overflow"
            and resp.get("finish_reason") == "context_overflow")


def context_gap_ids(run_dir: Path, system: str, outcomes: dict[str, dict]) -> set[str]:
    from ..services.ledger import RequestLedger

    cand = [rid for rid, o in outcomes.items() if o.get("status") == "length_limit" and o.get("code") == "context_overflow"]
    if not cand:
        return set()
    led = RequestLedger(run_dir / "ledger" / system, "package-reader")
    return {rid for rid in cand if is_context_gap(led.get(rid))}


def classify(tasks: dict[str, str], sub: Path, *, run_id: str, cfg_sha: str, man_sha: str, view: str, draw: int,
             outcomes: dict[str, dict], ledger_ids: set[str], gap_ids: set[str] = frozenset()) -> dict[str, dict]:
    from ..hashing import sha256_obj as _h

    cls: dict[str, dict] = {}
    for tn, eid in sorted(tasks.items()):
        ep, _ = parse_instruction_episode((sub / tn / "instruction.md").read_text())
        if ep.episode_id != eid:
            raise PackageHardStop(f"{tn}: instruction episode {ep.episode_id} != subset map {eid}")
        rid = compute_request_id(run_id=run_id, system_config_sha256=cfg_sha, model_manifest_sha256=man_sha,
                                 episode_public_sha256=_h(Episode.model_validate(ep.model_dump(mode="json"))),
                                 view=view, draw_index=draw)
        o = outcomes.get(rid)
        if rid in gap_ids:
            c = "context_overflow"
        elif rid in ledger_ids:
            c = "packaged"
        elif o is not None and o["status"] == "unsupported_interface":
            c = "declared_unsupported"
        else:
            c = "infra"
        cls[tn] = {"episode_id": eid, "request_id": rid, "class": c, "status": (o or {}).get("status"),
                   "code": (o or {}).get("code"), "family": ep.task_family}
    return cls


def ledger_request_ids(run_dir: Path, system: str) -> set[str]:
    from ..services.ledger import RequestLedger

    led = RequestLedger(run_dir / "ledger" / system, "package-reader")
    return set(led.request_ids())


def subset_touches_test(sub: Path, subset: dict) -> bool:
    """The subset was rendered for ``test`` (``partitions`` in subset.json) or holds a task whose ``task.toml``
    partition is ``test`` (one profile, or test under every profile)."""
    import tomllib

    if "test" in (subset.get("partitions") or []):
        return True
    for t in sorted(subset["tasks"]):
        md = tomllib.loads((sub / t / "task.toml").read_text()).get("metadata") or {}
        if md.get("partition") == "test":
            return True
    return False


def unique_out_dir(parent: Path) -> Path:
    """A receipt directory no other packaging job can share: second-resolution stamp + Slurm job id (or pid), created
    EXCLUSIVELY. Two jobs for one system started in the same second once wrote into one directory and each one's
    agents reached the other's service (pilot-g6 incident, 2026-12-07); a collision now fails instead."""
    parent.mkdir(parents=True, exist_ok=True)
    tag = f"{os.environ.get('SLURM_JOB_ID') or 'local'}-{os.getpid()}"
    out = parent / f"{utc()}-{tag}"
    out.mkdir(exist_ok=False)
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--system", required=True)
    ap.add_argument("--subset-path", required=True)
    ap.add_argument("--engine-name", help="engine name used at predict (default: from the predict summary)")
    ap.add_argument("--draw", type=int, default=0)
    ap.add_argument("--episode-ids", help="package only these episodes of the subset (a split-profile system, DR-024)")
    ap.add_argument("--view", default="full")
    ap.add_argument("--n-concurrent", type=int, default=24)
    ap.add_argument("--timeout-s", type=int, default=20 * 3600)
    ap.add_argument("--root")
    a = ap.parse_args(argv)
    root = resolve_root(a.root)
    run_dir = root / "runs" / a.run_id
    sub = Path(a.subset_path).resolve()
    subset = json.loads((sub / "subset.json").read_text())
    tasks = subset["tasks"]
    ids_sha = None
    if a.episode_ids:
        want = set(Path(a.episode_ids).read_text().split())
        ids_sha = sha256_obj(sorted(want))
        tasks = {t: e for t, e in tasks.items() if e in want}
        subset = {**subset, "tasks": tasks}
        if not tasks:  # nothing of this subset is in the system's scope: no receipt, nothing to account for
            print(f"[package] {a.system}: no task of {sub.name} is in --episode-ids; nothing to do", flush=True)
            return 0
    out = unique_out_dir(run_dir / "harbor" / a.system)
    try:
        cfg_sha, man_sha, sums = predict_identity(run_dir, a.system)
        engine = a.engine_name or sums[0].get("config_engine")
        if not engine:
            raise PackageHardStop("predict summary has no config_engine (older run): pass --engine-name")
        cur = current_identity(a.system, engine)
        if cur != (cfg_sha, man_sha):
            raise PackageHardStop(f"{a.system}: current config/manifest {cur} != predict {(cfg_sha, man_sha)} "
                                  "(code or config changed since generation; regenerate under a new run)")
        if subset_touches_test(sub, subset):  # final-test packaging runs only under the recorded freeze (T-H09)
            from ..runs.freeze import check as freeze_check

            probs = freeze_check(root, [a.system], [subset["release"]])
            if probs:
                raise PackageHardStop("T-H09 final-test freeze: " + "; ".join(probs[:12]))
        outs = request_outcomes(run_dir, a.system)
        cls = classify(tasks, sub, run_id=a.run_id, cfg_sha=cfg_sha, man_sha=man_sha, view=a.view, draw=a.draw,
                       outcomes=outs, ledger_ids=ledger_request_ids(run_dir, a.system),
                       gap_ids=context_gap_ids(run_dir, a.system, outs))
    except PackageHardStop as e:
        print(f"[package] HARD STOP: {e}", file=sys.stderr)
        (out / "hard_stop.txt").write_text(str(e) + "\n")
        return 3
    counts = Counter(c["class"] for c in cls.values())
    print(f"[package] {a.system} run={a.run_id} tasks={len(tasks)} {dict(counts)}", flush=True)
    (out / "classification.json").write_text(json.dumps(cls, indent=1, sort_keys=True))
    packaged = sorted(t for t, c in cls.items() if c["class"] == "packaged")
    rec: dict = {"run_id": a.run_id, "system": a.system, "system_config_sha256": cfg_sha,
                 "model_manifest_sha256": man_sha, "subset": str(sub), "view": a.view, "draw": a.draw,
                 "episode_ids_sha256": ids_sha,
                 "classes": dict(counts), "complete": counts.get("infra", 0) == 0}
    if not packaged:
        rec["passed"] = False
        (out / "receipt.json").write_text(json.dumps(rec, indent=1, sort_keys=True))
        print("[package] nothing to package", file=sys.stderr)
        return 1
    # One service, token file and registry entry PER packaging job: a shared ``replay-<system>`` name let concurrent
    # jobs of one run overwrite each other's token (HTTP 401 -> PredictionServiceProtocolError for every trial of the
    # loser; pilot-g6 incident 2026-12-07) and let one job "find" another job's registration before its own was up.
    name = f"replay-{a.system}-{out.name}"
    log = open(out / "service.log", "w")
    proc = subprocess.Popen(
        [sys.executable, "-m", "perturb_eval.services.serve", "--run-dir", str(run_dir), "--name", name,
         "--system-id", a.system, "--system-config-sha256", cfg_sha, "--model-manifest-sha256", man_sha,
         "--engine", "replay", "--writer", f"package-{os.environ.get('SLURM_JOB_ID', os.getpid())}"],
        stdout=log, stderr=subprocess.STDOUT, env={**os.environ, "PYTHONPATH": str(REPO_PE / "src")})
    try:
        from ..services.discovery import read_services

        t0 = time.monotonic()
        while True:
            try:
                if name in read_services(run_dir / "services.json"):
                    break
            except FileNotFoundError:
                pass
            if proc.poll() is not None or time.monotonic() - t0 > 120:
                print(f"[package] replay service did not register (see {out / 'service.log'})", file=sys.stderr)
                return 2
            time.sleep(0.5)
        cache = root / "cache" / "apptainer" / "harbor"
        cache.mkdir(parents=True, exist_ok=True)
        agent = agent_entry(service=name, services_file=str(run_dir / "services.json"), system_id=a.system,
                            system_config_sha256=cfg_sha, model_manifest_sha256=man_sha, run_id=a.run_id,
                            draw_index=a.draw, view=a.view, mode="replay", live_audit_fraction=0.0)
        cfg = job_config(job_name="package", jobs_dir=out / "jobs", dataset_path=sub, agents=[agent],
                         image_cache_dir=cache, n_concurrent_trials=a.n_concurrent, task_names=packaged)
        probs = validate_job(cfg)
        if probs:
            print(f"[package] job config invalid: {probs}", file=sys.stderr)
            return 2
        write_job(out / "job.yaml", cfg)
        rc = run_harbor(["run", "-c", str(out / "job.yaml")], out / "harbor.log", timeout=a.timeout_s)
    finally:
        if proc.poll() is None:
            proc.send_signal(signal.SIGTERM)
            try:
                proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                proc.kill()
    ts = trials(out / "jobs" / "package")
    got = Counter(t["task"].split("/")[-1] for t in ts)
    served = Counter(((t["agent_meta"] or {}).get("pe_served_from") or "n/a") for t in ts)
    fam = {tn: c["family"] for tn, c in cls.items()}
    by_family: dict[str, dict] = {}
    for t in ts:
        tn = t["task"].split("/")[-1]
        f = by_family.setdefault(fam.get(tn, "?"), {"n": 0, "rewarded": 0, "reward_sum": 0.0, "exceptions": Counter(),
                                                    "status": Counter()})
        f["n"] += 1
        f["status"][t["metrics_status"] or "no_verifier"] += 1
        if t["exception"]:
            f["exceptions"][t["exception"]] += 1
        if t["reward_file"] is not None:
            f["rewarded"] += 1
            f["reward_sum"] += float(t["reward_file"].get("reward", 0.0))
    for f in by_family.values():
        f["mean_reward_over_rewarded"] = round(f["reward_sum"] / f["rewarded"], 6) if f["rewarded"] else None
        f["exceptions"], f["status"] = dict(f["exceptions"]), dict(f["status"])
    missing = sorted(set(packaged) - set(got))
    rec.update(harbor_rc=rc, n_trials=len(ts), missing_trials=missing[:50], n_missing_trials=len(missing),
               duplicate_trials=sorted(k for k, v in got.items() if v != 1)[:50], served_from=dict(served),
               verifier_modes=dict(Counter(t["verifier_mode"] for t in ts)), by_family=by_family,
               trials_sha256=sha256_obj(sorted(((t["task"], t["reward_sha256"]) for t in ts),
                                               key=lambda x: (x[0], x[1] or ""))))
    # A trial exception is infrastructure (model failures are graded, never raised): any exception fails the receipt.
    rec["trial_exceptions"] = dict(Counter(t["exception"] for t in ts if t["exception"]))
    rec["n_trial_exceptions"] = sum(rec["trial_exceptions"].values())
    rec["passed"] = (not missing and not rec["duplicate_trials"] and len(ts) == len(packaged)
                     and set(rec["verifier_modes"]) <= {"separate"} and rec["n_trial_exceptions"] == 0)
    (out / "receipt.json").write_text(json.dumps(rec, indent=1, sort_keys=True, default=str))
    print(json.dumps({k: rec[k] for k in ("classes", "n_trials", "n_missing_trials", "n_trial_exceptions",
                                          "served_from", "complete", "passed")}, sort_keys=True), flush=True)
    print(f"[package] receipt {out / 'receipt.json'}", flush=True)
    return 0 if rec["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
