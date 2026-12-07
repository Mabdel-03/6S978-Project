"""Gate G8 driver: HPC validation at scale (spec §22 G8: T-H07 and T-H08 at scale; host and container scores agree).

    python -m perturb_eval.harbor.g8 --root $PE --tree $PE/harbor/<rel>/singularity/<subset> [--tree ...] \
        --receipt <package receipt dir> [--receipt ...] [--n-probe 96 --concurrency 24 --settle 8] [--run-id ID]

Run inside a CPU allocation (slurm/pe_harbor.sbatch-style environment: pe-orch, Singularity on PATH). Three parts,
every check recorded in ``runs/<run-id>/receipts/g8.json``; nothing is inferred from absence:

1. **T-H07 (static, every rendered Singularity task under each ``--tree``).** ``task.toml`` parses; the image is the
   locked SIF path and ``metadata.sif_sha256`` its locked hash; the verifier is ``separate``; ``network_mode`` is
   ``public`` (DR-002: ``no-network`` raises on this backend); ``scorer_version`` is a locked version and the vendored
   ``tests/runtime`` tree hashes to that lock entry; no ``Dockerfile`` and no ``environment/`` directory anywhere.
2. **Host = container (every trial of every ``--receipt``).** The host re-runs ``scoring.grader.grade`` on the same task
   ``tests/`` and the transferred ``artifacts``; ``reward.json``, ``metrics.json`` and ``per_query.jsonl`` must be
   byte-identical to what the separate verifier wrote in the SIF. A host refusal must match a container trial with
   no reward.
3. **T-H08 at scale.** ``--n-probe`` probe tasks in one Harbor job at ``--concurrency``: every agent probe sees no
   /tests, /solution, host path or private name; every verifier probe sees /tests, no /solution, no host path and no
   agent canary; and no agent sees the canary of a concurrent trial (``settle`` seconds after planting its own).
   The node and CPU model are recorded, so two runs on different node types cover the "actual cluster" clause.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import shutil
import socket
import tempfile
import tomllib
from collections import Counter
from pathlib import Path
from typing import Any

from ..hashing import opaque_id, sha256_file
from ..paths import PKG_ROOT, resolve_root
from .g1 import Checks, HardStop, bundle_for, run_harbor, sif_from_lock, trials, utc
from .jobs import job_config, probe_agent, write_job
from .render import render_probe_task

G8_SALT = "pe-g8-v1"
VERIFIER_FILES = ("reward.json", "metrics.json", "per_query.jsonl")


# ------------------------------------------------------------------------------------------------ 1. T-H07 static
def runtime_tree_sha256(runtime_pkg: Path) -> str:
    """Same construction as ``release_build.scorer_tree_sha256`` over a task's vendored ``tests/runtime/perturb_eval``."""
    h = hashlib.sha256()
    files = sorted((f for f in runtime_pkg.rglob("*") if f.is_file() and f.suffix != ".pyc"
                    and "__pycache__" not in f.parts), key=lambda f: f.relative_to(runtime_pkg).as_posix())
    for f in files:
        h.update(f.relative_to(runtime_pkg).as_posix().encode() + b"\0" + sha256_file(f).encode() + b"\n")
    return h.hexdigest()


def scan_task(task_dir: Path, sif_path: str, sif_sha: str, scorer_lock: dict[str, str],
              seen_trees: Counter) -> list[str]:
    probs: list[str] = []
    try:
        t = tomllib.loads((task_dir / "task.toml").read_text())
    except Exception as e:  # noqa: BLE001 - every failure is a finding
        return [f"task.toml unreadable: {type(e).__name__}"]
    env, ver, md = t.get("environment") or {}, t.get("verifier") or {}, t.get("metadata") or {}
    if env.get("docker_image") != sif_path:
        probs.append(f"image {env.get('docker_image')} is not the locked SIF")
    if md.get("sif_sha256") != sif_sha:
        probs.append("metadata.sif_sha256 differs from the SIF lock")
    if ver.get("environment_mode") != "separate":
        probs.append(f"verifier mode {ver.get('environment_mode')}")
    if env.get("network_mode") != "public":
        probs.append(f"network_mode {env.get('network_mode')}")
    if md.get("backend_profile") != "orcd_singularity":
        probs.append(f"backend_profile {md.get('backend_profile')}")
    sv = md.get("scorer_version")
    if sv not in scorer_lock:
        probs.append(f"scorer_version {sv} not locked")
    else:
        rt = task_dir / "tests" / "runtime" / "perturb_eval"
        own = runtime_tree_sha256(rt) if rt.is_dir() else "missing"  # every task's own tree, no shortcut
        seen_trees[own] += 1
        if own != scorer_lock[sv]:
            probs.append(f"vendored runtime tree {own[:12]} != lock {scorer_lock[sv][:12]} ({sv})")
    for p in task_dir.rglob("*"):
        if p.name == "Dockerfile" or (p.is_dir() and p.name == "environment"):
            probs.append(f"forbidden path {p.relative_to(task_dir)}")
    return probs


def scan_trees(trees: list[Path], sif_path: str, sif_sha: str, scorer_lock: dict[str, str]) -> dict[str, Any]:
    out: dict[str, Any] = {"trees": {}, "n_tasks": 0, "n_bad": 0}
    seen: Counter = Counter()
    for tr in trees:
        bad, n = [], 0
        for td in sorted(p for p in tr.iterdir() if p.is_dir() and (p / "task.toml").exists()):
            n += 1
            pr = scan_task(td, sif_path, sif_sha, scorer_lock, seen)
            if pr:
                bad.append({"task": td.name, "problems": pr})
        out["trees"][str(tr)] = {"n_tasks": n, "n_bad": len(bad), "bad": bad[:20]}
        out["n_tasks"] += n
        out["n_bad"] += len(bad)
    out["runtime_tree_hashes"] = dict(sorted(seen.items()))
    return out


# ------------------------------------------------------------------------------------- 2. host = container scores
def host_regrade_trial(trial_dir: Path) -> dict[str, Any]:
    from ..scoring.grader import VerifierRefusal, grade

    r = json.loads((trial_dir / "result.json").read_text())
    task = Path(((r.get("config") or {}).get("task") or {}).get("path") or "")
    arts = trial_dir / "artifacts" / "logs" / "artifacts"
    vdir = trial_dir / "verifier"
    cont = {f: (vdir / f).read_bytes() if (vdir / f).exists() else None for f in VERIFIER_FILES}
    rec: dict[str, Any] = {"trial": trial_dir.name, "task": task.name}
    with tempfile.TemporaryDirectory(prefix="pe-g8-") as td:
        out = Path(td) / "verifier"
        try:
            grade(task / "tests", arts, out)
            host = {f: (out / f).read_bytes() if (out / f).exists() else None for f in VERIFIER_FILES}
            rec["host"] = "graded"
        except VerifierRefusal as e:
            host = {f: None for f in VERIFIER_FILES}
            rec["host"] = f"refused: {str(e)[:120]}"
    rec["identical"] = {f: host[f] == cont[f] for f in VERIFIER_FILES}
    rec["container_reward"] = cont["reward.json"] is not None
    if not all(rec["identical"].values()):
        diff = {}
        for f in VERIFIER_FILES:
            if host[f] != cont[f]:
                diff[f] = {"host_sha256": hashlib.sha256(host[f]).hexdigest() if host[f] is not None else None,
                           "container_sha256": hashlib.sha256(cont[f]).hexdigest() if cont[f] is not None else None}
        rec["diff"] = diff
    return rec


def host_vs_container(receipts: list[Path]) -> dict[str, Any]:
    out: dict[str, Any] = {"receipts": {}, "n_trials": 0, "n_identical": 0, "mismatches": []}
    for rd in receipts:
        rc = json.loads((rd / "receipt.json").read_text())
        tds = sorted(p.parent for p in (rd / "jobs").glob("*/*/result.json"))
        recs = [host_regrade_trial(t) for t in tds]
        ok = [x for x in recs if all(x["identical"].values())]
        out["receipts"][str(rd)] = {"system": rc.get("system"), "draw": rc.get("draw"), "n_trials": len(recs),
                                    "n_identical": len(ok), "n_trials_expected": rc.get("n_trials"),
                                    "host_states": dict(Counter(x["host"].split(":")[0] for x in recs))}
        out["n_trials"] += len(recs)
        out["n_identical"] += len(ok)
        out["mismatches"] += [{**x, "receipt": str(rd)} for x in recs if not all(x["identical"].values())][:20]
    return out


# ------------------------------------------------------------------------------------------- 3. T-H08 probe scale
def probe_at_scale(root: Path, run_dir: Path, sif: str, sif_sha: str, n: int, conc: int, settle: float
                   ) -> dict[str, Any]:
    tasks = run_dir / "tasks" / "probe"
    hidden = sorted({str(root), "/orcd", "/home", "/nfs", "/orcd/data/manoli", "/orcd/compute/bcs",
                     str(PKG_ROOT), str(run_dir), str(Path.home())})
    for i in range(n):
        name = opaque_id("probe", f"g8-{i}", salt=G8_SALT)
        render_probe_task(tasks / name, bundle_for(name), sif_path=sif, sif_sha256=sif_sha, hidden_paths=hidden)
    cache = root / "cache" / "apptainer" / "harbor"
    cache.mkdir(parents=True, exist_ok=True)
    jobs_dir = run_dir / "jobs"
    cfg = job_config(job_name="g8-probe", jobs_dir=jobs_dir, dataset_path=tasks,
                     agents=[probe_agent(hidden, settle_s=settle)], image_cache_dir=cache, n_concurrent_trials=conc)
    write_job(run_dir / "configs" / "g8-probe.yaml", cfg)
    rc = run_harbor(["run", "-c", str(run_dir / "configs" / "g8-probe.yaml")], run_dir / "logs" / "g8-probe.log",
                    timeout=4 * 3600)
    ts = trials(jobs_dir / "g8-probe")
    per, fails = [], []
    for t in ts:
        d = Path(t["dir"])
        pa_p, pv_p = d / "artifacts" / "logs" / "artifacts" / "probe_agent.json", d / "verifier" / "probe_verifier.json"
        pa = json.loads(pa_p.read_text()) if pa_p.exists() else None
        pv = json.loads(pv_p.read_text()) if pv_p.exists() else None
        ok = bool(pa) and bool(pv) and all(pa["checks"].values()) and all(pv["checks"].values()) \
            and t["metrics_status"] == "missing_submission" and t["verifier_mode"] == "separate"
        st = json.loads((d / "result.json").read_text())
        per.append({"trial": t["trial"], "ok": ok, "started": st.get("started_at"), "finished": st.get("finished_at")})
        if not ok:
            fails.append({"trial": t["trial"], "agent": pa and pa["checks"], "verifier": pv and pv["checks"],
                          "foreign": pa and pa["info"].get("foreign_canaries"), "metrics": t["metrics_status"],
                          "exception": t["exception"]})
    return {"harbor_rc": rc, "n_tasks": n, "n_trials": len(ts), "n_ok": sum(p["ok"] for p in per),
            "concurrency": conc, "settle_s": settle, "max_overlap": max_overlap(per), "failures": fails[:20]}


def max_overlap(per: list[dict[str, Any]]) -> int:
    """Largest number of probe trials running at the same instant (from Harbor's own start/finish stamps)."""
    ev = []
    for p in per:
        if p.get("started") and p.get("finished"):
            ev += [(p["started"], 1), (p["finished"], -1)]
    cur = best = 0
    for _, d in sorted(ev, key=lambda x: (x[0], x[1])):
        cur += d
        best = max(best, cur)
    return best


def cpu_model() -> str:
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root")
    ap.add_argument("--run-id")
    ap.add_argument("--tree", action="append", default=[])
    ap.add_argument("--receipt", action="append", default=[])
    ap.add_argument("--n-probe", type=int, default=96)
    ap.add_argument("--concurrency", type=int, default=24)
    ap.add_argument("--settle", type=float, default=8.0)
    a = ap.parse_args(argv)
    root = resolve_root(a.root)
    run_dir = root / "runs" / (a.run_id or f"g8-{utc()}")
    if run_dir.exists():
        raise FileExistsError(run_dir)
    (run_dir / "receipts").mkdir(parents=True)
    ck = Checks()
    rec: dict[str, Any] = {"run_id": run_dir.name, "started_utc": utc(), "host": socket.gethostname(),
                           "cpu_model": cpu_model(), "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
                           "slurm_partition": os.environ.get("SLURM_JOB_PARTITION"), "checks": ck.items}
    try:
        sif, sif_sha = sif_from_lock(root)
        rec["sif"] = {"path": sif, "sha256": sif_sha}
        lock = json.loads((PKG_ROOT / "locks" / "scorer.lock.json").read_text())["versions"]
        if a.tree:
            st = scan_trees([Path(t) for t in a.tree], sif, sif_sha, lock)
            rec["t_h07"] = st
            ck.add("T-H07_every_task_uses_locked_sif_separate_verifier_locked_scorer_no_dockerfile",
                   st["n_tasks"] > 0 and st["n_bad"] == 0, {"n_tasks": st["n_tasks"], "n_bad": st["n_bad"],
                                                            "runtime_tree_hashes": st["runtime_tree_hashes"]})
        if a.receipt:
            hv = host_vs_container([Path(r) for r in a.receipt])
            rec["host_vs_container"] = hv
            ck.add("G8_host_and_container_scores_byte_identical",
                   hv["n_trials"] > 0 and hv["n_identical"] == hv["n_trials"],
                   {"n_trials": hv["n_trials"], "n_identical": hv["n_identical"]})
        if a.n_probe:
            if not (shutil.which("singularity") or shutil.which("apptainer")):
                raise HardStop("no singularity/apptainer on PATH")
            pr = probe_at_scale(root, run_dir, sif, sif_sha, a.n_probe, a.concurrency, a.settle)
            rec["t_h08_scale"] = pr
            ck.add("T-H08_probe_at_scale_all_trials_isolated",
                   pr["n_trials"] == a.n_probe and pr["n_ok"] == a.n_probe,
                   {k: pr[k] for k in ("n_tasks", "n_trials", "n_ok", "harbor_rc", "max_overlap")})
            ck.add("T-H08_probe_trials_actually_concurrent", pr["max_overlap"] >= min(a.concurrency, a.n_probe) // 2,
                   {"max_overlap": pr["max_overlap"], "concurrency": a.concurrency})
    except HardStop as e:
        rec["hard_stop"] = str(e)
        ck.add("no_hard_stop", False, str(e))
    rec["finished_utc"] = utc()
    rec["passed"] = ck.passed
    (run_dir / "receipts" / "g8.json").write_text(json.dumps(rec, indent=1, sort_keys=True, default=str) + "\n")
    print(f"[g8] {'PASSED' if ck.passed else 'FAILED'} -> {run_dir / 'receipts' / 'g8.json'}", flush=True)
    return 0 if ck.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
