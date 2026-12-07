"""Gate G1 driver: the real Harbor vertical slice on ORCD Singularity (plan WP1, in order).

    python -m perturb_eval.harbor.g1 [--root $PE]      # run inside slurm/pe_harbor_g1.sbatch

1. built-in oracle + nop agents on the S01 smoke task                     (T-H02)
2. ``harbor jobs regrade`` with scorer v+1: new result hash, zero ledger events (T-H06)
3. trusted agent against mock services with injected failures            (T-H05, T-M07 surfaces)
   then replay-hit and live-audit against the ledger written in step 3   (predict-then-package)
4. isolation probe in the agent and the separate verifier sandbox        (T-H03, T-H04, T-H08)
5. Docker renderer: ``harbor lint`` + TOML round trip (runtime unvalidated: no Docker on ORCD, DR-010)

Every check is recorded in ``runs/<g1-id>/receipts/g1.json``; nothing is inferred from absence.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ..hashing import canonical_bytes, opaque_id, sha256_bytes, sha256_file, sha256_obj
from ..paths import PKG_ROOT, resolve_root
from ..services.discovery import ServiceEntry, read_services, register_service
from ..services.ledger import count_events
from ..scoring.episode_scorer import SCORER_VERSION
from ..tasks.smoke import oracle_submission_obj, smoke_bundle
from .jobs import agent_entry, builtin_agent, job_config, probe_agent, validate_job, write_job
from .render import TaskBundle, patch_scorer_version, render_probe_task, render_task, roundtrip_check

HARBOR_VERSION = "0.27.0"
G1_SALT = "pe-g1-v1"
REPO_PE = PKG_ROOT  # Perturb-Eval/
HOOKS = REPO_PE / "slurm" / "pyhooks"
BIN = Path(sys.executable).parent


def utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


class HardStop(RuntimeError):
    pass


# ---------------------------------------------------------------------------------------------- setup
def sif_from_lock(root: Path) -> tuple[str, str]:
    lock = json.loads((root / "sif" / "perturb-eval-cpu.lock.json").read_text())
    actual = sha256_file(lock["sif"])
    if actual != lock["sha256"]:
        raise HardStop(f"SIF checksum mismatch: lock {lock['sha256']} != file {actual}")
    return lock["sif"], lock["sha256"]


def harbor_env() -> dict[str, str]:
    env = dict(os.environ)
    for k in ("APPTAINER_BINDPATH", "APPTAINER_BIND", "SINGULARITY_BINDPATH", "SINGULARITY_BIND"):
        env.pop(k, None)
    env["PYTHONPATH"] = f"{HOOKS}:{REPO_PE / 'src'}"
    env["PATH"] = f"{BIN}:{env.get('PATH', '')}"
    return env


def run_harbor(args: list[str], log: Path, timeout: int = 3600) -> int:
    log.parent.mkdir(parents=True, exist_ok=True)
    with open(log, "w") as f:
        p = subprocess.run([str(BIN / "harbor"), *args], stdout=f, stderr=subprocess.STDOUT, env=harbor_env(),
                           timeout=timeout)
    return p.returncode


def bundle_for(name: str) -> TaskBundle:
    sb = smoke_bundle()
    return TaskBundle(task_name=name, episode=sb.episode, gold=sb.gold, oracle_submission=sb.oracle_submission,
                      oracle_execution=sb.oracle_execution, metadata={"profile": "smoke", "g1": True})


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


# ---------------------------------------------------------------------------------------------- results
def trials(job_dir: Path) -> list[dict[str, Any]]:
    out = []
    for rp in sorted(job_dir.glob("*/result.json")):
        r = json.loads(rp.read_text())
        tdir = rp.parent
        vdir = tdir / "verifier"
        metrics = json.loads((vdir / "metrics.json").read_text()) if (vdir / "metrics.json").exists() else None
        reward = json.loads((vdir / "reward.json").read_text()) if (vdir / "reward.json").exists() else None
        ag = (r.get("config") or {}).get("agent") or {}
        exc = r.get("exception_info") or {}
        vr = r.get("verifier_result") or {}
        art_env = tdir / "artifacts" / "logs" / "artifacts" / "execution.json"
        out.append({
            "trial": tdir.name, "task": r.get("task_name"), "agent": ag.get("name") or ag.get("import_path"),
            "service": (ag.get("kwargs") or {}).get("service"), "mode": (ag.get("kwargs") or {}).get("mode"),
            "exception": exc.get("exception_type"), "exception_message": (exc.get("exception_message") or "")[:300],
            "rewards": vr.get("rewards"), "reward_file": reward, "metrics_status": (metrics or {}).get("status"),
            "metrics_sha256": sha256_file(vdir / "metrics.json") if metrics is not None else None,
            "reward_sha256": sha256_file(vdir / "reward.json") if reward is not None else None,
            "agent_meta": (r.get("agent_result") or {}).get("metadata"),
            "envelope_status": json.loads(art_env.read_text()).get("status") if art_env.exists() else None,
            "verifier_mode": r.get("verifier_environment_mode"), "result_sha256": sha256_file(rp),
            "dir": str(tdir)})
    return out


class Checks:
    def __init__(self):
        self.items: list[dict[str, Any]] = []

    def add(self, cid: str, ok: bool, evidence: Any) -> bool:
        self.items.append({"check": cid, "passed": bool(ok), "evidence": evidence})
        print(f"[g1] {'PASS' if ok else 'FAIL'} {cid}", flush=True)
        return ok

    @property
    def passed(self) -> bool:
        return bool(self.items) and all(i["passed"] for i in self.items)


# ---------------------------------------------------------------------------------------------- services
class Services:
    def __init__(self, run_dir: Path):
        self.run_dir = run_dir
        self.procs: dict[str, subprocess.Popen] = {}
        self.file = run_dir / "services.json"

    def start(self, name: str, mode: str, manifest: str, config: str, answers: Path, hang_s: float = 120.0):
        log = self.run_dir / "logs" / f"serve-{name}.log"
        log.parent.mkdir(parents=True, exist_ok=True)
        cmd = [sys.executable, "-m", "perturb_eval.services.serve", "--run-dir", str(self.run_dir), "--name", name,
               "--system-id", "mock", "--system-config-sha256", config, "--model-manifest-sha256", manifest,
               "--engine", "mock", "--mock-mode", mode, "--answers", str(answers), "--hang-s", str(hang_s),
               "--writer", f"g1-{name}"]
        self.procs[name] = subprocess.Popen(cmd, stdout=open(log, "w"), stderr=subprocess.STDOUT,
                                            env={**os.environ, "PYTHONPATH": str(REPO_PE / "src")})

    def wait(self, names: list[str], timeout: float = 90.0) -> dict[str, ServiceEntry]:
        t0 = time.time()
        while time.time() - t0 < timeout:
            try:
                reg = read_services(self.file)
            except FileNotFoundError:
                reg = {}
            if all(n in reg for n in names):
                return reg
            for n in names:
                p = self.procs.get(n)
                if p is not None and p.poll() is not None:
                    raise RuntimeError(f"service {n} exited rc={p.returncode} before registering")
            time.sleep(0.5)
        raise TimeoutError(f"services not registered: {names}")

    def alias(self, alias: str, target: str, **override: Any) -> None:
        e = read_services(self.file)[target]
        register_service(self.file, alias, ServiceEntry.model_validate({**e.model_dump(), **override}))

    def stop_all(self) -> None:
        for p in self.procs.values():
            if p.poll() is None:
                p.send_signal(signal.SIGTERM)
        for p in self.procs.values():
            try:
                p.wait(timeout=15)
            except subprocess.TimeoutExpired:
                p.kill()


# ---------------------------------------------------------------------------------------------- main
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root")
    ap.add_argument("--run-id", default=None)
    args = ap.parse_args(argv)
    root = resolve_root(args.root)
    run_id = args.run_id or f"g1-{utc()}"
    run_dir = root / "runs" / run_id
    if run_dir.exists():
        raise FileExistsError(run_dir)
    run_dir.mkdir(parents=True)
    (run_dir / "receipts").mkdir()
    ck = Checks()
    receipt: dict[str, Any] = {"run_id": run_id, "started_utc": utc(), "host": socket.gethostname(),
                               "slurm_job_id": os.environ.get("SLURM_JOB_ID"), "checks": ck.items}
    services = Services(run_dir)
    try:
        import harbor  # noqa: F401
        from importlib.metadata import version as _v

        hv = _v("harbor")
        ck.add("harbor_version_pinned", hv == HARBOR_VERSION, hv)
        hp = subprocess.run([sys.executable, "-c", "import sitecustomize, perturb_eval.harbor.hpc.guard as g, "
                             "perturb_eval.harbor.hpc.reaper as r; print(g._installed, r._installed)"],
                            env=harbor_env(), capture_output=True, text=True)
        ck.add("hpc_hooks_installed_in_harbor_env", hp.stdout.split() == ["True", "True"],
               {"hooks_dir": str(HOOKS), "stdout": hp.stdout.strip(), "stderr": hp.stderr[-500:]})
        sif, sif_sha = sif_from_lock(root)
        receipt["sif"] = {"path": sif, "sha256": sif_sha}
        apptainer = shutil.which("singularity") or shutil.which("apptainer")
        ck.add("singularity_cli_available", apptainer is not None, apptainer)
        leaked_bind = {k: os.environ[k] for k in ("APPTAINER_BINDPATH", "APPTAINER_BIND", "SINGULARITY_BINDPATH",
                                                   "SINGULARITY_BIND") if k in os.environ}
        receipt["bind_env_stripped_for_harbor"] = sorted(leaked_bind)

        # ---------------- render tasks
        tasks = run_dir / "tasks"
        name = opaque_id("smoke", "s01", salt=G1_SALT)
        probe_name = opaque_id("probe", "s01", salt=G1_SALT)
        b = bundle_for(name)
        secs = render_task(tasks / "smoke" / name, b, "singularity", sif_path=sif, sif_sha256=sif_sha)
        ck.add("T-H01_singularity_toml_roundtrip",
               not roundtrip_check((tasks / "smoke" / name / "task.toml").read_text(), secs), name)
        hidden = sorted({str(root), "/orcd", "/home", "/nfs", "/orcd/data/manoli", "/orcd/compute/bcs",
                         str(REPO_PE), str(run_dir), str(Path.home())})
        render_probe_task(tasks / "probe" / probe_name, bundle_for(probe_name), sif_path=sif, sif_sha256=sif_sha,
                          hidden_paths=hidden)
        shutil.copytree(tasks / "smoke" / name, tasks / "regrade" / name)
        new_ver = f"{SCORER_VERSION}+g1regrade"
        patch_scorer_version(tasks / "regrade" / name, new_ver)
        ck.add("no_dockerfiles_in_singularity_tree",
               not list((tasks).rglob("Dockerfile")) and not list(tasks.rglob("environment")), "rglob")

        jobs_dir = run_dir / "jobs"
        cache = root / "cache" / "apptainer" / "harbor"
        cache.mkdir(parents=True, exist_ok=True)

        # ---------------- 1. built-in oracle / nop
        cfg = job_config(job_name="h1-builtin", jobs_dir=jobs_dir, dataset_path=tasks / "smoke",
                         agents=[builtin_agent("oracle"), builtin_agent("nop")], image_cache_dir=cache,
                         n_concurrent_trials=2)
        ck.add("job_yaml_policy_h1", not validate_job(cfg), validate_job(cfg))
        write_job(run_dir / "configs" / "h1.yaml", cfg)
        rc = run_harbor(["run", "-c", str(run_dir / "configs" / "h1.yaml")], run_dir / "logs" / "h1.log")
        t1 = trials(jobs_dir / "h1-builtin")
        receipt["h1"] = {"rc": rc, "trials": t1}
        orc = [t for t in t1 if t["agent"] == "oracle"]
        nop = [t for t in t1 if t["agent"] == "nop"]
        ck.add("T-H02_oracle_reward_1", len(orc) == 1 and (orc[0]["rewards"] or {}).get("reward") == 1.0
               and orc[0]["exception"] is None, orc)
        ck.add("T-H02_nop_missing_submission_record", len(nop) == 1 and nop[0]["metrics_status"] ==
               "missing_submission" and (nop[0]["rewards"] or {}).get("reward") == 0.0, nop)
        ck.add("verifier_mode_separate", all(t["verifier_mode"] == "separate" for t in t1),
               [t["verifier_mode"] for t in t1])

        # ---------------- 3. custom agent (services started now so step 2 can count ledger events after)
        answers = run_dir / "mock_answers.json"
        answers.write_bytes(canonical_bytes({b.episode.episode_id: oracle_submission_obj()}))
        manifest = sha256_obj({"system_id": "mock", "purpose": "g1"})
        other_manifest = sha256_obj({"system_id": "mock", "purpose": "g1-other"})
        modes = ["oracle", "abstain", "malformed", "schema_invalid", "length_limit", "unsupported", "crash", "die",
                 "hang"]
        cfg_sha = {m: sha256_obj({"system": "mock", "mode": m}) for m in modes}
        for m in modes:
            services.start(f"mock-{m}", m, manifest, cfg_sha[m], answers)
        services.start("mock-liar-backend", "oracle", other_manifest, cfg_sha["oracle"], answers)
        services.wait([f"mock-{m}" for m in modes] + ["mock-liar-backend"])
        # liar: the registry claims `manifest`, the backend serves `other_manifest`
        services.alias("mock-liar", "mock-liar-backend", model_manifest_sha256=manifest)
        services.alias("mock-down", "mock-oracle", url=f"http://127.0.0.1:{free_port()}")
        services.alias("mock-oracle-replay", "mock-oracle")
        services.alias("mock-oracle-audit", "mock-oracle")
        services.alias("mock-oracle-miss", "mock-oracle")
        sf = str(services.file)

        def ag(svc: str, mode_cfg: str, **kw):
            return agent_entry(service=svc, services_file=sf, system_id="mock", system_config_sha256=cfg_sha[mode_cfg],
                               model_manifest_sha256=kw.pop("manifest", manifest), run_id=run_id, **kw)

        c1_agents = [ag(f"mock-{m}", m, mode="live", live_audit_fraction=0.0,
                        request_timeout_sec=5.0 if m == "hang" else 120.0) for m in modes]
        c1_agents += [ag("mock-liar", "oracle", mode="live", live_audit_fraction=0.0),
                      ag("mock-down", "oracle", mode="live", live_audit_fraction=0.0),
                      ag("mock-oracle-miss", "oracle", mode="replay", live_audit_fraction=0.0, draw_index=1),
                      ag("mock-abstain", "abstain", mode="live", live_audit_fraction=0.0,
                         manifest=other_manifest)]
        # the last entry declares a manifest that differs from the registry -> refused before any call
        cfg = job_config(job_name="h3-agent", jobs_dir=jobs_dir, dataset_path=tasks / "smoke", agents=c1_agents,
                         image_cache_dir=cache, n_concurrent_trials=16)
        ck.add("job_yaml_policy_h3", not validate_job(cfg), validate_job(cfg))
        write_job(run_dir / "configs" / "h3.yaml", cfg)
        rc = run_harbor(["run", "-c", str(run_dir / "configs" / "h3.yaml")], run_dir / "logs" / "h3.log")
        t3 = trials(jobs_dir / "h3-agent")
        receipt["h3"] = {"rc": rc, "trials": t3}

        def pick(svc: str, mode: str | None = None, manifest_declared: str | None = None):
            out = [t for t in t3 if t["service"] == svc and (mode is None or t["mode"] == mode)]
            return out

        expect_score = {"mock-oracle": ("ok", 1.0), "mock-abstain": ("abstained", 0.0),
                        "mock-malformed": ("invalid_output", 0.0), "mock-schema_invalid": ("invalid_output", 0.0),
                        "mock-length_limit": ("length_limit", 0.0)}
        for svc, (status, rew) in expect_score.items():
            got = [t for t in pick(svc) if t["exception"] is None]
            ck.add(f"agent_{svc}_{status}", len(got) == 1 and got[0]["envelope_status"] == status
                   and got[0]["metrics_status"] == status and (got[0]["rewards"] or {}).get("reward") == rew, got)
        expect_exc = {"mock-unsupported": "PerturbEvalInfraError", "mock-crash": "PerturbEvalInfraError",
                      "mock-die": "PredictionServiceUnavailable", "mock-hang": "PredictionServiceUnavailable",
                      "mock-down": "PredictionServiceUnavailable", "mock-liar": "IncompatibleModelManifest",
                      "mock-oracle-miss": "PerturbEvalInfraError"}
        for svc, exc in expect_exc.items():
            got = pick(svc)
            ck.add(f"T-H05_{svc}_{exc}_no_reward", len(got) == 1 and got[0]["exception"] == exc
                   and got[0]["rewards"] is None and got[0]["reward_file"] is None, got)
        decl = [t for t in pick("mock-abstain") if t["exception"] is not None]
        ck.add("declared_manifest_mismatch_refused", len(decl) == 1 and decl[0]["exception"] ==
               "IncompatibleModelManifest" and decl[0]["rewards"] is None, decl)
        ledger_after_h3 = count_events(run_dir / "ledger")
        receipt["ledger_events_after_h3"] = ledger_after_h3

        # replay hit + live audit against the ledger written by h3
        c2 = [ag("mock-oracle-replay", "oracle", mode="replay", live_audit_fraction=0.0),
              ag("mock-oracle-audit", "oracle", mode="replay", live_audit_fraction=1.0)]
        cfg = job_config(job_name="h3b-replay", jobs_dir=jobs_dir, dataset_path=tasks / "smoke", agents=c2,
                         image_cache_dir=cache, n_concurrent_trials=2)
        write_job(run_dir / "configs" / "h3b.yaml", cfg)
        rc = run_harbor(["run", "-c", str(run_dir / "configs" / "h3b.yaml")], run_dir / "logs" / "h3b.log")
        t3b = trials(jobs_dir / "h3b-replay")
        receipt["h3b"] = {"rc": rc, "trials": t3b}
        rep = [t for t in t3b if t["service"] == "mock-oracle-replay"]
        aud = [t for t in t3b if t["service"] == "mock-oracle-audit"]
        ck.add("replay_hit_served_from_ledger", len(rep) == 1 and (rep[0]["agent_meta"] or {}).get(
            "pe_served_from") == "ledger_replay" and (rep[0]["rewards"] or {}).get("reward") == 1.0, rep)
        audit_lines = []
        for p in (run_dir / "audit").glob("*.jsonl"):
            audit_lines += [json.loads(x) for x in p.read_text().splitlines() if x.strip()]
        ck.add("live_audit_generated_and_byte_equal", len(aud) == 1 and (aud[0]["agent_meta"] or {}).get(
            "pe_served_from") == "generated" and (aud[0]["rewards"] or {}).get("reward") == 1.0
            and len(audit_lines) == 1 and audit_lines[0].get("byte_equal") is True, {"trial": aud,
                                                                                  "audit": audit_lines})
        ck.add("replay_and_audit_add_no_ledger_events", count_events(run_dir / "ledger") == ledger_after_h3,
               {"before": ledger_after_h3, "after": count_events(run_dir / "ledger")})

        # ---------------- 2. regrade (after services exist so the ledger is non-empty and must stay unchanged)
        before = count_events(run_dir / "ledger")
        rc = run_harbor(["jobs", "regrade", str(jobs_dir / "h1-builtin"), "-p", str(tasks / "regrade"),
                         "-e", "singularity", "--job-name", "h2-regrade", "-o", str(jobs_dir)],
                        run_dir / "logs" / "h2.log")
        t2 = trials(jobs_dir / "h2-regrade")
        receipt["h2"] = {"rc": rc, "trials": t2}
        o_old = next((t for t in t1 if t["agent"] == "oracle"), None)
        o_new = [t for t in t2 if (t["rewards"] or {}).get("reward") == 1.0]
        new_metrics = None
        if o_new:
            new_metrics = json.loads((Path(o_new[0]["dir"]) / "verifier" / "metrics.json").read_text())
        ck.add("T-H06_regrade_new_scorer_new_hash", bool(o_old and o_new) and o_new[0]["metrics_sha256"] !=
               o_old["metrics_sha256"] and (new_metrics or {}).get("scorer_version") == new_ver,
               {"old": o_old and o_old["metrics_sha256"], "new": o_new and o_new[0]["metrics_sha256"],
                "scorer_version": (new_metrics or {}).get("scorer_version")})
        ck.add("T-H06_regrade_zero_ledger_events", count_events(run_dir / "ledger") == before,
               {"before": before, "after": count_events(run_dir / "ledger")})
        ck.add("T-H06_regrade_nop_still_missing", any(t["metrics_status"] == "missing_submission" for t in t2),
               [t["metrics_status"] for t in t2])

        # ---------------- 4. isolation probe (agent sandbox + separate verifier sandbox)
        cfg = job_config(job_name="h4-probe", jobs_dir=jobs_dir, dataset_path=tasks / "probe",
                         agents=[probe_agent(hidden)], image_cache_dir=cache, n_concurrent_trials=1)
        write_job(run_dir / "configs" / "h4.yaml", cfg)
        rc = run_harbor(["run", "-c", str(run_dir / "configs" / "h4.yaml")], run_dir / "logs" / "h4.log")
        t4 = trials(jobs_dir / "h4-probe")
        receipt["h4"] = {"rc": rc, "trials": t4}
        pa = pv = None
        if t4:
            d = Path(t4[0]["dir"])
            pa_p = d / "artifacts" / "logs" / "artifacts" / "probe_agent.json"
            pv_p = d / "verifier" / "probe_verifier.json"
            pa = json.loads(pa_p.read_text()) if pa_p.exists() else None
            pv = json.loads(pv_p.read_text()) if pv_p.exists() else None
        receipt["probe"] = {"agent": pa, "verifier": pv}
        ck.add("T-H03_agent_no_tests_solution", bool(pa) and pa["checks"]["tests_absent"]
               and pa["checks"]["solution_absent"], pa and pa["checks"])
        ck.add("T-H08_agent_no_host_paths_or_private_names", bool(pa) and pa["checks"]["no_host_paths"]
               and pa["checks"]["no_private_names"], pa and pa["info"].get("host_paths_visible"))
        ck.add("T-H08_verifier_no_host_paths_no_solution", bool(pv) and pv["checks"]["no_host_paths"]
               and pv["checks"]["solution_absent"] and pv["checks"]["tests_present"], pv and pv["checks"])
        ck.add("T-H04_agent_tmp_app_invisible_to_verifier", bool(pv) and pv["checks"]["agent_tmp_app_invisible"]
               and bool(pa) and pa["info"].get("canary_tmp") is True and pa["info"].get("canary_app") is True,
               pv and pv["info"].get("agent_canaries_seen"))
        ck.add("T-H04_artifacts_transferred", bool(pv) and pv["checks"]["agent_probe_artifact_transferred"],
               pv and pv["info"].get("artifacts_listing"))
        ck.add("probe_trial_graded_missing_submission", bool(t4) and t4[0]["metrics_status"] ==
               "missing_submission", t4 and t4[0]["metrics_status"])

        # ---------------- 5. Docker renderer: lint + round trip (runtime unvalidated on ORCD)
        dname = opaque_id("smoke-docker", "s01", salt=G1_SALT)
        dsecs = render_task(run_dir / "tasks_docker" / dname, bundle_for(dname), "docker")
        ck.add("T-H01_docker_toml_roundtrip",
               not roundtrip_check((run_dir / "tasks_docker" / dname / "task.toml").read_text(), dsecs), dname)
        lint = {}
        for label, tdir in (("docker", run_dir / "tasks_docker" / dname), ("singularity", tasks / "smoke" / name)):
            p = subprocess.run([str(BIN / "harbor"), "lint", "--select", "ALL", "--json", str(tdir)],
                               capture_output=True, text=True, env=harbor_env())
            try:
                lint[label] = json.loads(p.stdout or "[]")
            except ValueError:
                lint[label] = {"rc": p.returncode, "stdout": p.stdout[-2000:], "stderr": p.stderr[-2000:]}
        receipt["lint"] = lint
        receipt["docker_runtime"] = "unvalidated (no Docker/Podman on ORCD; DR-010)"
    except HardStop as e:
        receipt["hard_stop"] = str(e)
        ck.add("hard_stop", False, str(e))
    finally:
        services.stop_all()
        receipt["finished_utc"] = utc()
        receipt["g1_passed"] = ck.passed and "hard_stop" not in receipt
        out = run_dir / "receipts" / "g1.json"
        out.write_text(json.dumps(receipt, indent=1, sort_keys=True, default=str))
        print(f"[g1] receipt {out} sha256={sha256_file(out)} passed={receipt['g1_passed']}", flush=True)
    return 0 if receipt["g1_passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
