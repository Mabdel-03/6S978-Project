"""T-COLLECT-01/02, T-LEAK-08 and planner rules on a synthetic plumbing release.

plan -> rendered Harbor jobs + expected ledger (capability-unsupported cells kept with a reason; max_retries 0;
n_attempts 1; DNAH_RESUME_FILTER=""), then fabricated Harbor trial dirs scored by the REAL verifier bundle ->
collect_run: every expected row exactly once, absent trials explicit `missing`, host rescoring == sandbox,
tampered rewards detected, trials outside the ledger counted, resumed duplicates resolved to the latest copy;
smoke_gate fails on each defect and passes on a clean run.
"""
import base64
import json
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from dnaharness import config
from dnaharness.bm.regmech.collect import collect_run
from dnaharness.bm.regmech.contracts import ContractError
from dnaharness.bm.regmech.harbor_export import RegMechReleaseWriter
from dnaharness.bm.regmech.planner import REPO, render_plan, runs_root, supported, load_caps
from dnaharness.bm.regmech.release import episodes_for
from dnaharness.bm.regmech.smoke import smoke_gate

CONDS = ["sanity_json", "b_missing_raw", "b_missing_native"]
REL = {"name": "tc_v1", "tier": "smoke", "seed": 3, "b_split": "dev", "n_b_families": 2, "n_default": 1,
       "days": [3], "conditions": CONDS}


@pytest.fixture(scope="module")
def plumb(synth, conditions):
    with RegMechReleaseWriter("regmech-smoke", "tc_v1", "plumbing", "plumbing", conditions,
                              sif="/nonexistent/test.sif", provenance={"test": True}) as w:
        for ep in episodes_for(REL, conditions, synth):
            w.add(ep)
        w.close()
    root = Path(config.path("datasets")) / "bm-regmech-smoke" / "tc_v1"
    rows = [json.loads(x) for x in (root / "_meta" / "index.jsonl").read_text().splitlines()]
    return root, rows


def _plan(tmp_path, name, cells, **kw):
    p = tmp_path / f"{name}.yaml"
    p.write_text(yaml.safe_dump({"name": name, "purpose": "plumbing", "release": "bm-regmech-smoke/tc_v1",
                                 "cells": cells, **kw}))
    return str(p)


def _ledger(run_id):
    return [json.loads(x) for x in (runs_root() / run_id / "expected_ledger.jsonl").read_text().splitlines()]


def test_capability_rules(conditions):
    caps = load_caps()
    nat = {**conditions["b_missing_native"], "condition_id": "b_missing_native"}
    assert supported("mock-text", nat, caps) == (False, "no_native_dna_interface")
    assert supported("mock-native", nat, caps) == (True, None)
    assert supported(None, nat, caps) == (True, None)
    assert supported("not-a-model", nat, caps)[1] == "model_not_in_capability_registry"
    panel_min = {**conditions["b_panel_raw"], "answer_protocol": "regmech.answer_min.v1", "condition_id": "x"}
    assert supported("qwen3-1.7b", panel_min, caps) == (False, "min_protocol_single_primitive")
    assert supported("bioreason-1.7b", {**conditions["b_missing_raw"], "condition_id": "b_missing_raw"},
                     caps)[1] == "declared_conditions_only"


def test_render_plan_ledger_and_jobs(plumb, tmp_path):
    root, rows = plumb
    n = {c: sum(r["condition"] == c for r in rows) for c in CONDS}
    plan = _plan(tmp_path, "tc_render", [{"arm": "oracle"}, {"arm": "nop"},
                                         {"arm": "regmech_direct", "model": "mock-text"},
                                         {"arm": "regmech_direct", "model": "mock-native"}],
                 attempts=2, policy="regmech_greedy")
    man = render_plan(plan)
    led = _ledger(man["run_id"])
    # plumbing: 2 entries x all tasks; mock-native: 2 attempts x all tasks; mock-text: 2 attempts x non-native
    n_all = sum(n.values())
    assert sum(r["expected"] and r["arm"] in ("oracle", "nop") for r in led) == 2 * n_all
    assert sum(r["expected"] and r["model"] == "mock-native" for r in led) == 2 * n_all
    assert sum(r["expected"] and r["model"] == "mock-text" for r in led) == 2 * (n_all - n["b_missing_native"])
    uns = [r for r in led if not r["expected"]]
    assert len(uns) == 2 * n["b_missing_native"] and man["n_unsupported"] == len(uns)
    assert {r["unsupported_reason"] for r in uns} == {"no_native_dna_interface"}
    assert all(r["job"] is None for r in uns)
    keys = [(r["job"], r["label"], r["task_name"]) for r in led if r["expected"]]
    assert len(keys) == len(set(keys))                                   # one row per task x agent entry
    for j in man["jobs"]:
        hc = yaml.safe_load((Path(j["job_dir"]) / "harbor_config.yaml").read_text())
        assert hc["retry"]["max_retries"] == 0 and hc["n_attempts"] == 1
        # T-LEAK-08: the sandbox-facing datasets are condition dirs; _meta (gold) is never a dataset path
        for d in hc["datasets"]:
            assert "_meta" not in d["path"] and Path(d["path"]).parent == root
        text = (Path(j["job_dir"]) / "harbor_config.yaml").read_text()
        assert "index.jsonl" not in text and "secrets" not in text
        if j["model"] == "mock-native":
            ags = [a for a in hc["agents"] if a.get("import_path", "").endswith("RegMechDirectAgent")]
            assert sorted(a["kwargs"]["attempt_index"] for a in ags) == [0, 1]
            assert {a["kwargs"]["policy"] for a in ags} == {"regmech_greedy"}
    alloc = (runs_root() / man["run_id"] / "allocations.sh").read_text()
    assert 'export DNAH_RESUME_FILTER=""' in alloc and f'cd "{REPO}"' in alloc
    assert alloc.count("REGMECH_MOCK_GATEWAY=1 sbatch") == 2


def test_purpose_guards(plumb, tmp_path):
    p = tmp_path / "bad.yaml"
    p.write_text(yaml.safe_dump({"name": "bad", "purpose": "eval", "release": "bm-regmech-smoke/tc_v1",
                                 "cells": [{"arm": "oracle"}]}))
    with pytest.raises(ContractError, match="frozen"):
        render_plan(str(p))
    p.write_text(yaml.safe_dump({"name": "bad", "purpose": "dev", "release": "bm-regmech-smoke/tc_v1",
                                 "cells": [{"arm": "oracle"}]}))
    with pytest.raises(ContractError, match="purpose"):
        render_plan(str(p))


# ------------------------------------------------------------------------------------- fabricated trials

def _oracle_bytes(task_dir: Path) -> bytes:
    return base64.b64decode((task_dir / "solution" / "solve.sh").read_text().strip().split()[-1])


def _verify(task_dir: Path, trial: Path, answer):
    """Run the task's real verifier bundle with /logs -> the trial dir (agent/, verifier/)."""
    work = trial / "_tests"
    work.mkdir(parents=True)
    (work / "score.py").write_text((task_dir / "tests" / "score.py").read_text().replace("/logs/", str(trial) + "/"))
    for f in ("regmech_scoring.py", "gold.json"):
        (work / f).write_bytes((task_dir / "tests" / f).read_bytes())
    (trial / "agent").mkdir(exist_ok=True)
    if answer is not None:
        (trial / "agent" / "answer.txt").write_bytes(answer)
    r = subprocess.run([sys.executable, "-I", "-B", str(work / "score.py")], capture_output=True, text=True,
                       timeout=60)
    assert r.returncode == 0, r.stderr


def _trial(job_dir: Path, root: Path, row: dict, agent: dict, answer, suffix="aaaa", finished="2026-12-05T10:00:00",
           run_meta=None):
    t = job_dir / f"{row['task_name']}__{suffix}"
    t.mkdir(parents=True)
    _verify(root / row["condition"] / row["task_name"], t, answer)
    (t / "result.json").write_text(json.dumps({"task_name": f"dnaharness/{row['task_name']}",
                                               "config": {"agent": agent}, "exception_info": None,
                                               "finished_at": finished}))
    if run_meta is not None:
        (t / "agent" / "regmech_run.json").write_text(json.dumps(run_meta))
    return t


ORACLE = {"name": "oracle", "import_path": None, "model_name": None, "kwargs": {}}
NOP = {"name": "nop", "import_path": None, "model_name": None, "kwargs": {}}


def test_collect_and_smoke_gate(plumb, tmp_path):
    root, rows = plumb
    man = render_plan(_plan(tmp_path, "tc_collect", [{"arm": "oracle"}, {"arm": "nop"}]))
    job = Path(man["jobs"][0]["job_dir"])
    led = [r for r in _ledger(man["run_id"]) if r["expected"]]
    by_task = {r["task_name"]: r for r in rows}
    oracle_rows = [by_task[r["task_name"]] for r in led if r["arm"] == "oracle"]
    nop_rows = [by_task[r["task_name"]] for r in led if r["arm"] == "nop"]
    for r in oracle_rows[1:]:
        _trial(job, root, r, ORACLE, _oracle_bytes(root / r["condition"] / r["task_name"]))
    for r in nop_rows:
        _trial(job, root, r, NOP, None, suffix="nnnn")
    # a resumed older copy of a finished trial (worse answer, earlier finished_at) must lose to the latest
    _trial(job, root, oracle_rows[1], ORACLE, b"garbage", suffix="old0", finished="2026-12-05T09:00:00")
    # a trial outside the ledger
    _trial(job, root, oracle_rows[2], {"name": "mystery", "import_path": None, "kwargs": {}}, None, suffix="xxxx")
    res = collect_run(man["run_id"])
    tr = res["trials"]
    assert len(tr) == len(led)                                          # T-COLLECT-01: exactly one per row
    miss = [t for t in tr if t["execution_status"] == "missing"]
    assert len(miss) == 1 and miss[0]["task_name"] == oracle_rows[0]["task_name"]
    assert res["summary"]["n_not_in_ledger"] == 1
    done = [t for t in tr if t["execution_status"] == "completed"]
    assert all(t["host_sandbox_agree"] for t in done)                   # T-COLLECT-02: host == sandbox
    o1 = next(t for t in tr if t["task_name"] == oracle_rows[1]["task_name"] and t["adapter_id"] == "oracle")
    assert o1["reward"] == 1.0 and o1["trial_dir"].endswith("__aaaa")
    assert all(t["reward"] == 0.0 and t["parse_status"] == "absent" for t in tr if t["adapter_id"] == "nop")
    assert (runs_root() / man["run_id"] / "trials.jsonl").exists()
    g = smoke_gate(man["run_id"])
    assert not g["passed"]
    assert any(f.startswith("missing:") for f in g["failures"])
    assert any("outside the ledger" in f for f in g["failures"])
    # repair: add the missing trial, drop the stray one -> passes
    _trial(job, root, oracle_rows[0], ORACLE, _oracle_bytes(root / oracle_rows[0]["condition"] /
                                                            oracle_rows[0]["task_name"]))
    import shutil
    shutil.rmtree(job / f"{oracle_rows[2]['task_name']}__xxxx")
    g = smoke_gate(man["run_id"])
    assert g["passed"], g["failures"]
    # tamper with a sandbox reward -> host/sandbox disagreement is caught
    rp = job / f"{oracle_rows[1]['task_name']}__aaaa" / "verifier" / "reward.json"
    rw = json.loads(rp.read_text())
    rw["reward"] = 0.5
    rp.write_text(json.dumps(rw))
    g = smoke_gate(man["run_id"])
    assert not g["passed"] and any("oracle not 1/valid/agree" in f for f in g["failures"])


def test_direct_serving_mismatch_fails_gate(plumb, tmp_path):
    root, rows = plumb
    man = render_plan(_plan(tmp_path, "tc_direct", [{"arm": "regmech_direct", "model": "mock-text"}],
                            policy="regmech_greedy", conditions=["sanity_json"]))
    job = Path(man["jobs"][0]["job_dir"])
    led = [r for r in _ledger(man["run_id"]) if r["expected"]]
    assert led and {r["condition"] for r in led} == {"sanity_json"}
    by_task = {r["task_name"]: r for r in rows}
    for i, r in enumerate(led):
        row = by_task[r["task_name"]]
        agent = {"name": "regmech-direct", "model_name": "mock-text",
                 "import_path": "dnaharness.harbor_ext.regmech_agents:RegMechDirectAgent",
                 "kwargs": {"label": r["label"], "attempt_index": r["attempt_index"]}}
        ok = i > 0
        meta = {"status": "completed", "serving_checks": {"seed": True, "slots": True, "policy": ok},
                "serving_mismatch": not ok, "dnaharness": {"seed": 1, "prompt_fingerprint": "f" * 64},
                "gateway_usage": {"prompt_tokens": 10, "completion_tokens": 5}, "t_start": 0.0, "t_end": 1.0}
        _trial(job, root, row, agent, _oracle_bytes(root / row["condition"] / row["task_name"]),
               suffix=f"d{i:03d}", run_meta=meta)
    g = smoke_gate(man["run_id"])
    assert not g["passed"]
    assert sum("serving mismatch" in f for f in g["failures"]) == 1


def test_infra_retry_archives_then_links(plumb, tmp_path):
    from dnaharness.bm.regmech.retry import archive_root, load_retries, retry_infra
    root, rows = plumb
    man = render_plan(_plan(tmp_path, "tc_retry", [{"arm": "oracle"}], conditions=["sanity_json"]))
    job = Path(man["jobs"][0]["job_dir"])
    led = [r for r in _ledger(man["run_id"]) if r["expected"]]
    by_task = {r["task_name"]: r for r in rows}
    r0 = by_task[led[0]["task_name"]]
    # first attempt: an infrastructure failure (no verifier result)
    bad = job / f"{r0['task_name']}__env0"
    bad.mkdir(parents=True)
    (bad / "result.json").write_text(json.dumps({
        "task_name": f"dnaharness/{r0['task_name']}", "config": {"agent": ORACLE}, "finished_at": "2026-12-05T08:00:00",
        "exception_info": {"exception_type": "AddTestsDirError", "exception_message": "Failed to add tests"}}))
    for r in led[1:]:
        rr = by_task[r["task_name"]]
        _trial(job, root, rr, ORACLE, _oracle_bytes(root / rr["condition"] / rr["task_name"]))
    res = collect_run(man["run_id"])
    st = {t["task_name"]: t["execution_status"] for t in res["trials"]}
    assert st[r0["task_name"]] == "environment_error"
    # a completed answer is never eligible; the env error is archived (moved, not deleted)
    dry = retry_infra(man["run_id"], dry_run=True)
    assert dry["n_rows"] == 1 and bad.exists()
    out = retry_infra(man["run_id"])
    assert out["n_rows"] == 1 and out["by_status"] == {"environment_error": 1} and not bad.exists()
    arch = archive_root(man["run_id"]) / job.name / bad.name
    assert (arch / "result.json").exists()
    alloc = Path(out["allocations"]).read_text()
    assert 'export DNAH_RESUME_FILTER=""' in alloc and str(job) in alloc
    assert load_retries(man["run_id"])[0]["archived_to"] == str(arch)
    # the resumed job produces the trial again -> linked to its archived predecessor
    _trial(job, root, r0, ORACLE, _oracle_bytes(root / r0["condition"] / r0["task_name"]), suffix="new1")
    res = collect_run(man["run_id"])
    t0 = next(t for t in res["trials"] if t["task_name"] == r0["task_name"])
    assert t0["execution_status"] == "completed" and t0["reward"] == 1.0 and t0["host_sandbox_agree"]
    assert t0["retry_index"] == 1 and t0["retry_of"] == str(arch)
    assert retry_infra(man["run_id"])["n_rows"] == 0              # nothing left to retry
    assert smoke_gate(man["run_id"])["passed"]


def test_plan_knobs_per_model():
    """max_tasks_per_job / n_concurrent_trials: a scalar applies to every model; a dict is per model with a default."""
    from dnaharness.bm.regmech.planner import per_model
    assert per_model({"max_tasks_per_job": 900}, "max_tasks_per_job", "qwen3-32b", 4000) == 900
    p = {"max_tasks_per_job": {"default": 2400, "qwen3-32b": 1600}}
    assert per_model(p, "max_tasks_per_job", "qwen3-32b", 4000) == 1600
    assert per_model(p, "max_tasks_per_job", "qwen3-1.7b", 4000) == 2400
    assert per_model(p, "max_tasks_per_job", None, 4000) == 2400
    assert per_model({"max_tasks_per_job": {"qwen3-32b": 1}}, "max_tasks_per_job", "x", 4000) == 4000
    assert per_model({}, "n_concurrent_trials", "x", 16) == 16
