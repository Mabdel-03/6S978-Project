"""Predict-then-package (harbor/package.py, DR-003): the package phase replays only a ledger written under the exact
current system config and manifest (anything else is a hard stop), recomputes the agent's request id per rendered
task, and classifies every task as packaged (ledgered), declared_unsupported (a declared skip, never a trial) or infra
(service error / never requested: listed, not packaged)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from perturb_eval import release_build as rb
from perturb_eval.harbor import package as pk
from perturb_eval.harbor.render import parse_instruction_episode
from perturb_eval.hashing import request_id, sha256_obj
from perturb_eval.services.ledger import RequestLedger
from test_g4_release import QUIET, _synthetic_root  # noqa: E402


def _rendered(tmp_path):
    root = _synthetic_root(tmp_path)
    rb.assemble(root, "t1", ["S01"], **QUIET)
    s = rb.render_subset(root, "t1", backend="docker", families=["S01"], partitions=["test"], **QUIET)
    sub = Path(s["path"])
    return root, sub, json.loads((sub / "subset.json").read_text())["tasks"]


def test_classify_packaged_unsupported_infra(tmp_path):
    root, sub, tasks = _rendered(tmp_path)
    names = sorted(tasks)
    cfg, man = "c" * 64, "m" * 64

    def rid(tn):
        ep, _ = parse_instruction_episode((sub / tn / "instruction.md").read_text())
        return request_id(run_id="r1", system_config_sha256=cfg, model_manifest_sha256=man,
                          episode_public_sha256=sha256_obj(ep), view="full", draw_index=0)

    outcomes = {rid(names[1]): {"request_id": rid(names[1]), "status": "unsupported_interface", "code": None},
                rid(names[2]): {"request_id": rid(names[2]), "status": "service_error", "code": "engine_crashed"}}
    cls = pk.classify(tasks, sub, run_id="r1", cfg_sha=cfg, man_sha=man, view="full", draw=0, outcomes=outcomes,
                      ledger_ids={rid(names[0])})
    assert [cls[n]["class"] for n in names] == ["packaged", "declared_unsupported", "infra", "infra"]
    assert cls[names[2]]["code"] == "engine_crashed" and cls[names[3]]["status"] is None
    # a different draw or view is a different request: nothing packaged
    cls2 = pk.classify(tasks, sub, run_id="r1", cfg_sha=cfg, man_sha=man, view="full", draw=1, outcomes=outcomes,
                       ledger_ids={rid(names[0])})
    assert all(c["class"] == "infra" for c in cls2.values())


def test_predict_identity_and_outcome_precedence(tmp_path):
    run = tmp_path / "run"
    (run / "predict").mkdir(parents=True)
    with pytest.raises(pk.PackageHardStop):
        pk.predict_identity(run, "sys")
    s = {"system_config_sha256": "a" * 64, "model_manifest_sha256": "b" * 64, "config_engine": "vllm-chat"}
    (run / "predict" / "sys.1.json").write_text(json.dumps(s))
    (run / "predict" / "sys.2.json").write_text(json.dumps(s))
    assert pk.predict_identity(run, "sys")[:2] == ("a" * 64, "b" * 64)
    (run / "predict" / "sys.3.json").write_text(json.dumps({**s, "system_config_sha256": "z" * 64}))
    with pytest.raises(pk.PackageHardStop, match="disagree"):
        pk.predict_identity(run, "sys")
    (run / "predict" / "sys.1.requests.jsonl").write_text(json.dumps({"request_id": "q", "status": "service_error"})
                                                          + "\n")
    (run / "predict" / "sys.2.requests.jsonl").write_text(json.dumps({"request_id": "q", "status": "ok"}) + "\n")
    assert pk.request_outcomes(run, "sys")["q"]["status"] == "ok"  # a later success supersedes an infra failure
    led = RequestLedger(run / "ledger" / "sys", "w1")
    led.append(request_id="q", request_sha256="x", response={"status": "ok"}, engine="e", created_utc="t")
    assert pk.ledger_request_ids(run, "sys") == {"q"}


def test_receipt_dirs_are_unique_per_job_and_exclusive(tmp_path, monkeypatch):
    """Two packaging jobs of one run/system started in the same second once shared a receipt dir AND a replay-service
    name (token overwritten -> HTTP 401 for every trial of one job). Dirs now carry the job id and pid, are created
    exclusively, and the service name is derived from the dir."""
    import pytest

    from perturb_eval.harbor import package as pk

    monkeypatch.setattr(pk, "utc", lambda: "20261207T000000Z")
    monkeypatch.setenv("SLURM_JOB_ID", "111")
    a = pk.unique_out_dir(tmp_path / "harbor" / "sys")
    monkeypatch.setenv("SLURM_JOB_ID", "222")
    b = pk.unique_out_dir(tmp_path / "harbor" / "sys")
    assert a != b and a.name.startswith("20261207T000000Z-111-") and b.name.startswith("20261207T000000Z-222-")
    monkeypatch.setenv("SLURM_JOB_ID", "111")
    with pytest.raises(FileExistsError):  # same job, same pid, same second: refuse instead of sharing
        pk.unique_out_dir(tmp_path / "harbor" / "sys")
    src = (pk.__file__ and open(pk.__file__).read())
    assert 'name = f"replay-{a.system}-{out.name}"' in src and 'rec["n_trial_exceptions"] == 0' in src


def test_fixed_input_context_overflow_is_a_coverage_gap_not_a_model_failure(tmp_path):
    """Spec §9.7 / DR-045: a request whose every call the server refused for prompt + declared cap > native context is
    ``context_overflow`` (never a trial, never a zero), even though the refusal is in the ledger; a CW episode whose
    conversations mix refusal with model-controlled max_new_tokens exhaustion stays a packaged model failure."""
    run = tmp_path / "run"
    (run / "predict").mkdir(parents=True)
    led = RequestLedger(run / "ledger" / "sys", "w1")
    refused = {"status": "length_limit", "finish_reason": "context_overflow",
               "failure": {"code": "context_overflow", "detail": "prompt contains at least 16385 input tokens"}}
    mixed = {"status": "length_limit", "finish_reason": "mixed:context_overflow,length",
             "failure": {"code": "context_overflow", "detail": '{"conversation_status": {}}'}}
    budget = {"status": "length_limit", "finish_reason": "length", "failure": {"code": "max_new_tokens"}}
    for rid, resp in (("a", refused), ("b", mixed), ("c", budget), ("d", {"status": "ok"})):
        led.append(request_id=rid, request_sha256=rid, response=resp, engine="e", created_utc="t")
    rows = [{"request_id": "a", "status": "length_limit", "code": "context_overflow"},
            {"request_id": "b", "status": "length_limit", "code": "context_overflow"},
            {"request_id": "c", "status": "length_limit", "code": "max_new_tokens"},
            {"request_id": "d", "status": "ok", "code": None}]
    (run / "predict" / "sys.1.requests.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    outs = pk.request_outcomes(run, "sys")
    assert pk.context_gap_ids(run, "sys", outs) == {"a"}
    assert pk.is_context_gap({"response": refused}) and not pk.is_context_gap({"response": mixed})
    assert not pk.is_context_gap(None)

    root, sub, tasks = _rendered(tmp_path)
    names = sorted(tasks)
    cfg, man = "c" * 64, "m" * 64

    def rid(tn):
        ep, _ = parse_instruction_episode((sub / tn / "instruction.md").read_text())
        return request_id(run_id="r1", system_config_sha256=cfg, model_manifest_sha256=man,
                          episode_public_sha256=sha256_obj(ep), view="full", draw_index=0)

    r0, r1 = rid(names[0]), rid(names[1])
    outcomes = {r0: {"request_id": r0, "status": "length_limit", "code": "context_overflow"},
                r1: {"request_id": r1, "status": "length_limit", "code": "context_overflow"}}
    cls = pk.classify(tasks, sub, run_id="r1", cfg_sha=cfg, man_sha=man, view="full", draw=0, outcomes=outcomes,
                      ledger_ids={r0, r1}, gap_ids={r0})
    assert [cls[n]["class"] for n in names[:2]] == ["context_overflow", "packaged"]
