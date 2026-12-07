"""WP1 services: ledger, front-end core, mock engine, discovery, job-policy rendering (no network, no GPU)."""

from __future__ import annotations

import json
import os

import pytest

from perturb_eval.hashing import canonical_bytes, request_id, sha256_obj
from perturb_eval.schemas.service import PROTOCOL_VERSION, ServiceRequest
from perturb_eval.services import errors
from perturb_eval.services.app import FrontEnd, FrontEndConfig
from perturb_eval.services.discovery import read_token, write_token
from perturb_eval.services.engine import npz_bytes
from perturb_eval.services.ledger import LedgerConflict, LedgerCorrupt, RequestLedger, count_events
from perturb_eval.services.mock_engine import MockEngine
from perturb_eval.tasks.smoke import oracle_submission_obj, smoke_episode

MANIFEST = sha256_obj({"m": 1})
CONFIG = sha256_obj({"c": 1})
RUN = "run-test"


def _req(ep, *, draw=0, replay_only=False, bypass=False, manifest=MANIFEST, rid=None, timeout=30.0):
    eh = sha256_obj(ep)
    rid = rid or request_id(run_id=RUN, system_config_sha256=CONFIG, model_manifest_sha256=MANIFEST,
                            episode_public_sha256=eh, view="full", draw_index=draw)
    return ServiceRequest.model_validate({
        "protocol_version": PROTOCOL_VERSION, "request_id": rid, "run_id": RUN, "episode_public_hash": eh,
        "system_id": "mock", "model_manifest_hash": manifest, "episode": ep.model_dump(mode="json"),
        "instruction_sha256": "0" * 64,
        "budget": {"max_generated_tokens": 16, "max_calls": 1, "max_profile_draws": 1, "timeout_s": timeout},
        "seed": 1, "draw_index": draw, "view": "full", "profile_handles": [], "replay_only": replay_only,
        "bypass_ledger": bypass})


def _fe(tmp_path, mode="oracle"):
    ep = smoke_episode()
    tmp_path.mkdir(parents=True, exist_ok=True)
    answers = tmp_path / "answers.json"
    answers.write_text(json.dumps({ep.episode_id: oracle_submission_obj()}))
    cfg = FrontEndConfig(run_id=RUN, system_id="mock", system_config_sha256=CONFIG, model_manifest_sha256=MANIFEST,
                         token="t" * 64, run_dir=tmp_path / "run", writer="w1")
    return FrontEnd(cfg, MockEngine(mode, answers)), ep


def test_oracle_generate_then_replay(tmp_path):
    fe, ep = _fe(tmp_path)
    r1 = fe.handle(_req(ep))
    assert r1["status"] == "ok" and r1["served_from"] == "generated"
    assert r1["submission"]["profile_artifacts"][0]["path"] == "profiles/mock_delta.npz"
    h = r1["profiles"][0]["handle"]
    assert (tmp_path / "run" / "profiles" / h[:2] / f"{h}.npz").exists()
    r2 = fe.handle(_req(ep, replay_only=True))
    assert r2["served_from"] == "ledger_replay" and r2["submission"] == r1["submission"]
    assert count_events(tmp_path / "run" / "ledger") == 1


def test_replay_miss_is_service_error(tmp_path):
    fe, ep = _fe(tmp_path)
    r = fe.handle(_req(ep, replay_only=True))
    assert r["status"] == "service_error" and r["error_code"] == "ledger_miss_in_replay"


def test_live_audit_bypasses_ledger_and_records_equality(tmp_path):
    fe, ep = _fe(tmp_path)
    fe.handle(_req(ep))
    r = fe.handle(_req(ep, replay_only=False, bypass=True))
    assert r["served_from"] == "generated"
    lines = [json.loads(x) for x in fe.audit_path.read_text().splitlines()]
    assert lines[-1]["byte_equal"] is True
    assert count_events(tmp_path / "run" / "ledger") == 1


def test_manifest_and_request_id_contract(tmp_path):
    fe, ep = _fe(tmp_path)
    assert fe.handle(_req(ep, manifest=sha256_obj({"other": 1})))["error_code"] == "manifest_mismatch"
    assert fe.handle(_req(ep, rid="f" * 64))["error_code"] == "input_contract_mismatch"


@pytest.mark.parametrize("mode,status", [("malformed", "invalid_output"), ("schema_invalid", "invalid_output"),
                                         ("length_limit", "length_limit"), ("abstain", "abstained")])
def test_model_failures_are_typed_and_raw_preserved(tmp_path, mode, status):
    fe, ep = _fe(tmp_path, mode)
    r = fe.handle(_req(ep))
    assert r["status"] == status
    if status != "abstained":
        assert r["native_output_ref"] and (tmp_path / "run" / r["native_output_ref"]).exists()


def test_engine_crash_and_unsupported_are_not_model_failures(tmp_path):
    fe, ep = _fe(tmp_path, "crash")
    assert fe.handle(_req(ep))["error_code"] == "engine_crashed"
    fe2, _ = _fe(tmp_path / "u", "unsupported")
    assert fe2.handle(_req(ep))["status"] == "unsupported_interface"
    assert count_events(tmp_path / "run" / "ledger") == 0


def test_ledger_idempotent_conflict_torn_and_corrupt(tmp_path):
    led = RequestLedger(tmp_path / "sys", "w1")
    led.append(request_id="a" * 64, request_sha256="0" * 64, response={"x": 1}, engine="e", created_utc="t")
    led.append(request_id="a" * 64, request_sha256="0" * 64, response={"x": 1}, engine="e", created_utc="t2")
    assert len(led) == 1
    with pytest.raises(LedgerConflict):
        led.append(request_id="a" * 64, request_sha256="0" * 64, response={"x": 2}, engine="e", created_utc="t")
    with open(led.path, "ab") as f:
        f.write(b'{"request_id": "torn')  # killed writer, never acknowledged
    assert len(RequestLedger(tmp_path / "sys", "w2")) == 1
    lines = led.path.read_bytes().split(b"\n")
    rec = json.loads(lines[0])
    rec["response"] = {"x": 9}
    (tmp_path / "sys" / "w3.jsonl").write_bytes(canonical_bytes(rec) + b"\n")
    with pytest.raises(LedgerCorrupt):
        RequestLedger(tmp_path / "sys", "w4")


def test_npz_bytes_deterministic_and_safe(tmp_path):
    import numpy as np

    from perturb_eval.scoring.safeio import load_npz_safe

    a = {"genes": np.array(["A", "B"], dtype="U"), "values": np.array([0.5, -1.0], dtype=np.float32)}
    b1, b2 = npz_bytes(a), npz_bytes(a)
    assert b1 == b2
    p = tmp_path / "x.npz"
    p.write_bytes(b1)
    genes, values, _ = load_npz_safe(p)
    assert genes.tolist() == ["A", "B"]
    with pytest.raises(ValueError):
        npz_bytes({"genes": np.array([object()], dtype=object), "values": np.zeros(1)})


def test_token_file_mode_enforced(tmp_path):
    p = tmp_path / "s" / "x.token"
    tok = write_token(p)
    assert read_token(p) == tok
    os.chmod(p, 0o644)
    with pytest.raises(PermissionError):
        read_token(p)


def test_every_agent_exception_class_is_in_the_no_reward_policy():
    import inspect

    classes = [c for _, c in inspect.getmembers(errors, inspect.isclass)
               if issubclass(c, errors.PerturbEvalAgentError)]
    assert len(classes) >= 6
    for c in classes:
        assert c.__name__ in errors.INFRA_EXCEPTION_NAMES


@pytest.mark.harbor
def test_job_yaml_policy_validates_with_pinned_harbor(tmp_path):
    from perturb_eval.harbor.jobs import agent_entry, job_config, validate_job

    ag = agent_entry(service="s", services_file="/x/services.json", system_id="mock", system_config_sha256=CONFIG,
                     model_manifest_sha256=MANIFEST, run_id=RUN)
    cfg = job_config(job_name="j", jobs_dir=tmp_path, dataset_path=tmp_path, agents=[ag], image_cache_dir=tmp_path)
    assert validate_job(cfg) == []
    from harbor.models.trial.error_policy import policy_for
    from harbor.models.job.config import JobConfig

    jc = JobConfig.model_validate(cfg)
    for name in ("AgentTimeoutError", "PredictionServiceUnavailable", "RuntimeError"):
        pol = policy_for(name, jc.override_error_policy.get(name))
        assert pol.should_grade is False and pol.has_valid_reward is False and pol.should_retry is False


@pytest.mark.harbor
def test_agent_options_parse_and_live_audit_rate():
    from perturb_eval.harbor.agent import PerturbEvalOptions, live_audit_selected

    o = PerturbEvalOptions.model_validate({"service": "s", "services_file": "/x", "system_id": "m",
                                           "system_config_sha256": CONFIG, "model_manifest_sha256": MANIFEST,
                                           "run_id": RUN, "draw_index": "2"})
    assert o.draw_index == 2 and o.mode == "replay"
    with pytest.raises(Exception):
        PerturbEvalOptions.model_validate({**o.model_dump(), "bogus": 1})
    ids = [sha256_obj({"i": i}) for i in range(20000)]
    rate = sum(live_audit_selected(r, 0.02) for r in ids) / len(ids)
    assert 0.015 < rate < 0.025
    assert all(live_audit_selected(r, 1.0) for r in ids[:50])
    assert not any(live_audit_selected(r, 0.0) for r in ids[:50])


def _reg_worker(args):
    from perturb_eval.services.discovery import ServiceEntry, register_service

    path, i = args
    register_service(path, f"svc-{i}", ServiceEntry(
        url=f"http://127.0.0.1:{20000 + 10 * i}", token_file="/x/t", system_id="mock", system_config_sha256="a" * 64,
        model_manifest_sha256="b" * 64, run_dir="/x", host="h", pid=1000 + i, started_utc="2026-12-06T00:00:00Z"))


def test_concurrent_registration_loses_nothing_and_unregister_is_owner_only(tmp_path):
    import multiprocessing as mp

    from perturb_eval.services.discovery import read_services, unregister_service

    path = tmp_path / "services.json"
    with pytest.raises(FileNotFoundError):
        read_services(path)
    with mp.get_context("spawn").Pool(10) as pool:
        pool.map(_reg_worker, [(path, i) for i in range(10)])
    reg = read_services(path)
    assert sorted(reg) == sorted(f"svc-{i}" for i in range(10))
    unregister_service(path, "svc-3", pid=999)  # not the owner: kept
    assert "svc-3" in read_services(path)
    unregister_service(path, "svc-3", pid=1003)
    assert "svc-3" not in read_services(path) and len(read_services(path)) == 9
    with pytest.raises(ValueError):
        unregister_service(path, "../x", pid=1)
