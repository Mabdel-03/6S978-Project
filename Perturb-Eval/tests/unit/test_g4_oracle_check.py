"""G4 Harbor oracle check (harbor/oracle_check.evaluate): the release scope comes from metrics.json (reward.json holds
finite scalars only); every rendered task needs exactly one passing oracle trial in separate-verifier mode; nop must
end as missing_submission with reward 0 and valid_submission 0; protocol-only episodes pass on a valid submission."""

from __future__ import annotations

import json

from perturb_eval.harbor.oracle_check import evaluate


def _trial(tmp_path, task, agent="oracle", reward=1.0, scope="objective", valid=1.0, exc=None, status="ok",
           mode="separate"):
    d = tmp_path / f"{task}-{agent}"
    (d / "verifier").mkdir(parents=True)
    (d / "verifier" / "metrics.json").write_text(json.dumps({"reward_scope": scope, "status": status}))
    rf = {"reward": reward, "valid_submission": valid, "query_coverage": 1.0}
    return {"task": f"perturb-eval/{task}", "agent": agent, "exception": exc, "reward_file": rf,
            "rewards": {"reward": reward}, "metrics_status": status, "verifier_mode": mode, "dir": str(d),
            "reward_sha256": "x"}


def test_all_pass_including_protocol_only_and_nop(tmp_path):
    tasks = {"pe-a": "e1", "pe-b": "e2"}
    ts = [_trial(tmp_path, "pe-a"), _trial(tmp_path, "pe-b", reward=0.0, scope="protocol_only"),
          _trial(tmp_path, "pe-a", "nop", 0.0, valid=0.0, status="missing_submission"),
          _trial(tmp_path, "pe-b", "nop", 0.0, valid=0.0, status="missing_submission")]
    r = evaluate(tasks, ts)
    assert r["passed"] and r["reward_scopes"] == {"objective": 1, "protocol_only": 1} and r["n_nop"] == 2


def test_failures_are_caught(tmp_path):
    tasks = {"pe-a": "e1", "pe-b": "e2", "pe-c": "e3"}
    ts = [_trial(tmp_path, "pe-a", reward=0.5), _trial(tmp_path, "pe-b", exc="AgentTimeoutError")]
    r = evaluate(tasks, ts)
    assert not r["passed"] and r["n_oracle_failures"] == 2 and r["missing_tasks"] == ["pe-c"]
    ts2 = [_trial(tmp_path / "x", "pe-a", mode="shared"),
           _trial(tmp_path / "x", "pe-a", "nop", 0.0, valid=1.0, status="missing_submission")]
    r2 = evaluate({"pe-a": "e1"}, ts2)
    assert not r2["passed"] and r2["nop_failures"] == ["perturb-eval/pe-a"]
    missing_metrics = _trial(tmp_path / "y", "pe-a")
    (tmp_path / "y" / "pe-a-oracle" / "verifier" / "metrics.json").unlink()
    assert evaluate({"pe-a": "e1"}, [missing_metrics])["n_oracle_failures"] == 1
