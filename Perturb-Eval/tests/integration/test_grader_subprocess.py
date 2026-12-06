"""Verifier contract exercised exactly as Harbor runs it: `python3 -I -B tests/grade.py` on a rendered tree."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from perturb_eval.harbor.render import TaskBundle, parse_instruction_episode, render_task, roundtrip_check
from perturb_eval.tasks import smoke


def _bundle() -> TaskBundle:
    sb = smoke.smoke_bundle()
    return TaskBundle("pe-smoke0000001", sb.episode, sb.gold, sb.oracle_submission, sb.oracle_execution,
                      {"profile": "smoke"})


def _render(tmp: Path, backend: str = "singularity") -> Path:
    t = tmp / "task"
    render_task(t, _bundle(), backend, sif_path="/nonexistent/pe.sif", sif_sha256="0" * 64)
    return t


def _grade(task: Path, artifacts: Path, out: Path) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, "-I", "-B", str(task / "tests" / "grade.py"), str(task / "tests"),
                           str(artifacts), str(out)], capture_output=True, text=True,
                          env={"PATH": os.environ.get("PATH", "")})


def _stage(tmp: Path, sub: bytes | None, env: bytes | None) -> Path:
    a = tmp / "artifacts"
    a.mkdir()
    if sub is not None:
        (a / "submission.json").write_bytes(sub)
    if env is not None:
        (a / "execution.json").write_bytes(env)
    return a


def test_oracle_round_trip(tmp_path):
    t = _render(tmp_path)
    a = _stage(tmp_path, (t / "solution/submission.json").read_bytes(), (t / "solution/execution.json").read_bytes())
    r = _grade(t, a, tmp_path / "out")
    assert r.returncode == 0, r.stderr
    rew = json.loads((tmp_path / "out" / "reward.json").read_text())
    assert rew["reward"] == 1.0 and rew["query_coverage"] == 1.0
    assert (tmp_path / "out" / "per_query.jsonl").exists()


def test_nop_valid_zero(tmp_path):
    t = _render(tmp_path)
    a = _stage(tmp_path, None, None)
    r = _grade(t, a, tmp_path / "out")
    assert r.returncode == 0
    rew = json.loads((tmp_path / "out" / "reward.json").read_text())
    assert rew == {"reward": 0.0, "valid_submission": 0.0, "query_coverage": 0.0, "n_eligible": 1.0}


def test_hash_mismatch_refuses_reward(tmp_path):
    t = _render(tmp_path)
    sub = smoke.submission_bytes(smoke.variant_submission("wrong"))
    a = _stage(tmp_path, sub, (t / "solution/execution.json").read_bytes())  # envelope hashes the oracle bytes
    r = _grade(t, a, tmp_path / "out")
    assert r.returncode == 3 and not (tmp_path / "out" / "reward.json").exists()


def test_in_progress_refuses_reward(tmp_path):
    t = _render(tmp_path)
    env = json.loads((t / "solution/execution.json").read_text())
    env.update(status="in_progress", submission=None)
    a = _stage(tmp_path, None, json.dumps(env).encode())
    r = _grade(t, a, tmp_path / "out")
    assert r.returncode == 3 and not (tmp_path / "out" / "reward.json").exists()


def test_symlinked_submission_is_model_failure(tmp_path):
    t = _render(tmp_path)
    a = _stage(tmp_path, None, (t / "solution/execution.json").read_bytes())
    real = tmp_path / "elsewhere.json"
    real.write_bytes((t / "solution/submission.json").read_bytes())
    (a / "submission.json").symlink_to(real)
    r = _grade(t, a, tmp_path / "out")
    assert r.returncode == 0
    rew = json.loads((tmp_path / "out" / "reward.json").read_text())
    assert rew["valid_submission"] == 0.0 and rew["reward"] == 0.0


def test_model_failure_envelope_valid_zero(tmp_path):
    t = _render(tmp_path)
    env = json.loads((t / "solution/execution.json").read_text())
    env.update(status="invalid_output", submission=None, oracle=False, served_from="generated",
               raw_output_ref="raw/abc.txt", raw_output_sha256="1" * 64)
    a = _stage(tmp_path, None, json.dumps(env).encode())
    r = _grade(t, a, tmp_path / "out")
    assert r.returncode == 0
    m = json.loads((tmp_path / "out" / "metrics.json").read_text())
    assert m["status"] == "invalid_output" and m["reward"] == 0.0


def test_tampered_private_episode_refuses(tmp_path):
    t = _render(tmp_path)
    ep = json.loads((t / "tests/episode.json").read_text())
    ep["queries"][0]["equivalence_margin"] = 0.5
    (t / "tests/episode.json").write_text(json.dumps(ep))
    a = _stage(tmp_path, (t / "solution/submission.json").read_bytes(), (t / "solution/execution.json").read_bytes())
    r = _grade(t, a, tmp_path / "out")
    assert r.returncode == 3


def test_instruction_carries_hashed_public_episode(tmp_path):
    t = _render(tmp_path)
    ep, sha = parse_instruction_episode((t / "instruction.md").read_text())
    assert ep == smoke.smoke_episode()
    text = (t / "instruction.md").read_text()
    assert "gold" not in text and "label_state" not in text


def test_singularity_tree_has_no_dockerfiles_or_env_files(tmp_path):
    t = _render(tmp_path)
    assert not list(t.rglob("Dockerfile")) and not (t / "environment").exists()


@pytest.mark.parametrize("backend", ["singularity", "docker"])
def test_task_toml_round_trip(tmp_path, backend):
    pytest.importorskip("harbor")
    t = _render(tmp_path, backend)
    from perturb_eval.harbor.render import task_toml_docker, task_toml_singularity
    b = _bundle()
    if backend == "singularity":
        text, decl = task_toml_singularity(b, "/nonexistent/pe.sif", "0" * 64, 3600.0, 300.0)
    else:
        text, decl = task_toml_docker(b, 3600.0, 300.0)
    assert (t / "task.toml").read_text() == text
    assert roundtrip_check(text, decl) == []
