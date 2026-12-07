"""G8 driver pieces on a rendered smoke task: T-H07 static scan, host-vs-container regrade, probe overlap count."""

from __future__ import annotations

import json
import shutil
from collections import Counter
from pathlib import Path

import pytest

pytest.importorskip("harbor")

from perturb_eval.harbor.g1 import bundle_for  # noqa: E402
from perturb_eval.harbor.g8 import host_regrade_trial, max_overlap, runtime_tree_sha256, scan_task  # noqa: E402
from perturb_eval.harbor.render import render_task  # noqa: E402
from perturb_eval.release_build import scorer_tree_sha256  # noqa: E402
from perturb_eval.scoring.episode_scorer import SCORER_VERSION  # noqa: E402
from perturb_eval.scoring.grader import grade  # noqa: E402

SIF, SHA = "/fake/perturb-eval-cpu-000000000000.sif", "0" * 64


def _task(tmp_path: Path) -> Path:
    td = tmp_path / "tasks" / "pe-g8test0001"
    render_task(td, bundle_for(td.name), "singularity", sif_path=SIF, sif_sha256=SHA)
    return td


def test_vendored_tree_hash_equals_the_scorer_tree_lock_construction(tmp_path):
    td = _task(tmp_path)
    assert runtime_tree_sha256(td / "tests" / "runtime" / "perturb_eval") == scorer_tree_sha256()


def test_scan_task_clean_then_each_violation_found(tmp_path):
    td = _task(tmp_path)
    lock = {SCORER_VERSION: scorer_tree_sha256()}
    seen: Counter = Counter()
    assert scan_task(td, SIF, SHA, lock, seen) == []
    assert scan_task(td, "/other.sif", SHA, lock, seen) == [f"image {SIF} is not the locked SIF"]
    (td / "environment").mkdir()
    (td / "environment" / "Dockerfile").write_text("FROM x\n")
    pr = scan_task(td, SIF, SHA, lock, seen)
    assert "forbidden path environment" in pr and "forbidden path environment/Dockerfile" in pr
    shutil.rmtree(td / "environment")
    sc = td / "tests" / "runtime" / "perturb_eval" / "scoring" / "episode_scorer.py"
    sc.write_text(sc.read_text() + "\n# tampered\n")
    assert any(p.startswith("vendored runtime tree") for p in scan_task(td, SIF, SHA, lock, seen))
    toml = td / "task.toml"
    toml.write_text(toml.read_text().replace('environment_mode = "separate"', 'environment_mode = "shared"'))
    assert "verifier mode shared" in scan_task(td, SIF, SHA, lock, seen)


def _trial(tmp_path: Path, td: Path) -> Path:
    tr = tmp_path / "job" / "pe-g8test0001__abc"
    arts = tr / "artifacts" / "logs" / "artifacts"
    arts.mkdir(parents=True)
    for f in ("execution.json", "submission.json"):
        shutil.copy(td / "solution" / f, arts / f)
    (tr / "result.json").write_text(json.dumps({"config": {"task": {"path": str(td)}}}))
    grade(td / "tests", arts, tr / "verifier")  # stands in for the container verifier
    return tr


def test_host_regrade_identical_then_tamper_detected(tmp_path):
    td = _task(tmp_path)
    tr = _trial(tmp_path, td)
    r = host_regrade_trial(tr)
    assert r["host"] == "graded" and all(r["identical"].values()) and r["container_reward"]
    rp = tr / "verifier" / "reward.json"
    rw = json.loads(rp.read_text())
    rw["reward"] = 0.5
    rp.write_text(json.dumps(rw, sort_keys=True))
    r2 = host_regrade_trial(tr)
    assert r2["identical"] == {"reward.json": False, "metrics.json": True, "per_query.jsonl": True}
    assert set(r2["diff"]) == {"reward.json"}


def test_max_overlap_counts_simultaneous_trials():
    per = [{"started": "2026-01-01T00:00:00Z", "finished": "2026-01-01T00:00:10Z"},
           {"started": "2026-01-01T00:00:05Z", "finished": "2026-01-01T00:00:15Z"},
           {"started": "2026-01-01T00:00:10Z", "finished": "2026-01-01T00:00:20Z"},  # starts as the first ends
           {"started": None, "finished": None}]
    assert max_overlap(per) == 2
