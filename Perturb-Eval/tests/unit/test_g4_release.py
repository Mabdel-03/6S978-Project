"""G4 release assembly and Harbor rendering (release_build).

- The vendored grader tree is locked per SCORER_VERSION (a scorer change without a bump fails here).
- Assembly validates every record, oracle-grades every episode through the real verifier, copies only referenced
  public assets after checking their bytes, and is immutable (identical re-run = noop, changed content = conflict).
- Stale gold, oracle failures and asset hash mismatches are hard stops.
- Rendering verifies the release merkle, writes opaque task names, and each rendered oracle grades 1.0 with the
  rendered tests (P04 included: vector gold + oracle profile artifacts)."""

from __future__ import annotations

import io
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from perturb_eval import release_build as rb
from perturb_eval.data.effects import LabelPolicy
from perturb_eval.harbor.render import parse_instruction_episode
from perturb_eval.hashing import sha256_bytes
from perturb_eval.release import ReleaseConflictError
from perturb_eval.schemas.episode import Episode
from perturb_eval.scoring.grader import grade
from perturb_eval.tasks.build import synthetic_phase
from perturb_eval.tasks.common import TaskRecord
from perturb_eval.tasks.measured import gold_p04, gold_p04_arrays, p04_n_affected, public_p04

QUIET = dict(log=lambda *a, **k: None)


def test_scorer_tree_is_locked_for_this_version():
    assert rb.check_scorer_lock() == rb.scorer_tree_sha256()
    names = {f.name for f in rb.scorer_tree_files()}
    assert {"episode_scorer.py", "grader.py", "gold.py", "hashing.py"} <= names and "export.py" not in names


def _synthetic_root(tmp_path: Path) -> Path:
    root = tmp_path / "pe"
    synthetic_phase(root, ["S01"], {"dev": 4, "test": 4})
    return root


def _grade_rendered(task_dir: Path, out: Path) -> dict:
    return grade(task_dir / "tests", task_dir / "solution", out)  # solution/ holds the oracle envelope + submission


def test_assemble_render_and_immutability(tmp_path):
    root = _synthetic_root(tmp_path)
    r = rb.assemble(root, "t1", ["S01"], **QUIET)
    assert r["status"] == "written"
    fam = r["families"]["S01"]
    assert fam["n_episodes"] == 8 and fam["partitions"] == {"dev": 4, "test": 4}
    assert fam["oracle"]["objective_1.0"] + fam["oracle"]["protocol_only"] == 8 and fam["oracle"]["objective_1.0"] > 0
    rel = root / "releases" / "t1"
    info = json.loads((rel / "release.json").read_text())
    assert info["scorer_tree_sha256"] == rb.scorer_tree_sha256() and "created_utc" not in info
    assert rb.assemble(root, "t1", ["S01"], **QUIET)["status"] == "noop"
    meta = root / "derived" / "tasks" / "v0.1.0" / "S01" / "index" / "meta.jsonl"
    rows = meta.read_text().splitlines()
    rows[0] = json.dumps({**json.loads(rows[0]), "extra_stratum": "x"})
    meta.write_text("\n".join(rows) + "\n")
    with pytest.raises(ReleaseConflictError):
        rb.assemble(root, "t1", ["S01"], **QUIET)

    s = rb.render_subset(root, "t1", backend="docker", families=["S01"], partitions=["test"], **QUIET)
    assert s["status"] == "written" and s["n_tasks"] == 4
    sub = json.loads((Path(s["path"]) / "subset.json").read_text())
    assert len(sub["tasks"]) == 4
    for tn, eid in sub["tasks"].items():
        td = Path(s["path"]) / tn
        assert tn.startswith("pe-") and eid not in tn
        ep, _ = parse_instruction_episode((td / "instruction.md").read_text())
        assert ep.episode_id == eid
        rew = _grade_rendered(td, tmp_path / "g" / tn)
        assert rew["valid_submission"] == 1.0
    with pytest.raises(rb.ReleaseHardStop):
        rb.render_subset(root, "t1", backend="docker", families=["S01"], partitions=["test"],
                         episode_ids=["not-an-episode"], subset="bad", **QUIET)
    # a tampered release is refused before anything is rendered
    victim = rel / "index" / "S01" / "meta.jsonl"
    victim.write_text(victim.read_text() + "\n")
    with pytest.raises(ReleaseConflictError):
        rb.render_subset(root, "t1", backend="docker", families=["S01"], partitions=["dev"], **QUIET)


def test_stale_gold_and_oracle_failure_are_hard_stops(tmp_path, monkeypatch):
    root = _synthetic_root(tmp_path)
    gp = root / "derived" / "tasks" / "v0.1.0" / "S01" / "private" / "gold.jsonl"
    good = gp.read_text()
    golds = [json.loads(x) for x in good.splitlines()]
    golds[0]["scorer"]["version"] = "pe-scorer-0.9.0"
    gp.write_text("".join(json.dumps(g) + "\n" for g in golds))
    with pytest.raises(rb.ReleaseHardStop, match="scorer version"):
        rb.assemble(root, "stale", ["S01"], **QUIET)
    gp.write_text(good)

    real = rb.grade_oracle
    first = json.loads(good.splitlines()[0])["episode_id"]

    def broken(ep, gold, prof, work):
        r = real(ep, gold, prof, work)
        return {**r, "reward": 0.5, "reward_scope": "objective"} if ep.episode_id == first else r

    monkeypatch.setattr(rb, "grade_oracle", broken)
    with pytest.raises(rb.ReleaseHardStop, match="oracle failures"):
        rb.assemble(root, "broken", ["S01"], **QUIET)
    assert not (root / "releases" / "broken").exists()


# ------------------------------------------------------------------------------------------------------ P04 path
U = 60
GENES = [f"HGNC:{i}" for i in range(1, U + 1)]
CTX = "cell_line=RPE1|day=7|screen=essential|species=human"


def _p04_root(tmp_path: Path, declared_sha: str | None = None) -> tuple[Path, str]:
    from perturb_eval.data.outcomes import Outcomes

    root = tmp_path / "pe"
    adir = root / "derived" / "public_assets" / "v0.1.0" / "controls"
    adir.mkdir(parents=True)
    buf = io.BytesIO()
    np.savez(buf, hgnc_ids=np.array(GENES), mean_log1p_tp10k=np.ones(U, np.float32))
    (adir / "ctrl-0123456789ab.npz").write_bytes(buf.getvalue())
    real_sha = sha256_bytes(buf.getvalue())
    (adir / "index.json").write_text(json.dumps({"ctrl-0123456789ab": {
        "handle": "ctrl-0123456789ab", "path": "ctrl-0123456789ab.npz", "sha256": real_sha}}))
    asset = {"handle": "ctrl-0123456789ab", "gene_universe_sha256": "a" * 64, "sha256": declared_sha or real_sha,
             "n_cells": 900}
    parents = pd.DataFrame({"condition_id": ["c1"], "node": ["n1"], "intervention_key": ["crispri:HGNC:1"],
                            "context_key": [CTX], "hgnc_id": ["HGNC:1"], "control_group": [""],
                            "compound_id": [None], "dose_value": [None]})
    recs = public_p04("D02", "rpe1", parents, parents, {"G01": {"n1": "test"}, "G02": {"n1": "train"}},
                      lambda c, g: asset, lambda h: "SYM")
    ep = Episode.model_validate(recs[0].episode)
    rng = np.random.default_rng(0)
    d = rng.normal(0, 0.3, (1, U)).astype(np.float32)
    d[0, :10] = [1.5, -1.2, 0.9, -0.8, 0.7, 1.1, -1.4, 0.6, -0.9, 1.0]
    m0 = np.full(U, 1.0, np.float32)
    m0[-5:] = 0.01
    op = tmp_path / "o.npz"
    np.savez(op, hgnc_ids=np.array(GENES), m0=m0, det0=np.full(U, 0.5, np.float32), condition_ids=np.array(["c1"]),
             delta=d, se_raw=np.full((1, U), 0.05, np.float32), m_p=d, det_p=d, n_cells=np.array([100]),
             self_idx=np.array([0]), primary=np.array([True]))
    arrays = gold_p04_arrays(Outcomes(op), "c1", ["HGNC:1"], LabelPolicy())
    gbuf = io.BytesIO()
    np.savez(gbuf, **arrays)
    gb = gbuf.getvalue()
    gold = gold_p04(TaskRecord("P04", recs[0].episode, None, recs[0].meta), sha256_bytes(gb), LabelPolicy(),
                    "audited_no_known_overlap", n_affected=p04_n_affected(arrays))
    fd = root / "derived" / "tasks" / "v0.1.0" / "P04"
    for sub in ("public", "private/profiles", "index"):
        (fd / sub).mkdir(parents=True, exist_ok=True)
    (fd / "public" / "episodes.jsonl").write_text(json.dumps(recs[0].episode) + "\n")
    (fd / "private" / "gold.jsonl").write_text(json.dumps(gold) + "\n")
    (fd / "index" / "meta.jsonl").write_text(json.dumps({"episode_id": ep.episode_id, "partition": "test"}) + "\n")
    (fd / "private" / "profiles" / f"{ep.episode_id}.npz").write_bytes(gb)
    return root, ep.episode_id


def test_p04_release_oracle_profiles_grade_perfectly(tmp_path):
    root, eid = _p04_root(tmp_path)
    r = rb.assemble(root, "p04", ["P04"], **QUIET)
    assert r["families"]["P04"]["oracle"]["objective_1.0"] == 1
    rel = root / "releases" / "p04"
    assert json.loads((rel / "public" / "assets" / "index.json").read_text()).keys() == {"ctrl-0123456789ab"}
    assert (rel / "private" / "P04" / "profiles" / f"{eid}.npz").exists()
    s = rb.render_subset(root, "p04", backend="docker", families=["P04"], partitions=["test"], **QUIET)
    (tn, got), = json.loads((Path(s["path"]) / "subset.json").read_text())["tasks"].items()
    td = Path(s["path"]) / tn
    assert got == eid and (td / "tests" / "gold_profile.npz").exists()
    assert sorted(p.name for p in (td / "solution" / "profiles").iterdir()) == ["delta_profile.npz",
                                                                               "ranked_genes.npz"]
    rew = _grade_rendered(td, tmp_path / "g")
    assert rew["reward"] == 1.0 and rew["valid_submission"] == 1.0


def test_asset_declared_hash_mismatch_is_a_hard_stop(tmp_path):
    root, _ = _p04_root(tmp_path, declared_sha="c" * 64)
    with pytest.raises(rb.ReleaseHardStop, match="declared"):
        rb.assemble(root, "bad-asset", ["P04"], **QUIET)


def test_regold_check_allows_only_the_version_change(tmp_path):
    import shutil as _sh

    root = _synthetic_root(tmp_path)
    d = root / "derived" / "tasks" / "v0.1.0" / "S01"
    snap = tmp_path / "snap"
    snap.mkdir()
    old = [json.loads(x) for x in (d / "private" / "gold.jsonl").read_text().splitlines()]
    (snap / "S01.gold.jsonl").write_text("".join(json.dumps({**g, "scorer": {**g["scorer"], "version": "old"}}) + "\n"
                                                 for g in old))
    _sh.copyfile(d / "public" / "episodes.jsonl", snap / "S01.episodes.jsonl")
    rep = rb.regold_check(root, snap, ["S01"])
    assert rep["S01"]["n"] == 8 and rep["S01"]["old_versions"] == ["old"]
    bad = [dict(g) for g in old]
    bad[0]["truth_type"] = "curated_annotation" if bad[0]["truth_type"] != "curated_annotation" else "synthetic_oracle"
    (d / "private" / "gold.jsonl").write_text("".join(json.dumps(g) + "\n" for g in bad))
    with pytest.raises(rb.ReleaseHardStop, match="changed beyond the version"):
        rb.regold_check(root, snap, ["S01"])


def test_task_set_override_reads_the_family_from_its_view_task_set(tmp_path):
    """Paired DGN views live in their own task set (v0.1.0-view-<view>); ``task_sets`` points one family there."""
    import shutil

    root = _synthetic_root(tmp_path)
    src = root / "derived" / "tasks" / rb.TASK_VERSION / "S01"
    alt = root / "derived" / "tasks" / f"{rb.TASK_VERSION}-view-test" / "S01"
    shutil.copytree(src, alt)
    shutil.rmtree(src)
    with pytest.raises(rb.ReleaseHardStop, match="missing"):
        rb.assemble(root, "noview", ["S01"], **QUIET)
    r = rb.assemble(root, "view", ["S01"], task_sets={"S01": f"{rb.TASK_VERSION}-view-test"}, **QUIET)
    assert r["status"] == "written" and r["families"]["S01"]["n_episodes"] == 8
    with pytest.raises(rb.ReleaseHardStop, match="not in the release"):
        rb.assemble(root, "stray", ["S01"], task_sets={"P03": "x"}, **QUIET)
