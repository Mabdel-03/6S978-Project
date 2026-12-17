"""T-H09: final-test execution refuses unresolved versions and unrecorded prompt/scorer/config changes; dev, train
and calibration plans are never affected."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from perturb_eval.runs import freeze as fz

SYS = "qwen3_1p7b_nothink"


def test_touches_test_rules():
    assert fz.touches_test([{"partition": "dev"}], ["test"])  # asked for test
    assert fz.touches_test([{"partition": "test"}], None)  # a one-profile test episode
    assert fz.touches_test([{"membership": {"G01": "test", "G04": "test"}}], None)  # test under every profile
    assert not fz.touches_test([{"membership": {"G01": "dev", "G04": "test"}}], None)  # pilot P04/P05 shape
    assert not fz.touches_test([{"partition": "dev"}, {"partition": "train"}], ["dev", "train"])


def test_freeze_roundtrip_then_each_change_refused(tmp_path, monkeypatch):
    path = tmp_path / "final_freeze.json"
    assert fz.check(tmp_path, [SYS], path=path)[0].startswith("no final freeze recorded")
    rec = fz.write(tmp_path, [SYS, "gemma2_2b"], [], path=path)
    assert SYS in rec["systems"] and rec["excluded_systems"]["gemma2_2b"].startswith("blocked_license")
    with pytest.raises(FileExistsError):  # O_EXCL: never overwritten in place
        fz.write(tmp_path, [SYS], [], path=path)
    assert fz.check(tmp_path, [SYS], path=path) == []
    assert any("gemma2_2b is not in the freeze (excluded: blocked_license" in p
               for p in fz.check(tmp_path, ["gemma2_2b"], path=path))
    assert fz.check(tmp_path, ["qwen3_8b_think"], path=path) == ["system qwen3_8b_think is not in the freeze"]
    for key, val, msg in [("text_protocol_sha256", "0" * 64, "text protocol (models/prompting.py) changed"),
                          ("scorer", {"version": "pe-scorer-0", "tree_sha256": "x"}, "scorer changed after")]:
        d = json.loads(path.read_text())
        d[key] = val
        p2 = tmp_path / f"f-{key}.json"
        p2.write_text(json.dumps(d))
        assert any(p.startswith(msg) for p in fz.check(tmp_path, [SYS], path=p2))
    d = json.loads(path.read_text())
    d["systems"][SYS]["system_config_sha256"] = "1" * 64
    d["configs"]["labels.yaml"] = "2" * 64
    p3 = tmp_path / "f-sys.json"
    p3.write_text(json.dumps(d))
    probs = fz.check(tmp_path, [SYS], path=p3)
    assert f"{SYS}: system_config_sha256 changed after the freeze" in probs
    assert "config labels.yaml changed after the freeze" in probs


def test_unresolved_revision_refuses_the_freeze(monkeypatch):
    from perturb_eval.models import manifest

    real = manifest.registry

    def fake():
        r = real()
        r["systems"][SYS] = {**r["systems"][SYS], "revision": "UNRESOLVED"}
        return r
    monkeypatch.setattr(manifest, "registry", fake)
    with pytest.raises(fz.FreezeRefusal, match="unresolved"):
        fz.system_identity(SYS)


def _task_root(tmp_path: Path, partition: str) -> Path:
    from perturb_eval.tasks.smoke import smoke_bundle

    ep = smoke_bundle().episode
    d = tmp_path / "derived" / "tasks" / "v0.1.0" / ep.task_family
    (d / "index").mkdir(parents=True)
    (d / "public").mkdir(parents=True)
    (d / "public" / "episodes.jsonl").write_text(ep.model_dump_json() + "\n")
    (d / "index" / "meta.jsonl").write_text(json.dumps({"episode_id": ep.episode_id, "partition": partition}) + "\n")
    return tmp_path, ep.task_family


def test_predict_plan_on_test_refuses_without_freeze_and_dev_is_untouched(tmp_path, monkeypatch):
    from perturb_eval.cli import _predict_items

    monkeypatch.setattr(fz, "FREEZE_PATH", tmp_path / "absent_freeze.json")
    r, fam = _task_root(tmp_path / "t", "test")
    with pytest.raises(SystemExit) as e:
        _predict_items(r, [fam], ["test"], [], None, 0, None, [0], None, [], freeze_system=SYS)
    assert e.value.code == 3
    with pytest.raises(SystemExit):  # a test plan with no system to check is refused too
        _predict_items(r, [fam], [], [], None, 0, None, [0], None, [])
    r2, fam2 = _task_root(tmp_path / "d", "dev")
    items, _ = _predict_items(r2, [fam2], ["dev"], [], None, 0, None, [0], None, [], freeze_system=SYS)
    assert len(items) == 1


def test_package_subset_test_detection(tmp_path):
    from perturb_eval.harbor.package import subset_touches_test

    def sub(part, partitions=None):
        d = tmp_path / f"s-{part}-{partitions}"
        (d / "pe-x").mkdir(parents=True)
        (d / "pe-x" / "task.toml").write_text(f'[metadata]\npartition = "{part}"\n')
        s = {"tasks": {"pe-x": "pe-ep"}}
        if partitions is not None:
            s["partitions"] = partitions
        return d, s
    assert not subset_touches_test(*sub("dev"))
    assert not subset_touches_test(*sub("dev+test", ["dev"]))  # pilot P04/P05 rendered for dev
    assert subset_touches_test(*sub("dev+test", ["test"]))
    assert subset_touches_test(*sub("test"))


def test_partition_label_for_membership_metas():
    from perturb_eval.release_build import partition_label

    assert partition_label({"partition": "dev"}) == "dev"
    assert partition_label({"membership": {"G04": "test", "G01": "dev"}}) == "dev+test"
    assert partition_label({}) == "None"


def test_test_partition_baselines_refuse_without_freeze(tmp_path, monkeypatch):
    from perturb_eval.cli import _refuse_unfrozen_test

    monkeypatch.setattr(fz, "FREEZE_PATH", tmp_path / "absent.json")
    with pytest.raises(SystemExit) as e:
        _refuse_unfrozen_test(tmp_path)
    assert e.value.code == 3
    fz.write(tmp_path, [], [], path=tmp_path / "absent.json")  # a freeze of the globals only
    _refuse_unfrozen_test(tmp_path)  # frozen and unchanged: allowed


def test_adapted_system_identity_is_its_locked_files_digest(monkeypatch):
    """A local train-only fine-tune has no hub revision: the freeze records its lock's files digest, and an adapted
    system without a lock is unresolved (refused)."""
    from perturb_eval.models import manifest

    sys_id = "c2s_410m_adapted_g02"
    ident = fz.system_identity(sys_id)
    assert ident["revision"] == manifest.load_lock(sys_id)["revision"] == manifest.load_lock(sys_id)["files_digest"]
    real = manifest.load_lock

    def no_lock(s):
        if s == sys_id:
            raise manifest.ManifestError("no lock")
        return real(s)
    monkeypatch.setattr(manifest, "load_lock", no_lock)
    with pytest.raises(fz.FreezeRefusal, match="unresolved"):
        fz.system_identity(sys_id)
