"""Threaded merkle / verify_release (bm/regmech/harbor_export.py) are identical to the sequential definition."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from dnaharness.bm.regmech import harbor_export as H
from dnaharness.bm.regmech.contracts import ContractError


def _sequential_merkle(root: Path, exclude=(H.MANIFEST,)) -> str:
    h = hashlib.sha256()
    files = sorted(p for p in root.rglob("*") if p.is_file() and p.relative_to(root).as_posix() not in exclude)
    for p in files:
        h.update(p.relative_to(root).as_posix().encode() + b"\0" + H.sha256_file(p).encode() + b"\n")
    return h.hexdigest()


def _tree(root: Path, n: int = 60) -> None:
    for i in range(n):
        d = root / f"cond{i % 3}" / f"bm-regmech-{i:04d}"
        (d / "tests").mkdir(parents=True)
        (d / "instruction.md").write_text(f"task {i}\n" * (i + 1))
        (d / "tests" / "gold.json").write_text(json.dumps({"y": i}))
    (root / H.MANIFEST).write_text("{}")


def test_regular_files_equals_rglob_is_file(tmp_path, monkeypatch):
    monkeypatch.setenv("REGMECH_IO_WORKERS", "4")
    _tree(tmp_path, 12)
    (tmp_path / ".hidden").write_text("x")
    (tmp_path / "cond0" / ".dot").write_text("y")
    (tmp_path / "cond0" / "link_file").symlink_to(tmp_path / "cond1" / "bm-regmech-0001" / "instruction.md")
    (tmp_path / "cond0" / "link_dir").symlink_to(tmp_path / "cond2")            # not descended, not a file
    (tmp_path / "cond0" / "broken").symlink_to(tmp_path / "nope")
    (tmp_path / "empty_dir").mkdir()
    ref = sorted(p for p in tmp_path.rglob("*") if p.is_file())
    assert sorted(H._regular_files(tmp_path)) == ref
    assert H.merkle(tmp_path) == _sequential_merkle(tmp_path)


@pytest.mark.parametrize("workers", ["1", "8", "64"])
def test_threaded_merkle_equals_sequential(tmp_path, monkeypatch, workers):
    _tree(tmp_path)
    monkeypatch.setenv("REGMECH_IO_WORKERS", workers)
    assert H.merkle(tmp_path) == _sequential_merkle(tmp_path)
    (tmp_path / "cond1" / "bm-regmech-0001" / "instruction.md").write_text("changed")
    assert H.merkle(tmp_path) == _sequential_merkle(tmp_path)


def _release(root: Path, n: int = 30) -> None:
    _tree(root, n)
    rows = [{"condition": f"cond{i % 3}", "task_name": f"bm-regmech-{i:04d}", "gold": {"y": i}} for i in range(n)]
    (root / "_meta").mkdir()
    (root / "_meta" / "index.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (root / H.MANIFEST).write_text(json.dumps({"merkle_sha256": _sequential_merkle(root)}))


def test_verify_release_threaded_checks_every_gold_in_order(tmp_path, monkeypatch):
    monkeypatch.setenv("REGMECH_IO_WORKERS", "8")
    _release(tmp_path)
    assert H.verify_release(tmp_path) == {"merkle_ok": True, "n_tasks": 30}
    # a wrong gold at row 5 and a missing gold at row 20: the first one in index order is the error raised
    (tmp_path / "cond2" / "bm-regmech-0005" / "tests" / "gold.json").write_text(json.dumps({"y": -1}))
    (tmp_path / "cond2" / "bm-regmech-0020" / "tests" / "gold.json").unlink()
    (tmp_path / H.MANIFEST).write_text(json.dumps({"merkle_sha256": _sequential_merkle(tmp_path)}))
    with pytest.raises(ContractError, match="bm-regmech-0005"):
        H.verify_release(tmp_path)
    (tmp_path / "cond2" / "bm-regmech-0005" / "tests" / "gold.json").write_text(json.dumps({"y": 5}))
    (tmp_path / H.MANIFEST).write_text(json.dumps({"merkle_sha256": _sequential_merkle(tmp_path)}))
    with pytest.raises(FileNotFoundError):
        H.verify_release(tmp_path)
