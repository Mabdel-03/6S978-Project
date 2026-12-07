"""Gate record assembly (bm/regmech/gates.py): G9 status vocabulary and the G4 public-text scan."""
from __future__ import annotations

import json
from pathlib import Path

import yaml

from dnaharness.bm.regmech import gates as G

GATES = yaml.safe_load((Path(__file__).resolve().parents[2] / "configs" / "regmech" / "gates.yaml").read_text())


def test_g9_gate_status_maps_step0_branch_and_keeps_it(tmp_path, monkeypatch):
    assert G.g9_gate_status("pass:validated") == "pass"
    assert G.g9_gate_status("fail:noise_dominated") == "fail"
    assert G.g9_gate_status("fail:no_headroom") == "fail"
    assert G.g9_gate_status("inconclusive:exploratory") == "exploratory"
    monkeypatch.setattr(G, "_rr", lambda: tmp_path)
    assert G.g9()["status"] == "not_evaluated"
    (tmp_path / "step0").mkdir()
    (tmp_path / "step0" / "g9.json").write_text(json.dumps(
        {"status": "inconclusive:exploratory", "consequence": "B runs as planned", "isv": {"oof": {"estimate": 0.004}}}))
    r = G.g9()
    assert r["gate"] == "G9" and r["status"] == "exploratory"
    assert r["g9_status"] == "inconclusive:exploratory" and r["isv"]["oof"]["estimate"] == 0.004


def _task(root: Path, cond: str, name: str, instruction: str, inputs: dict) -> None:
    d = root / cond / name
    (d / "environment").mkdir(parents=True)
    (d / "instruction.md").write_text(instruction)
    (d / "environment" / "inputs.json").write_text(json.dumps(inputs))


def test_g4_scan_finds_forbidden_text_in_instruction_or_inputs(tmp_path):
    for i in range(40):
        _task(tmp_path, "b_missing_raw", f"bm-regmech-{i:03d}", "Predict y11.", {"seq": "ACGT" * 10})
    r = G.g4(GATES, tmp_path)
    assert r["status"] == "pass" and r["n_tasks_scanned"] == 40 and r["forbidden_hits"] == []
    _task(tmp_path, "b_missing_raw", "bm-regmech-leak1", "Region chr1:12345 is shown.", {})
    _task(tmp_path, "c_grounded", "bm-regmech-leak2", "Fine.", {"note": "TRAJ-7 grammar"})
    r = G.g4(GATES, tmp_path)
    assert r["status"] == "fail" and r["n_tasks_scanned"] == 42
    assert sorted(r["forbidden_hits"]) == ["b_missing_raw/bm-regmech-leak1/instruction.md",
                                           "c_grounded/bm-regmech-leak2/environment/inputs.json"]
    assert G.g4(GATES, None)["status"] == "not_evaluated"
