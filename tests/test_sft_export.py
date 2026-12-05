"""Recursion study: success filter, protocol requirement and item matching in sft.export."""
import pandas as pd

from dnaharness.sft import export as E


def _df():
    return pd.DataFrame([
        # single-variant: correct, recursed with DNA
        dict(task_name="vep-a", task="vep", row_id="r1", panel_id=None, correct=True, status="ok", n_iterations=3,
             attempt=0, child_calls_with_dna=1, fm_calls=0, panel_valid=None, panel_f1=None),
        # single-variant: correct but never recursed
        dict(task_name="vep-b", task="vep", row_id="r2", panel_id=None, correct=True, status="ok", n_iterations=3,
             attempt=0, child_calls_with_dna=0, fm_calls=2, panel_valid=None, panel_f1=None),
        # panel: not exact, F1 0.6, valid, recursed
        dict(task_name="vpn-c", task="vep_panel", row_id=None, panel_id="X5-p00", correct=False, status="ok",
             n_iterations=5, attempt=0, child_calls_with_dna=24, fm_calls=0, panel_valid=True, panel_f1=0.6),
        # panel: F1 0.3
        dict(task_name="vpn-d", task="vep_panel", row_id=None, panel_id="X5-p01", correct=False, status="ok",
             n_iterations=5, attempt=0, child_calls_with_dna=24, fm_calls=0, panel_valid=True, panel_f1=0.3),
        # panel: invalid answer
        dict(task_name="vpn-e", task="vep_panel", row_id=None, panel_id="X5-p02", correct=False, status="ok",
             n_iterations=5, attempt=0, child_calls_with_dna=24, fm_calls=0, panel_valid=False, panel_f1=0.9),
        # single iteration (no trajectory) is never kept
        dict(task_name="vep-f", task="vep", row_id="r3", panel_id=None, correct=True, status="ok", n_iterations=1,
             attempt=0, child_calls_with_dna=1, fm_calls=1, panel_valid=None, panel_f1=None),
    ])


def test_successes_panel_f1_and_protocol():
    d = _df()
    assert set(E.successes(d, 0.5, "any").task_name) == {"vep-a", "vep-b", "vpn-c"}
    assert set(E.successes(d, 0.5, "child_dna").task_name) == {"vep-a", "vpn-c"}
    assert set(E.successes(d, 0.5, "fm").task_name) == {"vep-b"}
    assert set(E.successes(d, 0.25, "any").task_name) == {"vep-a", "vep-b", "vpn-c", "vpn-d"}


def test_item_key_matches_raw_and_native_tasks():
    d = _df()
    assert list(E.item_key(d)) == ["r1", "r2", "X5-p00", "X5-p01", "X5-p02", "r3"]


def test_successes_without_task_column_is_stage3_behaviour():
    d = _df().drop(columns=["task", "panel_valid", "panel_f1", "row_id", "panel_id"])
    assert set(E.successes(d).task_name) == {"vep-a", "vep-b"}


def test_child_format_ok(tmp_path, monkeypatch):
    import json
    from pathlib import Path
    task = tmp_path / "tasks" / "vpn-x"
    (task / "environment").mkdir(parents=True)
    (task / "environment" / "inputs.json").write_text(json.dumps(
        {"question": "Panel?", "task_kind": "vep_panel",
         "variants": [{"id": "v01", "question": "A variant on chromosome 17. Is this variant benign or pathogenic?"}]}))
    job = tmp_path / "job"
    h1, h2 = "<DNA:" + "a" * 16 + ">", "<DNA:" + "b" * 16 + ">"
    q = "A variant on chromosome 17. Is this variant benign or pathogenic?"
    prompts = {"t-good": [h1 + h2 + q, h1 + h2 + q], "t-para": [h1 + h2 + q, h1 + h2 + "Is this variant pathogenic?"],
               "t-onehandle": [h1 + q]}
    calls = []
    for tn, ps in prompts.items():
        (job / tn / "agent").mkdir(parents=True)
        (job / tn / "agent" / "gateway_usage.json").write_text(json.dumps({"key": "k-" + tn}))
        (job / tn / "result.json").write_text(json.dumps({"config": {"task": {"path": str(task)}}}))
        calls += [{"route": "child", "status": 200, "trial": "k-" + tn, "messages": [{"role": "user", "content": p}]}
                  for p in ps]
    monkeypatch.setattr(E, "load_gateway_calls", lambda j: calls)
    rows = pd.DataFrame({"trial_name": list(prompts)})
    assert E.child_format_ok(Path(job), rows) == {"t-good"}
