"""G6 matrix: a cell is closed only by a full result or an exact blocker (hand-built report and plan)."""

from __future__ import annotations

from collections import Counter

from perturb_eval.analysis.g6_matrix import build, cell_state, to_markdown

PLAN = {"families": {"P01": {"n_episodes": 4, "n_multi_draw_episodes": 2},
                     "S01": {"n_episodes": 3, "n_multi_draw_episodes": 0}},
        "excluded": {"I01": "no dev partition"}, "skipped": {"P06": "not built"}}


def _cells(sysid, spec):
    out = {}
    for (fam, draw, view), (n, ok) in spec.items():
        out[f"{sysid}|{draw}|{fam}|{view}"] = {"n_episodes": n, "episode_status": {"ok": ok, "invalid_output": n - ok},
                                                "predicted_class_distribution": {"de": ok}}
    return out


def test_cell_state_rules():
    assert cell_state({0: 4, 1: 2, 2: 2}, {0: 4, 1: 2, 2: 2}, {}) == "complete"
    assert cell_state({0: 4, 1: 2, 2: 2}, {0: 3, 1: 2, 2: 2}, {0: 1}) == "complete"  # 3 measured + 1 unsupported
    assert cell_state({0: 4, 1: 2, 2: 2}, {0: 4, 1: 2}, {}) == "incomplete"  # draw 2 never packaged
    assert cell_state({0: 4, 1: 2, 2: 2}, {}, {0: 4, 1: 2, 2: 2}) == "unsupported"
    assert cell_state({0: 3}, {}, {}) == "missing"


def test_matrix_rows_blockers_and_gate():
    report = {"runs": ["r"], "systems": {
        "a": {"status": "measured", "aggregate": {"cells": _cells("a", {
            ("P01", 0, "baseline_profile"): (2, 2), ("P01", 0, "metadata_only"): (2, 1),
            ("P01", 1, "baseline_profile"): (2, 2), ("P01", 2, "baseline_profile"): (2, 2),
            ("S01", 0, "none"): (3, 3)})}},
        "b": {"status": "predicted_not_packaged"}}}
    systems = {"a": {}, "b": {}, "g": {"blocked": "blocked_license: gated"}}
    unsup = {"a": Counter(), "b": Counter({("S01", 0): 3})}
    mx = build(report, PLAN, systems, unsupported=unsup)
    ra, rb, rg = mx["rows"]["a"], mx["rows"]["b"], mx["rows"]["g"]
    assert ra["P01"]["state"] == "complete" and ra["P01"]["ok_rate_draw0"] == 0.75
    assert ra["P01"]["predicted_class_distribution_draw0"] == {"de": 3}
    assert ra["S01"]["state"] == "complete"
    assert rb["P01"]["state"] == "missing" and rb["P01"]["system_status"] == "predicted_not_packaged"
    assert rb["S01"]["state"] == "unsupported"
    assert rg["P01"] == {"state": "blocked", "reason": "blocked_license: gated"}
    assert ra["I01"]["state"] == "excluded" and rb["P06"]["state"] == "not_built"
    assert mx["n_open_cells"] == 1 and mx["gate_pass"] is False
    md = to_markdown(mx)
    assert "**MISSING** 0/0/0 of 4/2/2" in md and "4/2/2 of 4/2/2, ok 0.75" in md
    assert "- g / every family (blocked): blocked_license: gated" in md
    assert "- every system / I01 (excluded): no dev partition" in md


def test_gate_passes_when_every_cell_is_closed():
    spec = {("P01", d, "v"): (4 if d == 0 else 2, 1) for d in (0, 1, 2)}
    spec[("S01", 0, "v")] = (3, 0)
    report = {"runs": ["r"], "systems": {"a": {"status": "measured", "aggregate": {"cells": _cells("a", spec)}}}}
    mx = build(report, PLAN, {"a": {}}, unsupported={"a": Counter()})
    assert mx["gate_pass"] is True and mx["rows"]["a"]["S01"]["ok_rate_draw0"] == 0.0


def test_split_profile_system_is_scoped_and_out_of_scope_cells_are_closed():
    report = {"runs": ["r"], "systems": {"ad": {"status": "measured", "aggregate": {"cells": _cells("ad", {
        ("P01", 0, "v"): (2, 2), ("P01", 1, "v"): (1, 1), ("P01", 2, "v"): (1, 1)})}}}}
    scopes = {"ad": ("G00", {"P01": {"n_episodes": 2, "n_multi_draw_episodes": 1}})}
    mx = build(report, PLAN, {"ad": {"split_profile": "G00"}}, unsupported={"ad": Counter()}, scopes=scopes)
    row = mx["rows"]["ad"]
    assert row["P01"]["state"] == "complete" and row["P01"]["expected"] == {0: 2, 1: 1, 2: 1}
    assert row["S01"]["state"] == "out_of_scope" and "G00" in row["S01"]["reason"]
    assert mx["gate_pass"] is True
    assert "- ad / S01 (out_of_scope): split profile G00" in to_markdown(mx)


def test_context_overflow_closes_a_cell_and_is_reported_on_its_own(tmp_path):
    import json

    rd = tmp_path / "rcpt"
    rd.mkdir()
    (rd / "receipt.json").write_text(json.dumps({"draw": 0}))
    (rd / "classification.json").write_text(json.dumps(
        {f"t{i}": {"family": "S01", "class": "context_overflow" if i < 2 else "declared_unsupported"}
         for i in range(3)}))
    report = {"runs": ["r"], "systems": {"a": {"status": "measured", "receipts_used": [],
                                               "receipts_unsupported_only": [str(rd)],
                                               "aggregate": {"cells": _cells("a", {
                                                   ("P01", d, "v"): (4 if d == 0 else 2, 1) for d in (0, 1, 2)})}}}}
    mx = build(report, PLAN, {"a": {}})
    c = mx["rows"]["a"]["S01"]
    assert c["state"] == "unsupported" and c["declared_unsupported"] == {0: 3} and c["context_overflow"] == {0: 2}
    assert mx["gate_pass"] is True
    assert "Of which context overflow (draw 0): a/S01 2." in to_markdown(mx)
