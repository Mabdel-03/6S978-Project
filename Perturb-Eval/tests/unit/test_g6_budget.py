"""G6 budget: only the named writer's requests are costed (ledger rows of other configurations are ignored), costs
are per family, unsupported requests cost nothing, and the projection scales the test grid by the draw multiplier."""

from __future__ import annotations

import json

from perturb_eval.analysis import budget as B


def _w(p, rows):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("".join(json.dumps(r) + "\n" for r in rows))


def test_costs_join_writer_requests_and_project(tmp_path):
    run, sysn = "r1", "sysA"
    pd = tmp_path / "runs" / run / "predict"
    (pd).mkdir(parents=True)
    (pd / f"{sysn}.11.json").write_text(json.dumps({"system_config_sha256": "abc", "generation_wall_s": 40.0,
                                                    "tokens": {"generated_tokens": 300}}))
    _w(pd / f"{sysn}.11.requests.jsonl", [
        {"request_id": "a", "family": "P01", "status": "ok", "served_from": "generated"},
        {"request_id": "b", "family": "P01", "status": "length_limit", "served_from": "generated"},
        {"request_id": "c", "family": "M04", "status": "unsupported_interface", "served_from": "n/a"},
        {"request_id": "d", "family": "M04", "status": "ok", "served_from": "generated"}])
    u = lambda g: {"usage": {"generated_tokens": g, "prompt_tokens": 10, "wall_time_s": 1.0, "hardware": "GPU-X"}}
    _w(tmp_path / "runs" / run / "ledger" / sysn / "11.jsonl", [
        {"request_id": "a", "response": u(100)}, {"request_id": "b", "response": u(200)},
        {"request_id": "d", "response": u(0)},
        {"request_id": "zzz-other-config", "response": u(99999)}])
    c = B.pilot_costs(tmp_path, run, sysn, "11")
    assert c["families"]["P01"]["generated_tokens"]["mean"] == 150.0
    assert c["families"]["P01"]["length_limit_rate"] == 0.5
    assert c["families"]["M04"]["n_costed"] == 1 and c["families"]["M04"]["unsupported_rate"] == 0.5
    assert c["hardware"] == {"GPU-X": 3} and c["job_s_per_generated_request"] == 40.0 / 3
    pj = B.project(c, {"P01": 10, "M04": 4}, 1.5)
    assert pj["families"]["P01"]["requests"] == 15 and pj["families"]["P01"]["generated_tokens"] == 15 * 150.0
    assert pj["families"]["M04"]["costed_requests"] == 3.0  # half of M04 is unsupported: costs nothing
    assert abs(pj["total"]["gpu_hours_at_pilot_rate"] - 18 * (40.0 / 3) / 3600) < 1e-12
    assert B.pick_writer(tmp_path, run, sysn, "abc") == "11" and B.pick_writer(tmp_path, run, sysn, "zzz") is None


def test_pilot_report_receipt_classes(tmp_path):
    from perturb_eval.analysis.pilot_report import declared_unsupported, receipts_for

    d = tmp_path / "runs" / "r1" / "harbor" / "sysA"
    def rec(name, **kw):
        p = d / name
        p.mkdir(parents=True)
        (p / "receipt.json").write_text(json.dumps({"system_config_sha256": "cur", "passed": True,
                                                    "n_trial_exceptions": 0, "complete": True, **kw}))
        (p / "classification.json").write_text(json.dumps({"t1": {"family": "M04", "class": "declared_unsupported"},
                                                           "t2": {"family": "P01", "class": "packaged"}}))
        return p
    rec("20261207T000000Z-1-1", subset="s", draw=0)  # older duplicate of the same (subset, draw)
    ok = rec("20261207T010000Z-2-1", subset="s", draw=0)
    rec("b", system_config_sha256="old")
    rec("c", passed=False, classes={"packaged": 3})
    un = rec("d", passed=False, classes={"declared_unsupported": 2})
    rec("e", n_trial_exceptions=2)
    (d / "f").mkdir()
    used, excl, unsup = receipts_for(tmp_path, ["r1"], "sysA", "cur")
    assert used == [ok] and unsup == [un]
    assert sorted(x["reason"].split()[0] for x in excl) == ["duplicate_superseded", "no_receipt", "not_passed", "not_passed", "stale_config"]
    assert declared_unsupported(used + unsup) == {"M04": 2}


def test_grid_counts_read_partition_or_membership(tmp_path):
    for fam, rows in (("P01", [{"partition": "test"}, {"partition": "dev"}]),
                      ("P05", [{"membership": {"G04": "test"}}, {"membership": {"G01": "dev", "G02": "test"}},
                               {"membership": {"G01": "dev"}}])):
        p = tmp_path / "derived" / "tasks" / "v" / fam / "index" / "meta.jsonl"
        p.parent.mkdir(parents=True)
        p.write_text("".join(json.dumps(r) + "\n" for r in rows))
    assert B.grid_counts(tmp_path, "v", ["P01", "P05", "P09"]) == {"P01": 1, "P05": 2}


def test_pilot_report_gap_only_receipts_and_context_overflow_counts(tmp_path):
    from perturb_eval.analysis.pilot_report import declared_unsupported, receipts_for

    d = tmp_path / "runs" / "r1" / "harbor" / "sysA"
    p = d / "g"
    p.mkdir(parents=True)
    (p / "receipt.json").write_text(json.dumps({"system_config_sha256": "cur", "passed": False, "complete": True,
                                                "classes": {"context_overflow": 2, "declared_unsupported": 1}}))
    (p / "classification.json").write_text(json.dumps({"t1": {"family": "P05", "class": "context_overflow"},
                                                       "t2": {"family": "P05", "class": "context_overflow"},
                                                       "t3": {"family": "M04", "class": "declared_unsupported"}}))
    used, excl, unsup = receipts_for(tmp_path, ["r1"], "sysA", "cur")
    assert used == [] and unsup == [p] and excl == []
    assert declared_unsupported(unsup) == {"M04": 1}
    assert declared_unsupported(unsup, "context_overflow") == {"P05": 2}
