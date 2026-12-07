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


def test_grid_counts_scoped_to_a_split_profile(tmp_path):
    """DR-024: an adapted system is projected onto its own profile's test rows only (legacy rows by their profile,
    measured rows by membership); a family with no such row is absent, not zero."""
    for fam, rows in {"P01": [{"profile": "G00", "partition": "test"}, {"profile": "G00", "partition": "dev"}],
                      "P03": [{"membership": {"G02": "test", "G01": "train"}}, {"membership": {"G01": "test"}},
                              {"membership": {"G02": "dev"}}, {"membership": {"G02": "test"}}],
                      "P05": [{"membership": {"G01": "test"}}]}.items():
        p = tmp_path / "derived" / "tasks" / "v" / fam / "index" / "meta.jsonl"
        _w(p, rows)
    fams = ["P01", "P03", "P05"]
    assert B.grid_counts(tmp_path, "v", fams) == {"P01": 1, "P03": 3, "P05": 1}
    assert B.grid_counts(tmp_path, "v", fams, profile="G02") == {"P03": 2}
    assert B.grid_counts(tmp_path, "v", fams, profile="G00") == {"P01": 1}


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


def test_costs_merge_writers_of_one_config(tmp_path):
    """A pilot spread over a union job and a follow-up that replays it: requests are deduplicated (the generating row
    wins), wall time and generated counts are summed, and writers of another config are not picked or merged."""
    import os

    run, sysn = "r1", "sysA"
    pd = tmp_path / "runs" / run / "predict"
    pd.mkdir(parents=True)
    for w, wall in (("11", 30.0), ("12", 10.0)):
        (pd / f"{sysn}.{w}.json").write_text(json.dumps({"system_config_sha256": "abc", "generation_wall_s": wall,
                                                         "tokens": {"generated_tokens": 100}}))
    (pd / f"{sysn}.9.json").write_text(json.dumps({"system_config_sha256": "old", "generation_wall_s": 999.0}))
    _w(pd / f"{sysn}.9.requests.jsonl", [{"request_id": "x", "family": "P01", "status": "ok", "served_from": "generated"}])
    _w(pd / f"{sysn}.11.requests.jsonl", [
        {"request_id": "a", "family": "P01", "status": "ok", "served_from": "generated"},
        {"request_id": "b", "family": "P01", "status": "ok", "served_from": "generated"}])
    _w(pd / f"{sysn}.12.requests.jsonl", [  # follow-up: replays a and b, generates the new P05 request c
        {"request_id": "a", "family": "P01", "status": "ok", "served_from": "ledger_replay"},
        {"request_id": "b", "family": "P01", "status": "ok", "served_from": "ledger_replay"},
        {"request_id": "c", "family": "P05", "status": "ok", "served_from": "generated"}])
    os.utime(pd / f"{sysn}.11.json", (1, 1))
    os.utime(pd / f"{sysn}.12.json", (2, 2))
    u = lambda g: {"usage": {"generated_tokens": g, "prompt_tokens": 10, "wall_time_s": 1.0, "hardware": "GPU-X"}}
    _w(tmp_path / "runs" / run / "ledger" / sysn / "l.jsonl", [
        {"request_id": "a", "response": u(10)}, {"request_id": "b", "response": u(30)},
        {"request_id": "c", "response": u(500)}, {"request_id": "x", "response": u(7)}])
    assert B.pick_writers(tmp_path, run, sysn, "abc") == ["11", "12"]
    c = B.pilot_costs(tmp_path, run, sysn, ["11", "12"])
    assert c["n_requests"] == 3 and c["n_generated"] == 3 and c["generation_wall_s"] == 40.0
    assert c["job_s_per_generated_request"] == 40.0 / 3 and c["tokens"] == {"generated_tokens": 200}
    assert c["families"]["P01"]["n"] == 2 and c["families"]["P01"]["generated_tokens"]["mean"] == 20.0
    assert c["families"]["P05"]["generated_tokens"]["mean"] == 500.0
    import pytest

    with pytest.raises(ValueError):
        B.pilot_costs(tmp_path, run, sysn, ["9", "11"])


def test_costs_of_pregenerated_profiles_use_the_attributed_batch_wall(tmp_path):
    """DR-004 hf_batch (CellGemma): predict only reads cached profiles, so its own generation wall (CPU) is not the
    GPU cost; the batch wall attributed to the records read is, spread over the requests answered from them.
    Unsupported requests take no share; a missing attribution leaves the rate missing, never 0."""
    run, sysn = "r1", "cg"
    pd = tmp_path / "runs" / run / "predict"
    pd.mkdir(parents=True)
    (pd / f"{sysn}.7.json").write_text(json.dumps({
        "system_config_sha256": "abc", "generation_wall_s": 2.0,
        "generation_accounting": {"engine": "hf_batch", "n_records": 3, "batch_wall_s_attributed": 300.0}}))
    _w(pd / f"{sysn}.7.requests.jsonl", [
        {"request_id": "a", "family": "P03", "status": "ok", "served_from": "generated"},
        {"request_id": "b", "family": "P03", "status": "ok", "served_from": "profile_cache"},
        {"request_id": "c", "family": "P04", "status": "ok", "served_from": "generated"},
        {"request_id": "d", "family": "I02", "status": "unsupported_interface", "served_from": None}])
    c = B.pilot_costs(tmp_path, run, sysn, "7")
    assert c["rate_basis"] == "pregenerated_batch_wall"
    assert c["generation_wall_s"] == 300.0 and c["n_generated"] == 3
    assert c["job_s_per_generated_request"] == 100.0
    (pd / f"{sysn}.7.json").write_text(json.dumps({
        "system_config_sha256": "abc", "generation_wall_s": 2.0,
        "generation_accounting": {"engine": "hf_batch", "n_records": 3, "batch_wall_s_attributed": None}}))
    c = B.pilot_costs(tmp_path, run, sysn, "7")
    assert c["rate_basis"] == "pregenerated_batch_wall_missing" and c["job_s_per_generated_request"] is None
