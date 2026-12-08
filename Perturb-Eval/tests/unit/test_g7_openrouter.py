"""DR-050 OpenRouter judge transport, hermetic: httpx.MockTransport, no network, a fake key.

Covers: request bodies (slug mapping, provider pinning, no model fallbacks, Batch API shape without the field it
rejects); served-identity checks (provider, model, pinned snapshot) as hard stops; batch status tolerance of
transient HTTP errors; paged results mapped by custom_id with per-item errors; run_round chunking at the batch cap;
presence-only credentials from the environment or a dotenv file (the key never appears in any output).
"""

from __future__ import annotations

import copy
import json
import os

import httpx
import pytest

from perturb_eval.review import judge as J
from perturb_eval.review.judge import (JudgeLedger, JudgeServedMismatch, OpenRouterHTTPError, OpenRouterTransport,
                                       credentials_status, load_config, run_round)

CFG = load_config()
T = CFG["transport"]
FAKE_KEY = "sk-or-v1-TESTONLY0000000000000000000000000000"
FABLE = T["model_map"]["claude-fable-5-2"]


def _client(handler) -> httpx.Client:
    return httpx.Client(base_url=T["base_url"], transport=httpx.MockTransport(handler),
                        headers={"Authorization": f"Bearer {FAKE_KEY}"})


def _body(judge="claude-fable-5-2", provider="Anthropic", model=None, selected=None, text='{"a": 1}'):
    m = T["model_map"][judge]
    b = {"id": "msg_x", "type": "message", "role": "assistant", "model": model or m["slug"], "provider": provider,
         "content": [{"type": "thinking", "thinking": "..."}, {"type": "text", "text": text}],
         "stop_reason": "end_turn", "stop_details": None,
         "usage": {"input_tokens": 10, "output_tokens": 5, "cache_read_input_tokens": 0,
                   "cache_creation_input_tokens": 100, "cost": 0.01}}
    if selected is not None:
        b["openrouter_metadata"] = {"endpoints": {"available": [{"model": selected, "provider": provider,
                                                                 "selected": True}]}}
    return b


def _params(model="claude-fable-5-2"):
    return {"model": model, "max_tokens": 100, "system": [{"type": "text", "text": "rubric"}],
            "messages": [{"role": "user", "content": [{"type": "text", "text": "x"}]}],
            "output_config": {"effort": "high"}}


def test_config_pins_provider_and_snapshots():
    assert T["kind"] == "openrouter"
    for role in ("primary", "second", "adjudicator"):
        m = T["model_map"][CFG["judges"][role]["model"]]
        assert m["snapshot"].startswith(m["slug"] + "-")
    for k in ("provider_sync", "provider_batch"):
        assert T[k]["only"] == ["anthropic"] and T[k]["allow_fallbacks"] is False
    assert "data_collection" not in T["provider_batch"]  # the Batch API rejects it (observed 2026-12-08)


def test_create_message_body_and_served_checks():
    seen = []

    def handler(req: httpx.Request):
        seen.append(json.loads(req.content))
        return httpx.Response(200, json=_body(selected=FABLE["snapshot"]))

    tr = OpenRouterTransport(CFG, client=_client(handler))
    d = tr.create_message(_params())
    b = seen[0]
    assert b["model"] == FABLE["slug"] and b["provider"] == T["provider_sync"]
    assert "models" not in b and "fallbacks" not in b
    assert b["output_config"] == {"effort": "high"} and d["_request_id"] == "msg_x"

    for bad in (_body(provider="Amazon Bedrock"), _body(model="anthropic/claude-sonnet-5.5"),
                _body(selected="anthropic/claude-fable-5.2-20990101")):
        tr = OpenRouterTransport(CFG, client=_client(lambda r, bad=bad: httpx.Response(200, json=bad)))
        with pytest.raises(JudgeServedMismatch):
            tr.create_message(_params())


def test_http_errors_never_echo_the_key():
    tr = OpenRouterTransport(CFG, client=_client(lambda r: httpx.Response(
        401, json={"error": {"message": "No auth credentials found", "code": 401}})))
    with pytest.raises(OpenRouterHTTPError) as e:
        tr.create_message(_params())
    assert e.value.status == 401 and FAKE_KEY not in str(e.value)


def test_batch_create_status_and_paged_results():
    calls = []
    results = [
        {"custom_id": "pej-a-p00", "response": {"status_code": 200, "request_id": "gen-1", "body": _body()}},
        {"custom_id": "pej-b-p00", "error": {"code": 500, "message": "upstream"}},
        {"custom_id": "pej-c-p00", "response": {"status_code": 200, "request_id": "gen-3",
                                                "body": _body(model=FABLE["snapshot"])}},
    ]
    meta = {"id": "batch-1", "model": FABLE["snapshot"], "provider": "Anthropic", "status": "completed",
            "request_counts": {"total": 3, "completed": 2, "failed": 1}}
    state = {"polls": 0}

    def handler(req: httpx.Request):
        calls.append((req.method, req.url.path, dict(req.url.params)))
        if req.method == "POST" and req.url.path.endswith("/batches"):
            return httpx.Response(202, json={**meta, "status": "validating"})
        if req.url.path.endswith("/batches/batch-1"):
            state["polls"] += 1
            if state["polls"] == 1:
                return httpx.Response(404, json={"error": {"message": "not found"}})
            return httpx.Response(200, json=meta)
        if req.url.path.endswith("/batches/batch-1/results"):
            if req.url.params.get("cursor") == "c2":
                return httpx.Response(200, json={"data": results[2:], "next_cursor": None})
            return httpx.Response(200, json={"data": results[:2], "next_cursor": "c2"})
        raise AssertionError(req.url)

    tr = OpenRouterTransport(CFG, client=_client(handler))
    reqs = [{"custom_id": f"pej-{x}-p00", "params": _params()} for x in "abc"]
    assert tr.create_batch(reqs) == "batch-1"
    post = [c for c in calls if c[0] == "POST"]
    assert len(post) == 1
    assert tr.batch_status("batch-1") == (False, {"status": "http_404"})  # just-submitted 404 is transient
    ended, counts = tr.batch_status("batch-1")
    assert ended and counts["status"] == "completed"
    out = list(tr.batch_results("batch-1"))
    assert [(o["custom_id"], o["type"]) for o in out] == [("pej-a-p00", "succeeded"), ("pej-b-p00", "errored"),
                                                          ("pej-c-p00", "succeeded")]
    assert out[0]["message"]["usage"]["cost"] == 0.01

    with pytest.raises(ValueError):
        tr.create_batch([{"custom_id": "x-p00", "params": _params()},
                         {"custom_id": "y-p00", "params": _params("claude-opus-5-5")}])


def test_batch_submission_body_shape():
    got = {}

    def handler(req: httpx.Request):
        got["body"] = json.loads(req.content)
        return httpx.Response(202, json={"id": "batch-9", "model": FABLE["snapshot"], "provider": "Anthropic"})

    tr = OpenRouterTransport(CFG, client=_client(handler))
    tr.create_batch([{"custom_id": "pej-a-p00", "params": _params()}])
    b = got["body"]
    assert list(b)[:3] == ["endpoint", "model", "provider"]  # these must precede `requests`
    assert b["endpoint"] == "/v1/messages" and b["model"] == FABLE["slug"] and b["provider"] == T["provider_batch"]
    assert b["requests"][0]["custom_id"] == "pej-a-p00" and b["requests"][0]["body"]["model"] == FABLE["slug"]
    assert "provider" not in b["requests"][0]["body"]

    def wrong(req):
        return httpx.Response(202, json={"id": "batch-9", "model": "anthropic/claude-opus-5.5-20260921",
                                         "provider": "Anthropic"})

    with pytest.raises(JudgeServedMismatch):
        OpenRouterTransport(CFG, client=_client(wrong)).create_batch([{"custom_id": "a-p00", "params": _params()}])


def test_run_round_chunks_at_the_batch_cap(tmp_path):
    from test_g7_judge import FakeBatches, _claim, _item, _msg, _wire

    items = [_item({"claims": [_claim()], "rationale": "r"}, iid=f"pej-{i:040x}") for i in range(5)]

    def script(r):
        it = next(x for x in items if x.item_id == r["custom_id"].rsplit("-", 1)[0])
        return _msg(_wire(it, 1))  # n = number of judged claims (each item has one claim)

    fb = FakeBatches(script)
    fb.max_batch_requests = 2
    out = run_round(items, "primary", CFG, fb, JudgeLedger(tmp_path / "l.jsonl"), sleep=lambda s: None)
    assert [len(r) for _, r in fb.created] == [2, 2, 1]
    assert all(o["status"] == "ok" for o in out.values()) and len(out) == 5


def test_credentials_presence_only(tmp_path, monkeypatch):
    cfg = copy.deepcopy(CFG)
    env = tmp_path / "x.env"
    env.write_text(f'# comment\nexport OPENROUTER_API_KEY="{FAKE_KEY}"\n')
    os.chmod(env, 0o664)
    cfg["transport"]["dotenv"] = str(env)  # absolute: PKG_ROOT / abs == abs
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    st = credentials_status(cfg)
    assert st["status"] == "present" and st["via"].startswith("dotenv:") and "warning" in st
    assert FAKE_KEY not in json.dumps(st)
    os.chmod(env, 0o600)
    assert "warning" not in credentials_status(cfg)
    assert J._openrouter_key(cfg["transport"])[0] == FAKE_KEY
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-env")
    assert credentials_status(cfg)["via"] == "env:OPENROUTER_API_KEY"
    monkeypatch.delenv("OPENROUTER_API_KEY")
    env.write_text("OTHER=1\n")
    assert credentials_status(cfg)["status"] == "blocked_missing_credentials"


# ------------------------------------------------------------------------------------------------ sync + abandon


class FakeSync:
    """Messages endpoint only; an open batch reports stalled, and is never collected once abandoned."""

    def __init__(self, script, open_status=None):
        self.script, self.calls, self.status_calls = script, [], 0
        self.open_status = open_status or {"status": "in_progress", "total": 2, "completed": 0}

    def create_message(self, params):
        self.calls.append(params)
        return self.script(params)

    def create_batch(self, requests):
        raise AssertionError("sync mode must not submit a batch")

    def batch_status(self, bid):
        self.status_calls += 1
        return False, self.open_status

    def batch_results(self, bid):
        raise AssertionError("an abandoned batch is never collected")


def test_sync_mode_abandons_stalled_batch_and_reissues_under_fresh_ids(tmp_path):
    from test_g7_judge import _claim, _item, _msg, _wire

    items = [_item({"claims": [_claim()], "rationale": "r"}, iid=f"pej-{i:040x}") for i in range(2)]

    def script(params):
        block = params["messages"][0]["content"][1]["text"]  # the answer block names its item id
        it = next(x for x in items if x.item_id in block)
        return {**_msg(_wire(it, 1))["message"], "_request_id": "gen-1"}

    led = JudgeLedger(tmp_path / "l.jsonl")
    stalled = [f"{it.item_id}-s00" for it in items]
    led.append("batch_created", role="second", retest=0, batch_id="batch-stalled", **{"pass": 0},
               custom_ids=stalled, config_sha256=CFG["_sha256"], transport="openrouter")

    class NoAbandon(FakeSync):
        def batch_status(self, bid):
            raise AssertionError("without --abandon-open-batches the open batch is collected, not skipped")

    # without the operator flag, run_round must wait for the open batch (here: the fake refuses), never re-issue
    with pytest.raises(AssertionError, match="collected"):
        run_round(items, "second", CFG, NoAbandon(script), led, sleep=lambda s: None, mode="sync")

    fs = FakeSync(script)
    out = run_round(items, "second", CFG, fs, led, sleep=lambda s: None, mode="sync", concurrency=2,
                    abandon_reason="stalled 0/2 for >2 h")
    recs = list(led.records())
    ab = [r for r in recs if r["event"] == "batch_abandoned"]
    assert len(ab) == 1 and ab[0]["custom_ids"] == stalled and ab[0]["status_at_abandon"]["completed"] == 0
    reqs = [r for r in recs if r["event"] == "request"]
    assert sorted(r["custom_id"] for r in reqs) == sorted(f"{it.item_id}-s02" for it in items)  # fresh ids
    assert all(r["mode"] == "sync" and r["pass"] == 0 for r in reqs)  # abandonment does not consume a pass
    assert len(fs.calls) == 2 and len(out) == 2
    assert {o["custom_id"] for o in out.values()} == {f"{it.item_id}-s02" for it in items}

    # resume: everything collected, nothing re-sent, the abandoned batch is not touched again
    fs2 = FakeSync(script)
    again = run_round(items, "second", CFG, fs2, led, sleep=lambda s: None, mode="sync")
    assert fs2.calls == [] and fs2.status_calls == 0
    assert {k: v["status"] for k, v in again.items()} == {k: v["status"] for k, v in out.items()}


def test_sync_mode_retries_transient_http_and_stops_on_served_mismatch(tmp_path):
    from test_g7_judge import _claim, _item, _msg, _wire

    it = _item({"claims": [_claim()], "rationale": "r"}, iid=f"pej-{7:040x}")
    seq = [OpenRouterHTTPError(429, "rate limited"), OpenRouterHTTPError(503, "upstream")]

    def flaky(params):
        if seq:
            raise seq.pop(0)
        return _msg(_wire(it, 1))["message"]

    slept = []
    out = run_round([it], "second", CFG, FakeSync(flaky), JudgeLedger(tmp_path / "a.jsonl"),
                    sleep=slept.append, mode="sync")
    assert out[it.item_id]["status"] == "ok" and slept == [15.0, 30.0]

    def hard(params):
        raise OpenRouterHTTPError(400, "bad request")

    out = run_round([it], "second", CFG, FakeSync(hard), JudgeLedger(tmp_path / "b.jsonl"),
                    sleep=lambda s: None, mode="sync")
    assert out[it.item_id]["status"] == "judge_failed"  # errored in pass 0 and pass 1, no in-place retry of a 400

    def wrong(params):
        raise JudgeServedMismatch("snapshot drift")

    led = JudgeLedger(tmp_path / "c.jsonl")
    with pytest.raises(JudgeServedMismatch):
        run_round([it], "second", CFG, FakeSync(wrong), led, sleep=lambda s: None, mode="sync")
    assert not [r for r in led.records() if r["event"] == "result"]  # nothing from a mismatched model is recorded


def test_sync_mode_sends_one_request_per_packet_before_its_followers(tmp_path):
    import dataclasses
    import threading
    import time as _t

    from test_g7_judge import _claim, _item, _msg, _wire

    base = [_item({"claims": [_claim()], "rationale": "r"}, iid=f"pej-{i:040x}") for i in range(9)]
    items = [dataclasses.replace(it, packet_key=f"pk{i // 3}") for i, it in enumerate(base)]  # 3 packets x 3 answers
    log, lock = [], threading.Lock()

    def script(params):
        block = params["messages"][0]["content"][1]["text"]
        it = next(x for x in items if x.item_id in block)
        with lock:
            log.append(("start", it.packet_key, it.item_id))
        _t.sleep(0.02)
        with lock:
            log.append(("end", it.packet_key, it.item_id))
        return _msg(_wire(it, 1))["message"]

    out = run_round(items, "second", CFG, FakeSync(script), JudgeLedger(tmp_path / "l.jsonl"), sleep=lambda s: None,
                    mode="sync", concurrency=6)
    assert all(o["status"] == "ok" for o in out.values()) and len(out) == 9
    for pk in ("pk0", "pk1", "pk2"):
        ev = [(e, i) for e, p, i in log if p == pk]
        leader = ev[0][1]
        first_end = next(k for k, (e, i) in enumerate(ev) if e == "end")
        assert ev[first_end][1] == leader  # the packet's first request returned before any other one started
        assert all(e == "end" or i == leader for e, i in ev[:first_end + 1])
    assert sum(1 for e, _, _ in log[:3] if e == "start") == 3  # the three leaders run concurrently


def test_http_402_stops_the_round_without_recording_or_freezing(tmp_path):
    from test_g7_judge import _claim, _item, _msg, _wire

    from perturb_eval.review.judge import JudgeCreditsExhausted

    items = [_item({"claims": [_claim()], "rationale": "r"}, iid=f"pej-{i:040x}") for i in range(3)]
    calls = []

    def broke(params):
        calls.append(1)
        raise JudgeCreditsExhausted(402, "would exceed your available credits")

    led = JudgeLedger(tmp_path / "l.jsonl")
    with pytest.raises(JudgeCreditsExhausted):
        run_round(items, "second", CFG, FakeSync(broke), led, sleep=lambda s: None, mode="sync", concurrency=1)
    recs = list(led.records())
    assert not [r for r in recs if r["event"] in ("result", "outcome")]  # no judge outcome was invented

    def script(params):
        block = params["messages"][0]["content"][1]["text"]
        it = next(x for x in items if x.item_id in block)
        return _msg(_wire(it, 1))["message"]

    out = run_round(items, "second", CFG, FakeSync(script), led, sleep=lambda s: None, mode="sync")  # resume later
    assert all(o["status"] == "ok" and o["pass"] == 0 for o in out.values())  # no retry pass was consumed

    def raw(req):  # the transport maps HTTP 402 to the credits exception
        return httpx.Response(402, json={"error": {"message": "would exceed your available credits"}})

    with pytest.raises(JudgeCreditsExhausted):
        OpenRouterTransport(CFG, client=_client(raw)).create_message(_params())


def test_battery_gate_needs_both_judges_on_every_anchor():
    from perturb_eval.review.battery import evaluate_round

    exps = [{"battery": "reference", "item_id": f"i{i}", "reference_id": "r"} for i in range(2)]
    unit = {"0": {"input_grounding": 2, "independent_support": 2, "molecular_semantics": 2,
                  "context_uncertainty": 2, "support_status": "supported"}}
    full = {f"i{i}": {m: {"units": unit} for m in ("adjudicated", "primary_only", "second_only", "conservative")}
            for i in range(2)}
    cfg = copy.deepcopy(CFG)
    assert evaluate_round(full, exps, cfg)["both_judges_complete"]["passed"]
    one = copy.deepcopy(full)
    one["i1"]["second_only"] = None  # the second judge has no verdict; adjudicated falls back to the primary
    r = evaluate_round(one, exps, cfg)
    assert r["both_judges_complete"] == {"passed": False, "missing_primary": 0, "missing_second": 1}
    assert r["gate"] is False


def test_batch_chunk_collects_each_batch_before_submitting_the_next(tmp_path):
    from test_g7_judge import FakeBatches, _claim, _item, _msg, _wire

    items = [_item({"claims": [_claim()], "rationale": "r"}, iid=f"pej-{i:040x}") for i in range(5)]
    events = []

    def script(r):
        it = next(x for x in items if x.item_id == r["custom_id"].rsplit("-", 1)[0])
        return _msg(_wire(it, 1))

    class Ordered(FakeBatches):
        def create_batch(self, requests):
            events.append(("create", len(requests)))
            return super().create_batch(requests)

        def batch_results(self, bid):
            events.append(("collect", bid))
            yield from super().batch_results(bid)

    out = run_round(items, "primary", CFG, Ordered(script), JudgeLedger(tmp_path / "l.jsonl"), sleep=lambda s: None,
                    batch_chunk=2)
    assert events == [("create", 2), ("collect", "msgbatch_1"), ("create", 2), ("collect", "msgbatch_2"),
                      ("create", 1), ("collect", "msgbatch_3")]
    assert all(o["status"] == "ok" for o in out.values()) and len(out) == 5
