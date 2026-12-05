"""Claude backend behind the gateway, with a fake Messages client (no network, no key)."""
import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from dnaharness.serving import claude_backend as CB  # noqa: E402
from dnaharness.serving import gateway as G  # noqa: E402
from test_gateway import _admin, gw  # noqa: E402,F401  (fixture reuse)

CLAUDE = "claude-sonnet-5-5"


class FakeClaude:
    effort = "medium"

    def __init__(self, reply="Answer: melanoma", stop="end_turn", out_tokens=11, error=None):
        self.reply, self.stop, self.out_tokens, self.error = reply, stop, out_tokens, error
        self.calls = []

    async def complete(self, parts_messages, max_tokens):
        self.calls.append((parts_messages, max_tokens))
        if self.error:
            return {"error": self.error, "message": "boom"}
        return {"content": "" if self.stop == "refusal" else self.reply, "reasoning": "summary",
                "stop_reason": self.stop, "stop_details": None, "served_by": CLAUDE, "request_id": "req_x",
                "input_tokens": 50, "output_tokens": self.out_tokens, "cache_read_input_tokens": 40}


def _setup(gw, fake, **trial):
    gw.backends[CLAUDE] = {"api": fake}
    gw.handle_map = {"<DNA:" + "a" * 16 + ">": "sha_a"}
    c = TestClient(G.create_app(gw))
    c.post("/admin/trials", json={"token": "t", "model": CLAUDE, "arm": "rlm", "subcalls": True, **trial},
           headers=_admin())
    return c


def _chat(c, content, route="root"):
    return c.post(f"/t/t/{route}/v1/chat/completions",
                  json={"model": CLAUDE, "messages": [{"role": "system", "content": "sys"},
                                                      {"role": "user", "content": content}]})


def test_claude_route_shape_and_accounting(gw):
    fake = FakeClaude()
    c = _setup(gw, fake)
    r = _chat(c, "hello").json()
    assert r["choices"][0]["message"]["content"] == "Answer: melanoma"
    assert r["choices"][0]["message"]["reasoning_content"] == "summary"
    st = c.get("/admin/trials/t", headers=_admin()).json()
    assert st["completion_tokens"] == 11 and st["n_calls"]["root"] == 1


def test_handles_never_reach_claude(gw):
    fake = FakeClaude()
    c = _setup(gw, fake)
    assert _chat(c, "look at <DNA:" + "a" * 16 + "> please").status_code == 200
    parts = fake.calls[-1][0]
    assert all(kind == "text" for m in parts for kind, _ in m["parts"])
    assert "<DNA:" not in "".join(t for m in parts for _, t in m["parts"])


def test_trial_budget_caps_claude_max_tokens_and_429s(gw):
    fake = FakeClaude(out_tokens=30)
    c = _setup(gw, fake, max_generated_tokens=40)
    assert _chat(c, "a").status_code == 200
    assert fake.calls[-1][1] == 40
    assert _chat(c, "b").status_code == 200
    assert fake.calls[-1][1] == 10                     # remaining budget, not the policy cap
    assert _chat(c, "c").status_code == 429


def test_refusal_is_an_empty_answer_with_content_filter(gw):
    c = _setup(gw, FakeClaude(stop="refusal"))
    r = _chat(c, "x").json()["choices"][0]
    assert r["message"]["content"] == "" and r["finish_reason"] == "content_filter"


def test_api_error_is_surfaced(gw):
    c = _setup(gw, FakeClaude(error=502))
    assert _chat(c, "x").status_code == 502
    assert c.get("/admin/trials/t", headers=_admin()).json()["errors"] == 1


def test_to_messages_merges_and_alternates():
    sysmsg, msgs = CB.to_messages([
        {"role": "system", "parts": [("text", "S1")]},
        {"role": "assistant", "parts": [("text", "early")]},
        {"role": "user", "parts": [("text", "u1")]},
        {"role": "user", "parts": [("text", "u2")]},
        {"role": "assistant", "parts": [("text", "a1")]},
    ])
    assert sysmsg == "S1"
    assert [m["role"] for m in msgs] == ["user", "assistant", "user", "assistant", "user"]
    assert msgs[2]["content"] == "u1\n\nu2"


def test_to_messages_rejects_native_dna():
    with pytest.raises(ValueError):
        CB.to_messages([{"role": "user", "parts": [("dna", "sha")]}])


def test_backend_retries_transient_failures(monkeypatch):
    anthropic = pytest.importorskip("anthropic")
    import asyncio
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    b = CB.ClaudeBackend(CLAUDE)
    b.retry_base_s = 0.0
    calls = {"n": 0}

    class Msg:
        stop_reason, model, stop_details = "end_turn", CLAUDE, None
        content = [type("T", (), {"type": "text", "text": "ok"})()]
        usage = type("U", (), {"input_tokens": 3, "output_tokens": 2, "cache_read_input_tokens": 0,
                               "cache_creation_input_tokens": 0})()

    async def flaky(kw):
        calls["n"] += 1
        if calls["n"] < 3:
            raise anthropic.APIConnectionError(request=b.client._client.build_request("POST", "https://x"))
        return Msg()

    b._stream = flaky
    out = asyncio.run(b.complete([{"role": "user", "parts": [("text", "hi")]}], max_tokens=10))
    assert calls["n"] == 3 and out["content"] == "ok"

    async def down(kw):
        raise anthropic.APIConnectionError(request=b.client._client.build_request("POST", "https://x"))

    b._stream = down
    out = asyncio.run(b.complete([{"role": "user", "parts": [("text", "hi")]}], max_tokens=10))
    assert out["error"] == 502 and "after 4 attempts" in out["message"]


def test_api_rate_limit_is_not_reported_as_budget_exhaustion(monkeypatch):
    anthropic = pytest.importorskip("anthropic")
    import asyncio
    import httpx2
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    b = CB.ClaudeBackend(CLAUDE)
    b.retry_base_s = 0.0
    req = httpx2.Request("POST", "https://x")

    async def limited(kw):
        raise anthropic.RateLimitError("slow down", response=httpx2.Response(429, request=req), body=None)

    b._stream = limited
    out = asyncio.run(b.complete([{"role": "user", "parts": [("text", "hi")]}], max_tokens=10))
    assert out["error"] == 502 and "rate limit" in out["message"]
