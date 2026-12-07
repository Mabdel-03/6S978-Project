"""T-HARBOR-07: the gateway's opt-in `regmech` registration block (deterministic seed_base, per-episode handle
authorization, `dnaharness` response block, /admin/features) and a legacy pin: trials without the block keep the
exact legacy seed rule, response keys and /admin/trials payload."""
import asyncio
import hashlib
import json

import httpx
import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from dnaharness import config  # noqa: E402
from dnaharness.serving import gateway as G  # noqa: E402
from dnaharness.serving import native as N  # noqa: E402

H1, H2, H3 = "<DNA:00000000000000a1>", "<DNA:00000000000000b2>", "<DNA:00000000000000c3>"


class StubNativeRenderer:
    native = True
    stop_token_ids = [1]

    def build(self, res, enable_thinking=True):
        text = " ".join(t for m in res.messages for k, t in m["parts"] if k == "text")
        n_dna = 160 * len(res.dna_shas)
        ids = list(range(len(text.split())))
        if res.dna_shas:
            return {"prompt_embeds": None, "n_prompt": len(ids) + n_dna, "n_dna": n_dna, "text_ids": ids}
        return {"prompt": ids, "n_prompt": len(ids), "n_dna": 0}

    def count(self, text):
        return len(text.split())


@pytest.fixture()
def gw(tmp_path, monkeypatch):
    monkeypatch.setattr(N, "tensor_to_b64", lambda t: "stub-embeds")      # no torch in the CPU test env
    config.load_secrets(create=True)
    seen = []

    def handler(request: httpx.Request):
        seen.append(json.loads(request.content))
        return httpx.Response(200, json={"choices": [{"text": "<think>\nhmm\n</think>\n\n{\"a\": 1}",
                                                      "finish_reason": "stop"}], "usage": {"completion_tokens": 5}})
    g = G.Gateway.__new__(G.Gateway)
    g.secrets = config.load_secrets()
    g.policy_name = "sampled"
    g.policies = config.models()["decoding"]
    g.handle_map = {H1: "a" * 64, H2: "b" * 64, H3: "c" * 64}
    g.trials = {}
    g.session_defaults = {"arm": "mini_swe"}
    g.log_messages = False
    g.log_path = tmp_path / "calls.jsonl"
    g._log_lock = asyncio.Lock()
    g.client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    g.backends = {"m": {"cfg": {}, "renderer": StubNativeRenderer(), "url": "http://vllm/v1/completions"}}
    g._seen = seen
    return g


def _admin():
    return {"X-Admin-Key": config.load_secrets()["gateway_admin_key"]}


def _post(c, token, content):
    return c.post(f"/t/{token}/direct/v1/chat/completions",
                  json={"model": "m", "messages": [{"role": "user", "content": content}]})


def test_features_endpoint(gw):
    c = TestClient(G.create_app(gw))
    assert c.get("/admin/features").status_code == 401
    f = c.get("/admin/features", headers=_admin()).json()
    assert f["regmech"]["seed_base"] and f["regmech"]["allowed_handles"] and f["regmech"]["response_block"]


def test_regmech_seed_handles_and_block(gw):
    c = TestClient(G.create_app(gw))
    body = {"token": "t1", "model": "m", "arm": "regmech_direct", "max_generated_tokens": 12288, "max_child_calls": 0,
            "regmech": {"seed_base": "regmech|rel|task|m|regmech_sampled|a0", "allowed_handles": [H1, H2]}}
    reg = c.post("/admin/trials", json=body, headers=_admin())
    assert reg.status_code == 200 and "regmech" not in reg.json()           # TrialState payload unchanged
    r = _post(c, "t1", f"x {H1} y {H2} z").json()
    blk = r["dnaharness"]
    assert blk["seed"] == N.seed_from_base("regmech|rel|task|m|regmech_sampled|a0", 0) == gw._seen[-1]["seed"]
    assert blk["handles_resolved"] == 2 and blk["dna_shas"] == ["a" * 64, "b" * 64]
    assert blk["n_dna"] == 320 and len(blk["prompt_fingerprint"]) == 64
    pol = config.models()["decoding"]["sampled"]
    assert blk["decoding"]["temperature"] == pol["temperature"] and blk["policy"] == "sampled"
    assert r["choices"][0]["message"]["content"] == '{"a": 1}'
    # same seed_base + call index -> same seed on a second trial (Harbor vs batch); next call index differs
    c.post("/admin/trials", json={**body, "token": "t2"}, headers=_admin())
    r2 = _post(c, "t2", f"x {H1} y {H2} z").json()["dnaharness"]
    assert r2["seed"] == blk["seed"] and r2["prompt_fingerprint"] == blk["prompt_fingerprint"]
    assert _post(c, "t2", f"x {H1}").json()["dnaharness"]["seed"] == N.seed_from_base(body["regmech"]["seed_base"], 1)


def test_regmech_unauthorized_handle_403(gw):
    c = TestClient(G.create_app(gw))
    c.post("/admin/trials", json={"token": "t", "model": "m", "arm": "regmech_direct",
                                  "regmech": {"seed_base": "s", "allowed_handles": [H1]}}, headers=_admin())
    r = _post(c, "t", f"{H1} and {H3}")
    assert r.status_code == 403 and H3 not in r.text and "c" * 64 not in r.text
    assert not gw._seen                                                         # never reached the backend


def test_regmech_bad_block_rejected(gw):
    c = TestClient(G.create_app(gw))
    assert c.post("/admin/trials", json={"token": "t", "model": "m", "arm": "x", "regmech": {"seed_base": ""}},
                  headers=_admin()).status_code == 400
    assert c.post("/admin/trials", json={"token": "t", "model": "m", "arm": "x",
                                         "regmech": {"seed_base": "s", "allowed_handles": ["nope"]}},
                  headers=_admin()).status_code == 400


def test_legacy_path_unchanged(gw):
    c = TestClient(G.create_app(gw))
    reg = c.post("/admin/trials", json={"token": "L", "model": "m", "arm": "direct:auto"}, headers=_admin()).json()
    assert set(reg) == {"key", "model", "arm", "subcalls", "tool", "fm", "max_generated_tokens", "max_child_calls",
                        "episode_id", "policy", "n_calls", "blocked_child_calls", "fm_calls", "blocked_fm_calls",
                        "prompt_tokens", "dna_positions", "completion_tokens", "reasoning_tokens",
                        "truncated_in_think", "budget_exhausted", "errors", "next_call", "t_first", "t_last"}
    r = _post(c, "L", f"legacy {H3}").json()                                     # no allowlist on legacy trials
    assert "dnaharness" not in r and set(r) == {"id", "object", "created", "model", "choices", "usage"}
    assert gw._seen[-1]["seed"] == int(hashlib.sha256(b"L|0").hexdigest()[:8], 16)
    rec = json.loads(gw.log_path.read_text().splitlines()[-1])
    assert "regmech" not in rec
