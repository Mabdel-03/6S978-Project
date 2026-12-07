"""G5 chat engine + predict driver against a fake OpenAI-compatible server (no GPU).

Covers: declared sampling/seed/cap in the request body; thinking tokens counted separately; ok responses validate
through the front-end and are ledgered then replayed under the agent's request id; truncation -> length_limit;
context overflow -> length_limit/context_overflow; server 5xx -> service_error (infrastructure, never a zero);
templates without a system role get it merged; P04 symbols map to HGNC IDs or are dropped and counted;
served-config checks refuse a different model path or context length (hard stop); the live audit re-generates
exactly the selected requests and never adds ledger records.
"""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from perturb_eval.hashing import live_audit_selected, sha256_obj
from perturb_eval.models.prompting import PublicAssets
from perturb_eval.runs.predict import PlanItem, ServedConfigMismatch, build_request, check_served, run_plan
from perturb_eval.services.app import FrontEnd, FrontEndConfig
from perturb_eval.services.openai_engine import ChatEngine, split_thinking
from test_g5_prompting import _p03_episode  # noqa: E402

SERVING = {"max_model_len": 4096, "max_new_tokens": 512, "sampling": {"temperature": 0.6, "top_p": 0.95, "top_k": 20,
                                                                       "min_p": 0.0},
           "chat_template_kwargs": {"enable_thinking": True}, "system_role": "native"}


class Fake:
    """Programmable fake vLLM: mode decides the next chat completion."""

    def __init__(self):
        self.mode = "ok"
        self.bodies: list[dict] = []
        self.snapshot = "/snap/x"
        self.max_len = 4096

    def answer(self, body):
        ep_queries = [ln.split(" | ")[0] for ln in body["messages"][-1]["content"].splitlines()
                      if ln.startswith("q") and " | " in ln]
        ans = {"answers": [{"query_id": q, "probabilities": {"up": 0.1, "down": 0.2, "equivalent_mean": 0.7}}
                           for q in ep_queries]}
        return "<think>" + "reason " * 30 + "</think>\n" + json.dumps(ans)


def _server(fake: Fake):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, code, obj):
            b = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("content-type", "application/json")
            self.send_header("content-length", str(len(b)))
            self.end_headers()
            self.wfile.write(b)

        def do_GET(self):
            self._send(200, {"data": [{"id": "served", "root": fake.snapshot, "max_model_len": fake.max_len}]})

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["content-length"])))
            if self.path == "/tokenize":
                return self._send(200, {"count": len(body["prompt"].split()), "tokens": []})
            fake.bodies.append(body)
            m = fake.mode
            if m == "overflow":
                return self._send(400, {"error": {"message": "This model's maximum context length is 4096 tokens."}})
            if m == "crash":
                return self._send(500, {"error": {"message": "CUDA error"}})
            text = fake.answer(body)
            fin = "stop"
            if m == "length":
                text, fin = "<think>" + "x " * 50, "length"
            if m == "garbage":
                text = "I think it goes up."
            return self._send(200, {"choices": [{"message": {"content": text}, "finish_reason": fin}],
                                    "usage": {"prompt_tokens": 900, "completion_tokens": 77}})

    srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{srv.server_address[1]}"


@pytest.fixture()
def rig(tmp_path):
    fake = Fake()
    srv, url = _server(fake)
    ep, _ = _p03_episode()
    eng = ChatEngine("qwen3_8b_think", url, "k", "served", SERVING, PublicAssets(None),
                     report_path=tmp_path / "parse.jsonl", hardware="cpu-test")
    cfg = FrontEndConfig(run_id="r1", system_id="qwen3_8b_think", system_config_sha256="c" * 64,
                         model_manifest_sha256="d" * 64, token="t", run_dir=tmp_path / "run",
                         writer="w1")
    core = FrontEnd(cfg, eng)
    yield fake, url, ep, eng, core, tmp_path
    srv.shutdown()


def _req(ep, core, draw=0, **kw):
    return build_request(PlanItem(ep, sha256_obj(ep), draw, "P03"), run_id="r1", system_id="qwen3_8b_think",
                         system_config_sha256=core.cfg.system_config_sha256,
                         model_manifest_sha256=core.cfg.model_manifest_sha256, view="full",
                         max_generated_tokens=10_000, timeout_s=60.0, **kw)


def test_ok_path_declared_body_thinking_tokens_ledger_and_replay(rig):
    fake, url, ep, eng, core, tmp = rig
    req = _req(ep, core)
    resp = core.handle(req)
    assert resp["status"] == "ok" and resp["served_from"] == "generated"
    b = fake.bodies[-1]
    assert b["max_tokens"] == 512  # min(declared cap, budget)
    assert (b["temperature"], b["top_p"], b["top_k"], b["min_p"]) == (0.6, 0.95, 20, 0.0)
    assert b["chat_template_kwargs"] == {"enable_thinking": True} and b["seed"] == req.seed % 2 ** 31
    assert [m["role"] for m in b["messages"]] == ["system", "user"]
    assert resp["usage"]["prompt_tokens"] == 900 and resp["usage"]["generated_tokens"] == 77
    assert resp["usage"]["reasoning_tokens"] == 30  # counted on the think span only
    assert len(resp["submission"]["answers"]) == len(ep.queries)
    assert resp["input_transform_hash"] == sha256_obj({"endpoint": "/v1/chat/completions", "body": b})
    n = len(fake.bodies)
    again = core.handle(_req(ep, core).model_copy(update={"replay_only": True}))
    assert again["served_from"] == "ledger_replay" and len(fake.bodies) == n
    rep = [json.loads(x) for x in (tmp / "parse.jsonl").read_text().splitlines()]
    assert rep[-1]["n_answered"] == len(ep.queries) and rep[-1]["dropped"] == {}


def test_failures_are_typed(rig):
    fake, url, ep, eng, core, tmp = rig
    fake.mode = "length"
    r = core.handle(_req(ep, core, draw=1))
    assert r["status"] == "length_limit" and r["failure"]["code"] == "max_new_tokens" and r["usage"]["truncated"]
    fake.mode = "overflow"
    r = core.handle(_req(ep, core, draw=2))
    assert r["status"] == "length_limit" and r["failure"]["code"] == "context_overflow"
    fake.mode = "garbage"
    r = core.handle(_req(ep, core, draw=3))
    assert r["status"] == "invalid_output" and r["failure"]["code"] == "unparseable_json"
    assert r["native_output_ref"]  # raw kept
    fake.mode = "crash"
    r = core.handle(_req(ep, core, draw=4))
    assert r["status"] == "service_error" and r["error_code"] == "engine_crashed"
    assert core.ledger.get(r["request_id"]) is None  # infrastructure failures are never ledgered as results


def test_system_role_merge_and_split_thinking(rig):
    fake, url, ep, eng, core, tmp = rig
    eng2 = ChatEngine("mistral_7b_instruct_v0p2", url, "k", "served", {**SERVING, "system_role": "merge_into_first_user",
                                                                     "chat_template_kwargs": {}}, PublicAssets(None))
    m = eng2.messages(ep)
    assert [x["role"] for x in m] == ["user"] and m[0]["content"].startswith("You are an expert")
    assert split_thinking("<think>a</think>b") == ("a", "b")
    assert split_thinking("<think>unterminated") == ("unterminated", "")
    assert split_thinking("plain") == ("", "plain")


def test_p04_symbols_map_or_drop():
    import numpy as np

    eng = ChatEngine("q", "http://127.0.0.1:9", "k", "s", SERVING, PublicAssets(None),
                     gene_id_of=lambda g: {"TP53": "HGNC:11998", "HGNC:5": "HGNC:5"}.get(g))
    profs, st = eng._profiles([{"kind": "delta_profile", "genes": ["TP53", "HGNC:5", "NOTAGENE", "TP53"],
                                "values": [0.5, -1.0, 2.0, 0.1]}])
    d = {p.name: p for p in profs}
    assert d["delta_profile"].genes.tolist() == ["HGNC:11998", "HGNC:5"]
    assert d["ranked_genes"].genes.tolist() == ["HGNC:5", "HGNC:11998"]  # by |delta|
    assert np.array_equal(d["ranked_genes"].values, np.array([-1.0, 1.0], np.float32))
    assert st == {"listed": 4, "mapped": 2, "unmapped": 1, "duplicate_after_mapping": 1}


def test_p04_explicit_ranked_list_is_the_only_ranked_artifact():
    """P04 asks numeric_delta (q01 genes) and signed_rank (q02 ranked): one artifact per kind, q02 from the model's
    own list (G6 hand inspection: a derived second ranked_genes voided every two-query submission)."""
    import numpy as np

    from perturb_eval.schemas.submission import Submission

    ids = {"TP53": "HGNC:11998", "MYC": "HGNC:7553", "GATA1": "HGNC:4170"}
    eng = ChatEngine("q", "http://127.0.0.1:9", "k", "s", SERVING, PublicAssets(None), gene_id_of=ids.get)
    profs, st = eng._profiles([
        {"kind": "delta_profile", "genes": ["TP53", "MYC"], "values": [0.2, -0.9]},
        {"kind": "ranked_genes", "genes": ["GATA1", "TP53", "GATA1"], "values": [1.0, -1.0, 1.0]}])
    assert sorted(p.name for p in profs) == ["delta_profile", "ranked_genes"]
    d = {p.name: p for p in profs}
    assert d["ranked_genes"].genes.tolist() == ["HGNC:4170", "HGNC:11998"]  # the explicit list, in its order
    assert np.array_equal(d["ranked_genes"].values, np.array([1.0, -1.0], np.float32))
    assert st["duplicate_after_mapping"] == 1
    # the schema rule the bug tripped: a second artifact of one kind/path is rejected
    art = {"sha256": "0" * 64, "shape": [2], "gene_universe_sha256": "1" * 64, "reference_frame": "matched_control"}
    sub = {"schema_version": "1.0.0", "episode_id": "pe-x", "answers": [], "claims": [], "profile_artifacts": [
        {**art, "path": "profiles/ranked_genes.npz", "kind": "ranked_genes", "effect_scale": "signed_rank"},
        {**art, "path": "profiles/ranked_genes.npz", "kind": "ranked_genes", "effect_scale": "signed_rank"}]}
    import pytest
    with pytest.raises(Exception, match="duplicate profile artifact"):
        Submission.model_validate(sub)
    # q01 alone (q02 dropped or not asked): the derived |delta| list is still written
    profs, _ = eng._profiles([{"kind": "delta_profile", "genes": ["TP53", "MYC"], "values": [0.2, -0.9]}])
    assert {p.name: p.genes.tolist() for p in profs}["ranked_genes"] == ["HGNC:7553", "HGNC:11998"]


def test_served_config_checks(rig):
    fake, url, ep, eng, core, tmp = rig
    assert check_served(url, "k", "served", "/snap/x", 4096)["id"] == "served"
    with pytest.raises(ServedConfigMismatch):
        check_served(url, "k", "served", "/snap/OTHER", 4096)
    with pytest.raises(ServedConfigMismatch):
        check_served(url, "k", "served", "/snap/x", 8192)
    with pytest.raises(ServedConfigMismatch):
        check_served(url, "k", "other-name", "/snap/x", 4096)


def test_run_plan_audit_regenerates_selected_without_new_ledger_records(rig):
    fake, url, ep, eng, core, tmp = rig
    items = [PlanItem(ep, sha256_obj(ep), d, "P03") for d in range(12)]
    s = run_plan(core, items, run_id="r1", system_id="qwen3_8b_think",
                 system_config_sha256=core.cfg.system_config_sha256,
                 model_manifest_sha256=core.cfg.model_manifest_sha256, view="full", max_generated_tokens=512,
                 timeout_s=60.0, concurrency=4, audit_fraction=0.5, log=lambda *_: None)
    assert s["status"] == {"ok": 12} and s["infra_errors"] == 0
    rids = [_req(ep, core, draw=d).request_id for d in range(12)]
    sel = sum(live_audit_selected(r, 0.5) for r in rids)
    assert s["live_audit"]["selected"] == sel and len(fake.bodies) == 12 + sel
    assert len(core.ledger) == 12
    if sel:
        audit = (tmp / "run" / "audit").glob("*.jsonl")
        lines = [json.loads(x) for p in audit for x in p.read_text().splitlines()]
        assert len(lines) == sel and all(x["ledger_hit"] for x in lines)
    s2 = run_plan(core, items, run_id="r1", system_id="qwen3_8b_think",
                  system_config_sha256=core.cfg.system_config_sha256,
                  model_manifest_sha256=core.cfg.model_manifest_sha256, view="full", max_generated_tokens=512,
                  timeout_s=60.0, concurrency=4, audit_fraction=0.0, log=lambda *_: None)
    assert s2["served_from"] == {"ledger_replay": 12} and len(fake.bodies) == 12 + sel  # resume is free


def test_select_episodes_filters_ids_before_meta_lookup(tmp_path):
    """A family being rebuilt may briefly hold new episodes beside an old (or empty) meta index (DR-045): an id
    selection that excludes those episodes must not touch their meta."""
    import json as _json

    from perturb_eval.runs.predict import select_episodes

    d = tmp_path / "P05"
    (d / "index").mkdir(parents=True)
    (d / "public").mkdir()
    (d / "index" / "meta.jsonl").write_text(_json.dumps({"episode_id": "a", "partition": "dev"}) + "\n")
    (d / "public" / "episodes.jsonl").write_text("".join(_json.dumps({"episode_id": e}) + "\n" for e in ("a", "b")))
    assert [ep["episode_id"] for ep, _ in select_episodes(tmp_path, "P05", episode_ids={"a"})] == ["a"]
    assert select_episodes(tmp_path, "P05", episode_ids=set()) == []
