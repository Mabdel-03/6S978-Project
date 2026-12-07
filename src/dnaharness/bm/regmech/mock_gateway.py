"""CPU smoke gateway: the REAL `serving.gateway.Gateway` (registration, regmech seed policy, handle authorization,
apply_handle_policy, budgets, call log, response block) with a stub renderer and an in-process fake vLLM.

The stub renderer encodes the rendered text as byte ids, so the fake backend can read the prompt back and answer
with a schema-valid RegMech envelope (episode_id and target ids parsed from the prompt; point 0). Models:
`mock-text` (text-only) and `mock-native` (accepts DNA slots; 160 positions per sequence).

    python -m dnaharness.bm.regmech.mock_gateway --meta-dirs <release>/_meta --log-dir <dir> --port <p>
"""
from __future__ import annotations

import argparse
import asyncio
import json
import re
from pathlib import Path

import httpx

from dnaharness import config
from dnaharness.serving import gateway as G
from dnaharness.serving import native as N

EP_RE = re.compile(r'"episode_id": "(ep_[0-9a-f]{16})"')
TG_RE = re.compile(r'"target_id": "(target_[a-z0-9_]+)"')


class StubRenderer:
    stop_token_ids = [0]

    def __init__(self, native: bool):
        self.native = native

    def build(self, res, enable_thinking: bool = True) -> dict:
        if res.dna_shas and not self.native:
            raise N.HandleError("this model has no native DNA interface")
        text = "".join(t if k == "text" else "<|dna|>" for m in res.messages for k, t in m["parts"])
        ids = list(text.encode("utf-8"))
        n_dna = 160 * len(res.dna_shas)
        return {"prompt": ids, "n_prompt": len(ids) + n_dna, "n_dna": n_dna}

    def count(self, text: str) -> int:
        return len(text.split()) if text else 0


def fake_vllm(request: httpx.Request) -> httpx.Response:
    body = json.loads(request.content)
    text = bytes(body.get("prompt") or []).decode("utf-8", errors="replace")
    m = EP_RE.search(text)
    tids = []
    for t in TG_RE.findall(text):
        if t not in tids:
            tids.append(t)
    if "regmech.answer_min.v1" in text:
        ans = "Answer: 0"
    else:
        ans = json.dumps({"schema_version": "regmech.answer.v1", "episode_id": m.group(1) if m else "ep_unknown",
                          "predictions": [{"target_id": t, "point": 0} for t in tids], "claims": [],
                          "limitations": ["mock backend"]})
    out = "<think>\nmock reasoning\n</think>\n\n" + ans
    return httpx.Response(200, json={"choices": [{"text": out, "finish_reason": "stop"}],
                                     "usage": {"completion_tokens": len(out.split())}})


def build_gateway(meta_dirs, log_dir: str, policy: str = "sampled") -> G.Gateway:
    g = G.Gateway.__new__(G.Gateway)
    g.secrets = config.load_secrets()
    g.policy_name = policy
    g.policies = config.models()["decoding"]
    g.handle_map = N.load_handle_map(list(meta_dirs))
    g.scores = None
    g.trials = {}
    g.session_defaults = {"arm": "mini_swe"}
    g.log_messages = False
    Path(log_dir).mkdir(parents=True, exist_ok=True)
    g.log_path = Path(log_dir) / "calls.jsonl"
    g._log_lock = asyncio.Lock()
    g.client = httpx.AsyncClient(transport=httpx.MockTransport(fake_vllm))
    g.backends = {"mock-text": {"cfg": {"native_dna": False}, "renderer": StubRenderer(False),
                                "url": "http://mock/v1/completions"},
                  "mock-native": {"cfg": {"native_dna": True}, "renderer": StubRenderer(True),
                                  "url": "http://mock/v1/completions"}}
    g.evo2_missing = {}
    return g


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--meta-dirs", nargs="*", default=[])
    ap.add_argument("--log-dir", required=True)
    ap.add_argument("--port", type=int, default=int(config.paths()["gateway_port"]))
    a = ap.parse_args(argv)
    import uvicorn
    uvicorn.run(G.create_app(build_gateway(a.meta_dirs, a.log_dir)), host="127.0.0.1", port=a.port,
                log_level="warning")


if __name__ == "__main__":
    main()
