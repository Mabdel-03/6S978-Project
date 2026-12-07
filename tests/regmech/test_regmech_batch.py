"""Harbor-vs-batch agreement on CPU (plan D3): for real synthetic-release tasks, the native batch runner's
`prepare` (render -> handle policy -> renderer.build -> seed -> budget -> fingerprint) must equal what the REAL
Gateway computes and echoes for RegMechDirectAgent's registration + direct call: render SHA, prompt
fingerprint, seed and effective decoding, for native and text models and for every attempt."""
import json
from pathlib import Path

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from dnaharness import config  # noqa: E402
from dnaharness.bm.regmech import batch as B  # noqa: E402
from dnaharness.bm.regmech.harbor_export import RegMechReleaseWriter  # noqa: E402
from dnaharness.bm.regmech.mock_gateway import build_gateway  # noqa: E402
from dnaharness.bm.regmech.release import episodes_for  # noqa: E402
from dnaharness.bm.regmech.render import render_messages  # noqa: E402
from dnaharness.bm.regmech.render import seed_base_for  # noqa: E402
from dnaharness.serving import gateway as G  # noqa: E402
from dnaharness.serving import native as N  # noqa: E402

CONDS = ["sanity_json", "b_missing_raw", "b_missing_native", "atomic_native"]
REL = {"name": "tb_v1", "tier": "smoke", "seed": 9, "b_split": "dev", "n_b_families": 2, "n_default": 2,
       "days": [3], "conditions": CONDS}
POLICY = "regmech_greedy"


@pytest.fixture(scope="module")
def release(synth, conditions):
    with RegMechReleaseWriter("regmech-smoke", "tb_v1", "plumbing", "plumbing", conditions,
                              sif="/nonexistent/test.sif", provenance={"test": True}) as w:
        for ep in episodes_for(REL, conditions, synth):
            w.add(ep)
        w.close()
    root = Path(config.path("datasets")) / "bm-regmech-smoke" / "tb_v1"
    rows = [json.loads(x) for x in (root / "_meta" / "index.jsonl").read_text().splitlines()]
    return root, rows


def _gateway_echo(c, admin, root, row, model, attempt):
    instr, inputs = B.public_task(root, row["condition"], row["task_name"])
    rr = render_messages(instr, inputs, inputs["representation"])
    sb = seed_base_for(inputs["episode_id"], model, POLICY, attempt)
    tok = f"t{abs(hash((row['task_name'], model, attempt))):x}"
    r = c.post("/admin/trials", headers=admin, json={
        "token": tok, "model": model, "arm": "regmech_direct", "subcalls": False, "tool": False, "fm": False,
        "episode_id": inputs["episode_id"], "max_generated_tokens": 12288, "max_child_calls": 0, "policy": POLICY,
        "regmech": {"seed_base": sb, "allowed_handles": list(rr.slot_handles), "capability_id": "test"}})
    assert r.status_code == 200, r.text
    out = c.post(f"/t/{tok}/direct/v1/chat/completions", json={"model": model, "messages": rr.messages})
    assert out.status_code == 200, out.text
    return rr.render_sha256, out.json()["dnaharness"]


@pytest.mark.parametrize("model,native", [("mock-native", True), ("mock-text", False)])
def test_batch_prepare_equals_gateway(release, tmp_path, model, native):
    root, rows = release
    config.load_secrets(create=True)
    gw = build_gateway([str(root / "_meta")], str(tmp_path / "gwlog"))
    c = TestClient(G.create_app(gw))
    admin = {"X-Admin-Key": config.load_secrets()["gateway_admin_key"]}
    pol = dict(config.models()["decoding"][POLICY])
    hm = N.load_handle_map([str(root / "_meta")])
    rows = [r for r in rows if native or r["condition"] not in ("b_missing_native", "atomic_native")]
    assert rows
    led = [{"task_name": r["task_name"], "condition": r["condition"], "attempt_index": k, "label": f"x:a{k}",
            "episode_id": r["episode_id"]} for r in rows for k in (0, 1)]
    prep = B.prepare(led, root, model, pol, POLICY, hm, gw.backends[model]["renderer"], gw.max_model_len, 12288)
    seeds = {}
    for p in prep:
        rsha, blk = _gateway_echo(c, admin, root, {"task_name": p["row"]["task_name"],
                                                   "condition": p["row"]["condition"]}, model, p["row"]["attempt_index"])
        assert rsha == p["rr"].render_sha256
        assert blk["prompt_fingerprint"] == p["fingerprint"]
        assert blk["seed"] == p["seed"]
        assert blk["decoding"]["max_tokens"] == p["max_tokens"]
        assert (blk["decoding"]["temperature"], blk["decoding"]["top_p"], blk["decoding"]["top_k"]) == \
            (pol["temperature"], pol["top_p"], pol["top_k"])
        assert blk["handles_resolved"] == len(p["rr"].slot_handles) and blk["handles_neutralized"] == 0
        seeds.setdefault(p["row"]["task_name"], set()).add(p["seed"])
    assert all(len(s) == 2 for s in seeds.values())          # attempts get distinct seeds


def test_batch_path_imports_without_harbor():
    """The batch runner executes in the vLLM env, which has no harbor: importing it and running prepare()'s lazy
    imports must not touch harbor (regression: the seed rule used to live in harbor_ext.regmech_agents)."""
    import subprocess
    import sys
    code = ("import sys, importlib.abc\n"
            "class Block(importlib.abc.MetaPathFinder):\n"
            "    def find_spec(self, name, path=None, target=None):\n"
            "        if name == 'harbor' or name.startswith('harbor.'):\n"
            "            raise ImportError('harbor blocked')\n"
            "sys.meta_path.insert(0, Block())\n"
            "from dnaharness.bm.regmech import batch as B\n"
            "assert B.prepare([], None, 'm', {}, 'p', {}, None, 0, 0) == []\n"
            "from dnaharness.bm.regmech.render import seed_base_for\n"
            "print(seed_base_for('e', 'm', 'p', 1))\n")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=300)
    assert out.returncode == 0, out.stderr[-2000:]
    assert out.stdout.strip() == "regmech|e|m|p|a1"


def test_batch_cell_policy_and_budget_follow_the_plan_cell():
    """A per-model policy / budget (M2 freeze item 4) must reach the batch path exactly as it reaches Harbor."""
    from dnaharness.bm.regmech.batch import cell_for
    plan = {"policy": "regmech_sampled", "cells": [
        {"arm": "regmech_direct", "model": "qwen3-4b"},
        {"arm": "regmech_direct", "model": "bioposttrain-1.7b-dna-rl", "policy": "regmech_sampled_16k",
         "kwargs": {"max_generated_tokens": 16384}}]}
    assert cell_for(plan, "qwen3-4b") == {"arm": "regmech_direct", "model": "qwen3-4b"}
    c = cell_for(plan, "bioposttrain-1.7b-dna-rl")
    assert c["policy"] == "regmech_sampled_16k" and c["kwargs"]["max_generated_tokens"] == 16384
    assert cell_for(plan, "absent") == {}
    from dnaharness import config
    pol = config.models()["decoding"]
    assert pol["regmech_sampled_16k"]["max_tokens"] == 16384
    assert {k: v for k, v in pol["regmech_sampled_16k"].items() if k != "max_tokens"} == \
        {k: v for k, v in pol["regmech_sampled"].items() if k != "max_tokens"}
