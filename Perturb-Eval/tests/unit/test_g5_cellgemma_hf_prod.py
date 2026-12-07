"""DR-004 CellGemma HF production path: the engine namespaces the cache (a vLLM record is never read as HF and vice
versa); an hf_batch runtime is cache-only (a miss is infrastructure, never a degraded answer); the planning collector
records misses without writing anything; the batch generator writes the runtime's exact paths, once, with an
order-invariant batch seed; the system config carries the HF generator identity instead of the vLLM overlay."""

from __future__ import annotations

import json
import threading

import pytest

from perturb_eval.engines import cellgemma_hf as hf
from perturb_eval.services.cellgemma_engine import CellGemmaRuntime, ProfileSpec
from perturb_eval.services.engine import EngineUnavailable

KEY = "ab" * 32


def _rt(tmp_path, engine, collector=None):
    rt = CellGemmaRuntime.__new__(CellGemmaRuntime)
    rt.cache_dir, rt.engine, rt.collector, rt.base_url = tmp_path, engine, collector, None
    rt._locks, rt._glock = {}, threading.Lock()
    rt.prompt = lambda spec: f"PROMPT[{spec.key[:4]}]"
    return rt


def _spec():
    return ProfileSpec(KEY, "toy", "ctrl-0123456789ab", "Gene knockdown: G1", {"unsupported": False})


def test_hf_runtime_is_cache_only_and_engine_namespaced(tmp_path):
    rt = _rt(tmp_path, "hf_batch")
    with pytest.raises(EngineUnavailable, match="not pre-generated"):
        rt.generation(_spec(), 0)
    p = hf.record_path(tmp_path, KEY, 0, False)
    assert p == rt._path(KEY, 0, False) and hf.record_path(tmp_path, KEY, 1, True) == rt._path(KEY, 1, True)
    assert hf._atomic_json(p, {"engine": "hf_batch", "text": "+G1 -G2", "finish_reason": "stop"})
    gen, now = rt.generation(_spec(), 0)
    assert gen["text"] == "+G1 -G2" and now is False
    # write-once: a second writer of the same record is refused and the first record stays
    assert not hf._atomic_json(p, {"engine": "hf_batch", "text": "other"})
    assert json.loads(p.read_text())["text"] == "+G1 -G2"
    # a record of another engine at an hf path is refused (and an old engine-less record counts as vLLM)
    q = hf.record_path(tmp_path, KEY, 2, False)
    hf._atomic_json(q, {"text": "+G9", "finish_reason": "stop"})
    with pytest.raises(EngineUnavailable, match="engine"):
        rt.generation(_spec(), 2)
    assert _rt(tmp_path, "vllm").generation(_spec(), 2)[0]["text"] == "+G9"
    with pytest.raises(EngineUnavailable, match="engine"):
        _rt(tmp_path, "vllm").generation(_spec(), 0)


def test_collector_records_misses_and_writes_nothing(tmp_path):
    coll: dict = {}
    rt = _rt(tmp_path, "hf_batch", coll)
    gen, now = rt.generation(_spec(), 0)
    rt.generation(_spec(), 0, audit=True)
    rt.generation(_spec(), 0)  # duplicate request: one entry
    assert gen["text"] == "" and now is False
    assert set(coll) == {(KEY, 0, False), (KEY, 0, True)}
    assert coll[(KEY, 0, True)]["prompt"] == "PROMPT[abab]" and coll[(KEY, 0, True)]["engine"] == "hf_batch"
    assert not any(tmp_path.rglob("*.json"))


def test_batches_and_seed_are_deterministic_and_order_invariant():
    rows = [{"key": f"{i:064x}", "draw": i % 2, "audit": False, "prompt": "x" * (100 - i)} for i in range(19)]
    b1, b2 = hf.plan_batches(rows, 8), hf.plan_batches(list(reversed(rows)), 8)
    assert [[r["key"] for r in b] for b in b1] == [[r["key"] for r in b] for b in b2]
    assert [len(b) for b in b1] == [8, 8, 3]
    m = [(r["key"], r["draw"], r["audit"]) for r in b1[0]]
    assert hf.batch_seed(m) == hf.batch_seed(list(reversed(m))) and 0 <= hf.batch_seed(m) < 2 ** 31
    assert hf.batch_seed(m) != hf.batch_seed(m[:-1])


def test_system_config_engine_identity():
    from perturb_eval.models import manifest as mf
    from perturb_eval.models.cellgemma_plan import engine_name, generation_engine

    assert generation_engine() == "hf_batch" and engine_name() == "hf-cellgemma"
    h, v = mf.system_config("cellgemma_e4b", "hf-cellgemma"), mf.system_config("cellgemma_e4b", "vllm-cellgemma")
    assert "overlay" not in h and "vllm_defaults" not in h and len(h["hf_generation"]["generator_sha256"]) == 64
    assert h["hf_generation"]["batch_size"] == 8 and "overlay" in v
    assert mf.system_config_sha256("cellgemma_e4b", "hf-cellgemma") != mf.system_config_sha256(
        "cellgemma_e4b", "vllm-cellgemma")
    comp = mf.system_config("cellgemma_plus_qwen3_8b", "vllm-composite")
    assert comp["tool"]["engine"] == "hf-cellgemma"
    with pytest.raises(mf.ManifestError):
        mf.system_config("cellgemma_e4b", "sglang-cellgemma")


def test_generation_accounting_counts_each_cached_record_once(tmp_path):
    rt = _rt(tmp_path, "hf_batch")
    rt.read_records = {}
    hf._atomic_json(hf.record_path(tmp_path, KEY, 0, False),
                    {"schema": "pe-cellgemma-generation-1", "engine": "hf_batch", "text": "+G1", "finish_reason":
                     "length", "prompt_tokens": 100, "completion_tokens": 50, "wall_s": 2.5, "batch_size": 8})
    hf._atomic_json(hf.record_path(tmp_path, KEY, 0, True),
                    {"schema": "pe-cellgemma-generation-1", "engine": "hf_batch", "text": "+G2", "finish_reason":
                     "stop", "prompt_tokens": 100, "completion_tokens": None, "wall_s": 1.0, "batch_size": 8,
                     "audit": True})
    for _ in range(3):  # reuse across requests is not counted again
        rt.generation(_spec(), 0)
    acc = rt.generation_accounting()
    assert acc["n_records"] == 1 and acc["prompt_tokens"] == 100 and acc["completion_tokens"] == 50
    assert acc["finish_length"] == 1 and acc["batch_wall_s_attributed"] == 2.5
    rt.generation(_spec(), 0, audit=True)
    acc = rt.generation_accounting()
    assert acc["n_records"] == 2 and acc["n_audit_records"] == 1
    assert acc["completion_tokens"] is None and acc["prompt_tokens"] == 200  # a missing count is never summed as 0
