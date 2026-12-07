"""RegMech freeze + preflight + gates on a micro eval release in the session's temp DNAH_ROOT (never the real one)."""
from __future__ import annotations

import json
import os
import stat
from pathlib import Path

import pytest
import yaml

from dnaharness import config
from dnaharness.bm.regmech import freeze as F
from dnaharness.bm.regmech import gates as GT
from dnaharness.bm.regmech.contracts import ContractError
from dnaharness.bm.regmech.harbor_export import MANIFEST, RegMechReleaseWriter, sha256_file, verify_release
from dnaharness.bm.regmech.release import episodes_for

FAM = "bm-regmech-test"
REL = {"tier": "smoke", "seed": 5, "b_split": "dev", "n_b_families": 3, "n_default": 2, "days": [0, 3],
       "conditions": "all"}


def _root() -> Path:
    r = Path(config.path("root"))
    assert "/orcd/data/lhtsai" not in str(r), "tests must never touch the real root"
    return r


def _build(name, purpose, synth, conditions, tmp_path, sif_bytes=b"sif-bytes"):
    sif = tmp_path / f"{name}.sif"
    sif.write_bytes(sif_bytes)
    out = Path(config.path("datasets")) / FAM
    with RegMechReleaseWriter(FAM, name, purpose if purpose != "eval" else "eval", purpose, conditions,
                              out_root=out, sif=str(sif),
                              provenance={"test": True, "sif_sha256": sha256_file(sif)}) as w:
        for ep in episodes_for({**REL, "name": name}, conditions, synth):
            w.add(ep)
        w.close()
    return out / name, sif


def _fill_caches(root: Path):
    for name in ("evo2_cache_te", "evo2_cache"):
        d = Path(config.path(name))
        d.mkdir(parents=True, exist_ok=True)
        for x in (root / "_meta" / "payload.jsonl").read_text().splitlines():
            (d / f"{json.loads(x)['sha']}.pt").write_bytes(b"")


def _g9(status="inconclusive:exploratory"):
    p = _root() / "bm" / "regmech" / "step0"
    p.mkdir(parents=True, exist_ok=True)
    (p / "g9.json").write_text(json.dumps({"status": status}))


def _unlock(root: Path):
    for dp, dns, fns in os.walk(root):
        for n in dns + fns:
            q = Path(dp) / n
            q.chmod(q.stat().st_mode | stat.S_IWUSR)
    root.chmod(root.stat().st_mode | stat.S_IWUSR)


def test_freeze_refuses_non_eval(synth, conditions, tmp_path):
    _build("p_v1", "plumbing", synth, conditions, tmp_path)
    with pytest.raises(ContractError, match="only eval"):
        F.freeze(f"{FAM}/p_v1", str(tmp_path / "fl.yaml"), results_root=tmp_path / "res")


def test_freeze_records_locks_and_refuses_twice(synth, conditions, tmp_path):
    root, sif = _build("e_v1", "eval", synth, conditions, tmp_path)
    fl = tmp_path / "freeze_list.yaml"
    fl.write_text("budget: 12288\n")
    # preconditions: no G9 record yet -> STOP
    gp = _root() / "bm" / "regmech" / "step0" / "g9.json"
    if gp.exists():
        gp.unlink()
    _fill_caches(root)
    with pytest.raises(ContractError, match="G9"):
        F.freeze(f"{FAM}/e_v1", str(fl), results_root=tmp_path / "res")
    _g9()
    try:
        rec = F.freeze(f"{FAM}/e_v1", str(fl), results_root=tmp_path / "res")
        man = json.loads((root / MANIFEST).read_text())
        assert man["frozen"]["record_sha256"] and rec["merkle_sha256"] == man["merkle_sha256"]
        assert rec["g9"]["status"] == "inconclusive:exploratory" and rec["freeze_list_sha256"] == sha256_file(fl)
        assert rec["analysis_plan_sha256"] and rec["sif_sha256"] == sha256_file(sif)
        assert (tmp_path / "res" / "e_v1" / "freeze_record.json").exists()
        assert verify_release(root)["n_tasks"] == rec["n_tasks"]          # manifest sits outside the merkle
        some_task = next(root.glob("*/*/instruction.md"))
        assert not (some_task.stat().st_mode & stat.S_IWUSR)               # tree is read-only
        with pytest.raises(ContractError, match="already frozen"):
            F.freeze(f"{FAM}/e_v1", str(fl), results_root=tmp_path / "res")
    finally:
        _unlock(root)


def test_freeze_refuses_sif_mismatch_and_cache_gap(synth, conditions, tmp_path):
    root, sif = _build("e_v2", "eval", synth, conditions, tmp_path)
    fl = tmp_path / "fl.yaml"
    fl.write_text("x: 1\n")
    _g9()
    sif.write_bytes(b"tampered")
    with pytest.raises(ContractError, match="SIF"):
        F.freeze(f"{FAM}/e_v2", str(fl), results_root=tmp_path / "res")
    root2, _ = _build("e_v3", "eval", synth, conditions, tmp_path)
    payload = [json.loads(x) for x in (root2 / "_meta" / "payload.jsonl").read_text().splitlines()]
    if not payload:
        pytest.skip("micro release carries no native payload")
    _fill_caches(root2)
    (Path(config.path("evo2_cache_te")) / f"{payload[0]['sha']}.pt").unlink()
    with pytest.raises(ContractError, match="official Evo2 cache incomplete"):
        F.freeze(f"{FAM}/e_v3", str(fl), results_root=tmp_path / "res")


def test_preflight(synth, conditions, tmp_path):
    root, _ = _build("d_v1", "plumbing", synth, conditions, tmp_path)
    plan = {"schema_version": "regmech.plan.v1", "name": "t", "purpose": "plumbing", "release": f"{FAM}/d_v1",
            "conditions": "all", "attempts": 1, "policy": "regmech_greedy",
            "cells": [{"arm": "regmech_direct", "model": "qwen3-1.7b"}, {"arm": "oracle", "model": None}]}
    pp = tmp_path / "plan.yaml"
    pp.write_text(yaml.safe_dump(plan))
    r = F.preflight(str(pp))
    assert r["passed"], r["errors"]
    assert r["models"]["qwen3-1.7b"]["n_conditions"] > 0
    plan["policy"] = "no_such_policy"
    pp.write_text(yaml.safe_dump(plan))
    assert any("unknown decoding policy" in e for e in F.preflight(str(pp))["errors"])
    plan.update(policy="regmech_greedy", purpose="eval")
    pp.write_text(yaml.safe_dump(plan))
    assert "eval plan on an unfrozen release" in F.preflight(str(pp))["errors"]
    plan.update(purpose="plumbing", cells=[{"arm": "regmech_direct", "model": "chatnt"}])
    pp.write_text(yaml.safe_dump(plan))
    assert F.preflight(str(pp))["models"]["chatnt"]["n_conditions"] == 0      # declared unsupported


# ------------------------------------------------------------------------------------------------- gates

GATES = yaml.safe_load((Path(__file__).resolve().parents[2] / "configs" / "regmech" / "gates.yaml").read_text())


def _analysis(h1=True, h2=True, collapsed=False, depth_key="4"):
    return {
        "g9_status": "pass:validated",
        "holm": {"m|H1:raw": {"reject": h1}, "m|H2:raw": {"reject": h2}, "m|c_raw|H4": {"reject": True}},
        "B": {"m": {"contrasts": {"H1:raw": {}, "H2:raw": {}, "H3:raw:B1": {"lo": 0.01}, "H3:raw:B0": {"lo": 0.02}},
                    "collapse": {"b_missing_raw": {"collapsed": collapsed}}}},
        "C": {"cells": {"m|c_raw": {"pair_E0E1": 0.4, "pair_E0E2": 0.5, "invariance_E3": 0.9, "collapsed": False},
                        "m|c_atoms_raw": {"accuracy": 0.8},
                        "m|c_symbolic": {"accuracy_heldout": 0.85, "by_depth": {depth_key: 0.7}}}},
        "A_atomic_sanity": {"m|a_observed_1ctx": {"accuracy": 0.95},
                            "m|a_premise": {"by_variant": {"update": 0.9, "invariance": 0.95, "relabel": 0.93}}},
    }


def test_g11_claims():
    per = GT.g11(GATES, _analysis())["per_model"]["m"]
    assert per["incremental_sequence_value_supported"] and per["empirical_prediction_supported"]
    assert per["grounded_compositional_behavior_supported:c_raw"]
    assert not GT.g11(GATES, _analysis(collapsed=True))["per_model"]["m"]["incremental_sequence_value_supported"]
    assert not GT.g11(GATES, _analysis(h2=False))["per_model"]["m"]["incremental_sequence_value_supported"]


def test_g10_per_model():
    assert GT.g10(GATES, _analysis())["per_model"]["m"]["pass"]
    assert not GT.g10(GATES, _analysis(depth_key="4.0"))["per_model"]["m"]["pass"]   # analysis must key "4"


def test_model_cache_batch_only_models():
    """Batch-only native models are not in configs/models.yaml: their Evo2 cache comes from the batch runner's table,
    so preflight checks the cache the batch run will actually read."""
    from dnaharness.bm.regmech.batch import BATCH_MODELS
    root = Path(config.path("root"))
    assert F._model_cache("bioposttrain-1.7b-dna-rl") == root / "evo2_cache_te"
    assert BATCH_MODELS["bioposttrain-1.7b-dna-rl"][3] == "official"
    assert F._model_cache("qwen3-4b") is None
    with pytest.raises(KeyError):
        F._model_cache("no-such-model")
    assert all(v[1] for k, v in BATCH_MODELS.items() if not v[0].startswith("local:")), "pin every HF revision"
