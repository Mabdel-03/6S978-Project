"""VEP Stage 5 Evo2 score tool: score lookup, gateway /fm route authorization, driver tool, harness subset."""
import asyncio
import json

import httpx
import pytest

pd = pytest.importorskip("pandas")
pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from dnaharness import config, jobs  # noqa: E402
from dnaharness.runtime import prompts  # noqa: E402
from dnaharness.serving import evo2_score as ES  # noqa: E402
from dnaharness.serving import gateway as G  # noqa: E402


@pytest.fixture()
def table(tmp_path):
    """indel train_pool reference set (llr_local -10..-1) + one eval pair (a -> b) and three tasks."""
    rows = [{"row_id": f"tr{i}", "source": "indel", "role": "train_pool", "ref_sha": f"r{i}", "var_sha": f"v{i}",
             "llr_local": float(-i), "llr_window": float(-2 * i)} for i in range(1, 11)]
    rows.append({"row_id": "ev0", "source": "indel", "role": "eval", "ref_sha": "a", "var_sha": "b",
                 "llr_local": -5.5, "llr_window": -30.0})
    p = tmp_path / "scores.parquet"
    pd.DataFrame(rows).to_parquet(p, index=False)
    p.with_suffix(".json").write_text(json.dumps({"mode": "official"}))
    meta = tmp_path / "vep-indel" / "_meta"
    meta.mkdir(parents=True)
    idx = [{"task_name": "vep-wt", "task": "vep", "source": "indel", "dna_shas": ["a", "b"]},
           {"task_name": "vep-rev", "task": "vep", "source": "indel", "dna_shas": ["a", "a"]},
           {"task_name": "vep-nodna", "task": "vep", "source": "indel", "dna_shas": []},
           {"task_name": "vep-scr", "task": "vep", "source": "indel", "dna_shas": ["a", "zz"]}]
    (meta / "index.jsonl").write_text("\n".join(json.dumps(r) for r in idx))
    return ES.ScoreTable(p, [str(meta)])


def test_score_lookup_semantics(table):
    s = table.score("vep-wt")
    # -5.5 sits above the 5 reference values -10..-6 -> 50th percentile; -30 is below all window values
    assert s == {"llr_local": -5.5, "llr_local_percentile": 50.0, "llr_window": -30.0, "llr_window_percentile": 0.0}
    r = table.score("vep-rev")                  # revert_ref: identical windows score exactly 0
    assert r["llr_local"] == 0.0 and r["llr_window"] == 0.0 and r["llr_local_percentile"] == 100.0
    for task in ("vep-nodna", "vep-scr", "vep-unknown", None):
        with pytest.raises(ES.ScoreError) as e:
            table.score(task)
        assert e.value.status == 404


def test_score_table_refuses_non_official_features(tmp_path, table):
    p = tmp_path / "scores.parquet"
    p.with_suffix(".json").write_text(json.dumps({"mode": "te_blocked"}))
    with pytest.raises(SystemExit):
        ES.ScoreTable(p, [])


def _gateway(tmp_path, scores):
    config.load_secrets(create=True)
    g = G.Gateway.__new__(G.Gateway)
    g.secrets, g.policy_name, g.policies = config.load_secrets(), "sampled", config.models()["decoding"]
    g.handle_map, g.trials, g.session_defaults, g.log_messages = {}, {}, {}, False
    g.log_path = tmp_path / "calls.jsonl"
    g._log_lock = asyncio.Lock()
    g.client = httpx.AsyncClient(transport=httpx.MockTransport(lambda r: httpx.Response(500)))
    g.backends = {}
    g.scores = scores
    return g


def _admin():
    return {"X-Admin-Key": config.load_secrets()["gateway_admin_key"]}


def test_fm_route_authorization_and_logging(tmp_path, table):
    g = _gateway(tmp_path, table)
    c = TestClient(G.create_app(g))
    reg = lambda tok, ep, fm: c.post("/admin/trials", headers=_admin(), json={  # noqa: E731
        "token": tok, "model": "m", "arm": "coding_repl+evo2_tool", "fm": fm, "episode_id": ep}).status_code
    assert reg("t-fm", "vep-wt", True) == 200 and reg("t-plain", "vep-wt", False) == 200
    assert reg("t-nodna", "vep-nodna", True) == 200
    assert c.post("/t/unknown/fm/v1/evo2_score").status_code == 401
    assert c.post("/t/t-plain/fm/v1/evo2_score").status_code == 403          # parent arms cannot call the tool
    r = c.post("/t/t-fm/fm/v1/evo2_score", json={"task": "vep-rev"})       # a body cannot pick another task
    assert r.status_code == 200 and r.json()["llr_local"] == -5.5
    assert c.post("/t/t-nodna/fm/v1/evo2_score").status_code == 404
    assert g.trials["t-fm"].fm_calls == 1 and g.trials["t-plain"].blocked_fm_calls == 1
    log = [json.loads(x) for x in (tmp_path / "calls.jsonl").read_text().splitlines()]
    assert [x["status"] for x in log] == [403, 200, 404] and all(x["route"] == "fm" for x in log)
    assert log[1]["fm_result"]["llr_local"] == -5.5 and log[1]["episode_id"] == "vep-wt"
    assert c.get("/health").json()["fm_tasks"] == 4


def test_fm_route_unconfigured_gateway_is_503(tmp_path):
    g = _gateway(tmp_path, None)
    c = TestClient(G.create_app(g))
    c.post("/admin/trials", headers=_admin(), json={"token": "t", "model": "m", "arm": "x", "fm": True,
                                                    "episode_id": "vep-wt"})
    assert c.post("/t/t/fm/v1/evo2_score").status_code == 503


def test_tool_description_is_shared_and_label_free():
    assert ES.TOOL_DESCRIPTION == prompts.EVO2_TOOL_DESCRIPTION
    assert "no labels" in ES.TOOL_DESCRIPTION and "Takes no arguments" in ES.TOOL_DESCRIPTION


def test_fm_arms_differ_from_parents_only_by_the_tool():
    import yaml
    arms = yaml.safe_load((config.CONFIG_DIR / "harness" / "arms.yaml").read_text())["arms"]
    for fm, parent in (("coding_repl_fm", "coding_repl"), ("rlm_fm", "rlm")):
        kw = dict(arms[fm]["kwargs"])
        assert kw.pop("evo2_tool") is True and kw.pop("label") == fm
        assert kw == arms[parent]["kwargs"] and arms[fm]["import_path"] == arms[parent]["import_path"]


def test_harness_row_subset(tmp_path):
    ds = tmp_path / "vep-indel" / "raw-wt-chr"
    meta = tmp_path / "vep-indel" / "_meta"
    meta.mkdir(parents=True)
    idx = []
    for i, (row, keep) in enumerate([("r0", True), ("r1", False), ("r2", True)]):
        (ds / f"vep-t{i}").mkdir(parents=True)
        (ds / f"vep-t{i}" / "task.toml").write_text("")
        idx.append({"task_name": f"vep-t{i}", "dataset": "raw-wt-chr", "row_id": row})
    idx.append({"task_name": "vep-other", "dataset": "raw-no_dna-chr", "row_id": "r0"})   # other dataset: ignored
    (meta / "index.jsonl").write_text("\n".join(json.dumps(r) for r in idx))
    man = tmp_path / "manifest.parquet"
    pd.DataFrame({"row_id": ["r0", "r1", "r2"], "harness_subset": [True, False, True]}).to_parquet(man)
    assert jobs._subset_task_names(ds, "harness", man) == ["vep-t0", "vep-t2"]
    with pytest.raises(SystemExit):
        jobs._subset_task_names(ds, "other", man)
