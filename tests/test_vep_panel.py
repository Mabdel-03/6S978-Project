"""VEP Stage 6 panels: strict id-list scoring, panel Evo2 tool lookup, panel prompts."""
import json

import pytest

from dnaharness import tasks
from dnaharness.runtime import prompts
from dnaharness.runtime.scoring import extract_panel_ids, score_panel

IDS = [f"v{i:02d}" for i in range(1, 25)]


@pytest.mark.parametrize("answer,expected", [
    ("v03,v11", {"v03", "v11"}), ("v03, v11", {"v03", "v11"}), ("['v03', 'v11']", {"v03", "v11"}),
    ("Answer: v11 v03", {"v03", "v11"}), ("none", set()), ("None.", set()), ("`v24`", {"v24"}),
    ("v03,v11\nbecause ...", {"v03", "v11"}),
])
def test_valid_panel_answers(answer, expected):
    ids, _ = extract_panel_ids(answer, IDS)
    assert ids == frozenset(expected)


@pytest.mark.parametrize("answer", ["", "unknown", "v03 and v11", "v3", "v25", "variants v03,v11", "pathogenic"])
def test_invalid_panel_answers(answer):
    assert extract_panel_ids(answer, IDS)[0] is None


def test_score_panel_counts():
    s = score_panel("v01,v02,v05", ["v01", "v03"], IDS)
    assert (s["tp"], s["fp"], s["fn"]) == (1, 2, 1) and s["n_correct"] == 24 - 3 and s["f1"] == pytest.approx(0.4)
    assert score_panel("none", [], IDS)["exact"] and score_panel("none", [], IDS)["f1"] == 1.0
    bad = score_panel("unknown", ["v01"], IDS)
    assert not bad["valid"] and bad["n_correct"] == 0
    idx = {"gold": {"pathogenic": ["v01"], "ids": IDS}}
    r = tasks.score("vep_panel", "v01", idx)
    assert r["correct"] and r["panel_valid"] and r["panel_predicted"] == "v01" and r["panel_n_correct"] == 24


def test_panel_prompt():
    p = prompts.system_prompt(subcalls=True, native=True, task="vep_panel", root_reads_dna=False)
    assert prompts.VEP_PANEL_ANSWER_RULE.replace('"', '"') in p.replace("{{", "{").replace("}}", "}")
    assert 'v["dna_handles"]["reference"] + v["dna_handles"]["variant"] + v["question"]' in p
    raw = prompts.system_prompt(subcalls=False, native=False, task="vep_panel")
    assert "dna_handles" not in raw and "llm_query" not in raw
    assert prompts.prompt_version_for("vep_panel") == "vep-panel-v1"
    raw.format(custom_tools_section="")             # rlms formats the prompt: no stray braces


def test_panel_score_table(tmp_path):
    pd = pytest.importorskip("pandas")
    from dnaharness.serving.evo2_score import ScoreError, ScoreTable
    rows = [{"row_id": f"t{i}", "source": "brca1", "role": "train_pool", "ref_sha": f"r{i}", "var_sha": f"x{i}",
             "llr_local": float(-i), "llr_window": float(-i)} for i in range(1, 5)]
    rows.append({"row_id": "e", "source": "brca1", "role": "eval", "ref_sha": "a", "var_sha": "b",
                 "llr_local": -2.5, "llr_window": -3.5})
    p = tmp_path / "s.parquet"
    pd.DataFrame(rows).to_parquet(p, index=False)
    p.with_suffix(".json").write_text(json.dumps({"mode": "official"}))
    meta = tmp_path / "_meta"
    meta.mkdir()
    (meta / "index.jsonl").write_text(json.dumps({"task_name": "vpn-1", "task": "vep_panel", "source": "brca1",
                                                  "variants": {"v01": {"dna_shas": ["a", "b"]},
                                                               "v02": {"dna_shas": ["a", "a"]}}}))
    st = ScoreTable(p, [str(meta)])
    assert st.score("vpn-1", "v01")["llr_local"] == -2.5 and st.score("vpn-1", "v02")["llr_window"] == 0.0
    for v in (None, "v03", 1):
        with pytest.raises(ScoreError):
            st.score("vpn-1", v)


def test_explode_panel_trials():
    pd = pytest.importorskip("pandas")
    from dnaharness.analysis.vep_panel import explode
    idx = {"vpn-1": {"panel_id": "X2-p00", "variants": {"v01": {"row_id": "a", "label": "pathogenic"},
                                                       "v02": {"row_id": "b", "label": "benign"},
                                                       "v03": {"row_id": "c", "label": "benign"}}}}
    d = pd.DataFrame([{"arm": "x", "model": "m", "attempt": 0, "task_name": "vpn-1", "panel_valid": True,
                       "panel_predicted": "v01,v03"},
                      {"arm": "x", "model": "m", "attempt": 1, "task_name": "vpn-1", "panel_valid": False,
                       "panel_predicted": None}])
    v = explode(d, idx)
    a0 = v[v.attempt == 0].set_index("vid")
    assert a0.predicted_label.to_dict() == {"v01": "pathogenic", "v02": "benign", "v03": "pathogenic"}
    assert a0.correct.to_dict() == {"v01": True, "v02": True, "v03": False}
    assert not v[v.attempt == 1].correct.any() and v[v.attempt == 1].predicted_label.isna().all()
    assert set(v.text_group_id) == {"X2-p00"}
