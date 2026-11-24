"""Stage 0 of the VEP family: strict binary scoring, task registry, collect dispatch, binary metrics."""
import json

import numpy as np
import pandas as pd
import pytest

from dnaharness import tasks
from dnaharness.analysis import collect, metrics as M
from dnaharness.data.labels import score_binary
from dnaharness.runtime.scoring import extract_binary_label


@pytest.mark.parametrize("text,label", [
    ("pathogenic", "pathogenic"), ("Pathogenic.", "pathogenic"), ("**Benign**", "benign"),
    ("Answer: pathogenic", "pathogenic"), ("thinking...\nAnswer: benign", "benign"), ('"pathogenic"', "pathogenic"),
    ("Answer: Benign\nbecause the frame is kept", "benign"),
    ("the reasoning mentions pathogenic. Answer: benign", "benign"),       # final answer wins, no full-text scan
    ("not pathogenic", None), ("likely pathogenic", None), ("benign or pathogenic", None),
    ("Answer: pathogenic (frameshift)", None), ("", None), (None, None),
    ("I think it is pathogenic", None),                                   # no 'Answer:' line -> must be exact
])
def test_binary_extraction_is_strict(text, label):
    assert extract_binary_label(text)[0] == label


def test_score_binary_and_gold_validation():
    s = score_binary("Answer: benign", "Benign")
    assert s.correct and s.mapped and s.predicted_label == "benign"
    s = score_binary("not benign", "benign")
    assert not s.correct and not s.mapped
    with pytest.raises(ValueError):
        score_binary("benign", "pathogenic; some disease")


def test_task_registry_dispatch():
    assert tasks.kind_of_index_row({"task": "vep", "gold": {"answer": "benign"}}) == "vep"
    assert tasks.kind_of_index_row({"label": "melanoma"}) == "kegg"
    assert tasks.kind_of_index_row({"gold": {"mode": "exact"}}) == "generic"
    assert tasks.get("vep").prompt_version == "vep-v1" and tasks.get("kegg").prompt_version == "v3"
    with pytest.raises(ValueError):
        tasks.get("nope")
    r = tasks.score("vep", "Answer: pathogenic", {"gold": {"answer": "pathogenic", "mode": "binary"}})
    assert r == {"predicted_label": "pathogenic", "correct": True, "mapped": True}


def test_vote_fraction(tmp_path):
    (tmp_path / "agent").mkdir()
    (tmp_path / "agent" / "response.json").write_text(json.dumps({"mapped": ["pathogenic", None, "benign", "pathogenic"]}))
    assert collect._vote_fraction(tmp_path, "pathogenic") == pytest.approx(2 / 3)
    (tmp_path / "agent" / "response.json").write_text(json.dumps({"content": "x"}))
    assert collect._vote_fraction(tmp_path, "pathogenic") is None


def test_merge_manifests_vep_cluster_becomes_text_group(tmp_path, monkeypatch):
    man = pd.DataFrame({"row_id": ["vep_indel_0", "vep_indel_1"], "source": ["indel"] * 2, "gene": ["BRCA2", "TP53"],
                        "chrom": ["13", "17"], "cluster": ["BRCA2", "TP53"], "pair_id": ["p0", "p1"],
                        "seen_gene": [False, False], "geom_class": ["fs_del", "inframe_del"], "role": ["eval"] * 2,
                        "is_minority_label": [False, True]})
    p = tmp_path / "manifest.parquet"
    man.to_parquet(p)
    monkeypatch.setattr(tasks, "TASKS", {**tasks.TASKS, "vep": tasks.TaskSpec(
        kind="vep", prompt_version="vep-v1", manifest=lambda: p, manifest_cols=tasks.TASKS["vep"].manifest_cols,
        rename=tasks.TASKS["vep"].rename)})
    df = pd.DataFrame({"row_id": ["vep_indel_0", "vep_indel_1"], "task": ["vep", "vep"], "source": ["indel", "indel"],
                       "correct": [True, False]})
    out = collect._merge_manifests(df)
    assert list(out.text_group_id) == ["BRCA2", "TP53"] and "cluster" not in out
    assert out.source.tolist() == ["indel", "indel"]           # index column kept, not duplicated


def test_binary_metrics_by_hand():
    d = pd.DataFrame({
        "row_id": ["a", "a", "b", "b", "c", "c", "d", "d"],
        "gold_label": ["pathogenic"] * 4 + ["benign"] * 4,
        "correct": [1, 1, 1, 0, 0, 0, 1, 1],
        "predicted_label": ["pathogenic", "pathogenic", "pathogenic", "benign", "pathogenic", "pathogenic", "benign", "benign"],
        "score_pathogenic": [.9, .9, .6, .6, .7, .7, .1, .1],
        "text_group_id": ["g1", "g1", "g2", "g2", "g1", "g1", "g2", "g2"]})
    # recall(pathogenic) = mean(1, .5) = .75 ; recall(benign) = mean(0, 1) = .5
    assert M.balanced_accuracy(d) == pytest.approx(0.625)
    # pos scores {.9,.6} vs neg {.7,.1}: pairs won 3 of 4
    assert M.auroc(d) == pytest.approx(0.75)
    p, lo, hi = M.binary_bootstrap(d, "balanced_accuracy", n=200)
    assert p == pytest.approx(0.625) and lo <= p <= hi
    assert M.binary_bootstrap(d, "auroc", score_col="score_pathogenic", db=d, n=50) == (0.0, 0.0, 0.0)
