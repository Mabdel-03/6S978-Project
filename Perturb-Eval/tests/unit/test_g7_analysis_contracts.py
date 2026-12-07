"""Spec §22 analysis contracts T-A01-T-A05 (T-A06/T-A07: test_g7_judge.py; T-A08/T-A09: test_g6_primary.py,
test_g6_aggregate.py). Expected values are computed by hand, independently of the code under test."""

from __future__ import annotations

import json
import math

import numpy as np
import pytest
from test_g6_aggregate import _fixture, _w

from perturb_eval.analysis import primary as P
from perturb_eval.analysis.aggregate import QRow, aggregate, cluster_bootstrap_ci, summarize_cell
from perturb_eval.scoring import metrics as M
from perturb_eval.scoring.episode_scorer import argmax_label


# ------------------------------------------------------------------------------------------------ T-A01 shortcut
def test_t_a01_gene_prior_shortcut_wins_accuracy_but_not_within_gene_auroc():
    """Gene identity sets prevalence (G0-G3 mostly DE, G4-G9 mostly not); within each gene, which perturbation is DE
    is unrelated to anything a gene-prior predictor sees. The prior is accurate yet has no within-gene signal."""
    rng = np.random.default_rng(7)
    keys, true, prior = [], [], []
    for g in range(10):
        p_de = 0.85 if g < 4 else 0.10
        for k in range(40):
            keys.append((f"P{k}", f"G{g}"))
            true.append(int(rng.random() < p_de))
            prior.append(p_de)  # constant within a gene
    acc = M.accuracy(["de" if s > 0.5 else "not" for s in prior], ["de" if t else "not" for t in true])
    assert acc > 0.8
    per_gene = M.auc_per_gene(keys, prior, true, reduce=False)
    assert per_gene and all(v == 0.5 for v in per_gene)  # ties inside a gene -> midrank AUROC exactly 0.5
    # a pooled AUROC (across genes) would reward the shortcut: the gap the within-gene metric exposes
    assert M.auroc(true, prior) > 0.8


# ------------------------------------------------------------------------------------------- T-A02 known values
def test_t_a02_known_metric_values_and_conventions():
    classes = ["down", "equivalent_mean", "up"]
    gold = ["up", "up", "down", "equivalent_mean", "equivalent_mean", "equivalent_mean"]
    pred = ["up", "down", "down", "equivalent_mean", "up", None]
    # recalls: up 1/2, down 1/1, equivalent 1/3 -> mean 11/18
    assert M.balanced_accuracy(pred, gold, classes) == pytest.approx(11 / 18)
    assert M.accuracy(pred, gold) == pytest.approx(3 / 6)  # a missing prediction is incorrect
    # F1: down 2*1/(2+1+0)=2/3; equivalent 2*1/(2+0+2)=1/2; up 2*1/(2+1+1)=1/2 -> 5/9
    assert M.macro_f1(pred, gold, classes) == pytest.approx(5 / 9)
    probs = np.array([[0.2, 0.3, 0.5], [0.6, 0.2, 0.2]])
    # Brier row 1: .04+.09+.25=.38; row 2 (true 0): .16+.04+.04=.24 -> .31
    assert M.brier_multiclass(probs, [2, 0]) == pytest.approx(0.31)
    assert M.log_loss(probs, [2, 0]) == pytest.approx(-(math.log(0.5) + math.log(0.6)) / 2)
    # AUROC with a tie: positives {0.8, 0.5}, negatives {0.5, 0.1}; pairs: 1+1+0.5+1 = 3.5 / 4
    assert M.auroc([1, 1, 0, 0], [0.8, 0.5, 0.5, 0.1]) == pytest.approx(0.875)
    # argmax tie -> the earliest class in the declared order
    assert argmax_label({"down": 0.4, "equivalent_mean": 0.2, "up": 0.4}, classes) == "down"


# -------------------------------------------------------------------------------------- T-A03 denominators
def test_t_a03_failures_abstentions_unsupported_and_infra_have_distinct_denominators(tmp_path):
    rd = _fixture(tmp_path)
    root = tmp_path / "pe"
    rel = root / "releases" / "relA"
    # add an infrastructure trial: the service died, no verifier ran, no reward
    eid, tn = "pe-ep9999999999", "pe-t99999999999"
    with open(rel / "public" / "P01" / "episodes.jsonl", "a") as f:
        f.write(json.dumps({"episode_id": eid, "task_family": "P01", "baseline_inputs": [],
                            "queries": [{"query_id": "q01", "prediction_kind": "binary_de",
                                         "classes": ["de", "not_de"], "readout": {"kind": "gene", "id": "G0"}}]}) + "\n")
    with open(rel / "private" / "P01" / "gold.jsonl", "a") as f:
        f.write(json.dumps({"episode_id": eid, "provenance": {"partition": "dev"},
                            "queries": [{"query_id": "q01", "eligible": True, "cluster_id": "k562:P9",
                                         "categorical_label": "de", "strata": {"view": "metadata_only"}}]}) + "\n")
    sub = json.loads((root / "harbor" / "relA" / "singularity" / "s1" / "subset.json").read_text())
    sub["tasks"][tn] = eid
    _w(root / "harbor" / "relA" / "singularity" / "s1" / "subset.json", sub)
    cls = json.loads((rd / "classification.json").read_text())
    cls[tn] = {"class": "infra", "family": "P01", "episode_id": eid}
    _w(rd / "classification.json", cls)
    _w(rd / "jobs" / "package" / f"{tn}__x" / "result.json",
       {"task_name": tn, "config": {"agent": {"name": "pe"}},
        "exception_info": {"exception_type": "PredictionServiceUnavailable", "exception_message": "down"}})
    s = aggregate([rd], root)
    c = s["cells"]["sysA|0|P01|metadata_only"]
    assert c["n_episodes"] == 4 and c["mean_correct"] == round(9 / 12, 6)  # infra: never a biological zero
    assert c["episode_status"]["invalid_output"] == 1  # the model failure stays in the denominator
    rec = s["receipts"][0]
    assert rec["infra_by_family"] == {"P01": 1} and rec["declared_unsupported_by_family"] == {"S01": 1}
    # an abstention is a model outcome: counted, scored incorrect, and reported separately from invalid output
    rows = [QRow("s", 0, "P01", "v", "dev", f"e{i}", "q01", "binary_de", "G", f"c{i}", {}, True,
                 "scored" if st == "ok" else "not_scored", st, 1.0 if st == "ok" else 0.0,
                 "de" if st == "ok" else None, "de", None, ["de", "not_de"]) for i, st in
            enumerate(["ok", "ok", "abstained", "invalid_output"])]
    cell = summarize_cell(rows)
    assert cell["mean_correct"] == 0.5 and cell["episode_status"] == {"abstained": 1, "invalid_output": 1, "ok": 2}
    assert cell["predicted_class_distribution"] == {"<failed>": 2, "de": 2}


# ---------------------------------------------------------------------------------------- T-A04 clustering
def _rows(n_clusters: int, dup: int, seed: int = 3) -> list[QRow]:
    rng = np.random.default_rng(seed)
    out = []
    for c in range(n_clusters):
        ok = float(rng.random() < 0.6)
        for d in range(dup):
            out.append(QRow("s", 0, "P03", "v", "dev", f"e{c}", f"q{d:02d}", "direction3", f"g{d}", f"T{c}", {}, True,
                            "scored", "ok", ok, "up" if ok else "down", "up", None, ["down", "equivalent_mean", "up"]))
    return out


def test_t_a04_duplicated_queries_do_not_become_independent_groups():
    base, dup = _rows(40, 1), _rows(40, 8)  # the same 40 groups, each query copied 8x inside its group
    cb, cd = summarize_cell(base), summarize_cell(dup)
    assert cb["n_clusters"] == cd["n_clusters"] == 40
    assert cb["mean_correct"] == cd["mean_correct"]
    assert cb["mean_correct_ci95"] == cd["mean_correct_ci95"]  # no narrower interval from copies
    v = [r.correct for r in dup]
    naive = cluster_bootstrap_ci(v, [f"{r.cluster}/{r.query_id}" for r in dup])  # treating copies as groups
    assert (naive[1] - naive[0]) < (cd["mean_correct_ci95"][1] - cd["mean_correct_ci95"][0])
    # the paired primary bootstrap clusters the same way
    pairs_b = [(r, r) for r in base]
    pairs_d = [(r, r) for r in dup]
    f = P.metric_fn("accuracy")
    assert P.paired_cluster_bootstrap(pairs_b, f, 200, 1)["ci95"] == P.paired_cluster_bootstrap(pairs_d, f, 200, 1)["ci95"]


# ----------------------------------------------------------------------------------- T-A05 pair integrity
def test_t_a05_views_stay_paired_under_subsampling_ablation_and_bootstrap():
    full = _rows(35, 3)
    abl = [QRow(**{**r.__dict__, "view": "metadata_only", "episode_id": "m" + r.episode_id}) for r in full]
    for r, a in zip(full, abl):
        r.pair_key = a.pair_key = f"P03|G02|{r.cluster}"
    pairs = P.align(full, abl, by_parent=True)
    assert len(pairs) == len(full) and all(a.pair_key == b.pair_key and a.readout == b.readout for a, b in pairs)
    # identical answers in both views -> every bootstrap replicate differs by exactly 0 (pairs never split)
    res = P.paired_cluster_bootstrap(pairs, P.metric_fn("accuracy"), 300, 5)
    assert res["estimate"] == 0.0 and res["ci95"] == [0.0, 0.0]
    # subsampling one view (a dropped ablation answer row) is an error, never a silently smaller paired set
    with pytest.raises(ValueError, match="does not cover"):
        P.align(full, abl[:-1], by_parent=True)
    # a composition panel (all genes of one combination share its cluster) is resampled whole
    by = {}
    for a, _ in pairs:
        by.setdefault(a.cluster, set()).add(a.query_id)
    assert all(len(v) == 3 for v in by.values())


# ------------------------------------------------------------------------------------ parity flag (DR-023)
def test_failed_engine_parity_is_carried_and_footnoted():
    from perturb_eval.analysis.aggregate import markdown, parity_by_system

    par = parity_by_system(["c2s_original_410m", "c2s_scale_2b", "sysA"])
    assert par["systems"]["c2s_original_410m"]["parity_status"] == "failed_list_length_ratio"
    assert par["systems"]["c2s_scale_2b"]["parity_status"] == "passed"
    assert par["systems"]["sysA"]["parity_status"] == "not_assessed" and len(par["config_sha256"]) == 64
    note = markdown({"cells": {}, "receipts": [], "parity": par}).split("Engine parity", 1)[1]
    assert "c2s_original_410m = failed_list_length_ratio" in note
    assert "c2s_scale_2b" not in note and "sysA" not in note
