"""DR-053 §3.3 direction-given-change readout: the score ignores P(no change); ties are incorrect and midranked;
failures are incorrect; only eligible gold up/down direction3 rows of the listed families enter; unsupported rows are
excluded and counted; the weighted bootstrap AUROC is the midrank statistic; paired differences use the same draws;
output is deterministic (T-A09)."""

from __future__ import annotations

import json

import numpy as np
import pytest

from perturb_eval.analysis import direction_readout as D
from perturb_eval.analysis.aggregate import QRow
from perturb_eval.scoring import metrics as M


def q(i, gold, probs=None, label=None, status="scored", fam="P03", kind="direction3", eligible=True,
      cluster=None, estatus="ok", system="s", sources=("D02",)):
    return QRow(system=system, draw=0, family=fam, view="baseline_profile", partition="test", episode_id=f"e{i // 4}",
                query_id=f"q{i}", kind=kind, readout=f"g{i}", cluster=cluster or f"c{i % 7}", strata={},
                eligible=eligible, qstatus=status, estatus=estatus, correct=None, label=label, gold=gold,
                probs=probs, classes=["up", "down", "equivalent_mean"], sources=sources)


def P(u, d, e):
    return {"up": u, "down": d, "equivalent_mean": e}


def test_score_ignores_no_change_mass():
    a, _ = D.sign_score(P(0.2, 0.1, 0.7), "equivalent_mean")
    b, _ = D.sign_score(P(0.6, 0.3, 0.1), "up")
    assert a == pytest.approx(2 / 3) == b
    r1 = D.readout([q(0, "up", P(0.2, 0.1, 0.7), "equivalent_mean"), q(1, "down", P(0.1, 0.2, 0.7), "equivalent_mean")])
    r2 = D.readout([q(0, "up", P(0.6, 0.3, 0.1), "up"), q(1, "down", P(0.3, 0.6, 0.1), "down")])
    for k in ("balanced_sign_accuracy", "auroc", "recall_up", "recall_down"):
        assert r1[k] == r2[k]
    assert r1["balanced_sign_accuracy"] == 1.0  # argmax 'no change' everywhere, yet the direction is right


def test_ties_are_incorrect_and_midranked():
    assert D.sign_score(P(0.3, 0.3, 0.4), None)[0] == 0.5
    assert D.sign_score(P(0.0, 0.0, 1.0), None) == (0.5, "zero_directional_mass")
    assert D.sign_score(None, "equivalent_mean") == (0.5, "label_only")
    rows = [q(0, "up", P(0.3, 0.3, 0.4)), q(1, "down", P(0.3, 0.3, 0.4)), q(2, "up", P(0.9, 0.1, 0)),
            q(3, "down", P(0.0, 0.0, 1.0))]
    r = D.readout(rows, b=0)
    assert r["n_tied"] == 3 and r["tie_rate"] == 0.75
    assert r["recall_up"] == 0.5 and r["recall_down"] == 0.0 and r["balanced_sign_accuracy"] == 0.25
    assert r["auroc"] == pytest.approx(M.auroc([1, 0, 1, 0], [0.5, 0.5, 0.9, 0.5]))


def test_failures_are_incorrect_and_enter_auroc_at_one_half():
    rows = [q(0, "up", None, None, status="invalid_output"), q(1, "down", P(0.1, 0.8, 0.1)),
            q(2, "up", P(0.7, 0.2, 0.1)), q(3, "down", None, None, status="missing_answer")]
    r = D.readout(rows, b=0)
    assert r["n_failed"] == 2 and r["failed_status"] == {"invalid_output": 1, "missing_answer": 1}
    assert r["recall_up"] == 0.5 and r["recall_down"] == 0.5 and r["n_tied"] == 0
    assert r["auroc"] == pytest.approx(M.auroc([1, 0, 1, 0], [0.5, 1 / 9, 7 / 9, 0.5]))
    # a non-scored row's probabilities are never used, even if present (only the verifier-validated answer counts)
    r2 = D.readout([q(0, "up", P(0.9, 0.1, 0), "up", status="abstained"), q(1, "down", P(0.1, 0.9, 0), "down")], b=0)
    assert r2["n_failed"] == 1 and r2["recall_up"] == 0.0


def test_population_is_gold_up_down_eligible_direction3_of_listed_families():
    rows = [q(0, "up", P(1, 0, 0)), q(1, "down", P(0, 1, 0)), q(2, "equivalent_mean", P(0, 0, 1)),
            q(3, "up", P(1, 0, 0), eligible=False), q(4, "up", P(1, 0, 0), fam="P05"),
            q(5, "up", P(1, 0, 0), kind="binary_direction", fam="P02"),
            q(6, "down", None, status="unsupported_interface", estatus="unsupported_interface"),
            q(7, "up", P(1, 0, 0), fam="P09", sources=("D09",)), q(8, "down", P(0, 1, 0), fam="P08")]
    pop, excl = D.population(rows)
    assert [r.query_id for r in pop] == ["q0", "q1", "q7", "q8"]
    assert excl == {"gold_not_up_or_down": 1, "unsupported_interface": 1}
    cells = D.by_cell(rows, {"cells": {"P03/D02": {"direction_readout_headline": True},
                                       "P09t/D09": {"direction_readout_headline": False}}}, "x" * 64, b=0)["cells"]
    assert {k.split("|", 4)[-1]: v["status"] for k, v in cells.items()} == {
        "P03/D02": "descriptive", "P09t/D09": "descriptive", "P08/D02": "not_assessed"}
    assert cells["s|0|P03|baseline_profile|P03/D02"]["status_reason"].startswith("cohort: 1 < 30")
    assert cells["s|0|P09|baseline_profile|P09t/D09"]["status_reason"].startswith("cell:")


def test_headline_needs_an_eligible_cell_and_a_cohort_of_30_up_and_30_down_clusters():
    def rows(n):
        return [q(i, "up" if i % 2 else "down", P(0.5, 0.3, 0.2), cluster=f"t{i // 2}") for i in range(2 * n)]
    elig = {"cells": {"P03/D02": {"direction_readout_headline": True}}}
    (c30,) = D.by_cell(rows(30), elig, None, b=0)["cells"].values()
    (c29,) = D.by_cell(rows(29), elig, None, b=0)["cells"].values()
    assert (c30["n_clusters_up"], c30["n_clusters_down"]) == (30, 30) and c30["status"] == "headline"
    assert c30["status_reason"] is None
    assert c29["status"] == "descriptive" and c29["status_reason"] == "cohort: 29 < 30 up or down clusters"


def test_weighted_bootstrap_auroc_is_the_midrank_statistic_on_expanded_rows():
    rng = np.random.default_rng(0)
    rows = [q(i, "up" if i % 3 else "down", P(*(lambda u, d: (u, d, 1 - u - d))(*sorted(rng.random(2) / 2))),
              cluster=f"c{i % 5}") for i in range(40)]
    rows += [q(40, "up", P(0.25, 0.25, 0.5), cluster="c1"), q(41, "down", P(0.25, 0.25, 0.5), cluster="c2")]
    a = D._arrays(rows)
    mult = np.array([[2, 0, 1, 3, 1]])
    ba, auc = D._metric_draws(a, mult)
    exp_s, exp_y, exp_c = [], [], []
    for r, s, y, c in zip(rows, a["s"], a["y"], a["correct"]):
        k = mult[0, int(r.cluster[1:])]
        exp_s += [s] * k
        exp_y += [y] * k
        exp_c += [c] * k
    exp_y, exp_c = np.array(exp_y), np.array(exp_c)
    assert auc[0] == pytest.approx(M.auroc(exp_y, exp_s))
    assert ba[0] == pytest.approx(0.5 * (exp_c[exp_y == 1].mean() + exp_c[exp_y == 0].mean()))
    one = D._metric_draws(a, np.ones((1, a["n_clusters"]), dtype=np.int64))
    assert one[1][0] == pytest.approx(M.auroc(a["y"], a["s"]))


def test_bootstrap_is_deterministic_and_paired_self_difference_is_zero():
    rng = np.random.default_rng(1)
    rows = []
    for i in range(120):
        u = float(rng.random())
        rows.append(q(i, "up" if i % 2 else "down", P(u * 0.5, (1 - u) * 0.5, 0.5), cluster=f"t{i % 31}"))
    r1, r2 = D.readout(rows, b=300), D.readout(rows, b=300)
    assert json.dumps(r1, sort_keys=True) == json.dumps(r2, sort_keys=True)
    lo, hi = r1["balanced_sign_accuracy_ci95"]
    assert lo <= r1["balanced_sign_accuracy"] <= hi and r1["bootstrap"]["B"] == 300
    p = D.paired(rows, [q(i, r.gold, r.probs, cluster=r.cluster, system="t") for i, r in enumerate(rows)], b=200)
    assert p["diff_balanced_sign_accuracy"] == 0.0 and p["diff_balanced_sign_accuracy_ci95"] == [0.0, 0.0]
    assert p["diff_auroc_ci95"] == [0.0, 0.0] and p["bootstrap"]["paired"]
    with pytest.raises(ValueError, match="query sets differ"):
        D.paired(rows, rows[:-1], b=10)


def test_by_cell_and_markdown_are_deterministic():
    rows = [q(i, "up" if i % 2 else "down", P(0.6, 0.2, 0.2) if i % 3 else P(0.2, 0.6, 0.2)) for i in range(30)]
    a = D.by_cell(rows, None, None, b=100)
    b = D.by_cell(rows, None, None, b=100)
    assert json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)
    assert a["primary"] is False and a["holm_family"] is False
    (cell,) = a["cells"].values()
    assert cell["status"] == "not_assessed" and cell["n"] == 30
    md = D.markdown(a)
    assert md and "P03/D02" in md[-1] and "not_assessed" in md[-1]
