"""Legacy P01/P02 baselines (DR-029): fitted on legacy_fit_rows only; a target in its own fit rows is a hard leak;
the gene prior is constant per readout; kNN carries perturbation-specific signal from knowledge-similar TRAIN
perturbations; submissions validate and score through the vendored scorer."""

from __future__ import annotations

from collections import defaultdict

import pytest

from perturb_eval.baselines.legacy import (LegacyLeak, LegacyPredictor, fit_legacy, subset_of)
from perturb_eval.data.importers.perturbqa import Row, shard_plan
from perturb_eval.schemas.episode import Episode
from perturb_eval.schemas.gold import Gold
from perturb_eval.schemas.submission import Submission
from perturb_eval.scoring.episode_scorer import score_episode
from perturb_eval.tasks.legacy import dev_union_by_cell, gold_legacy, legacy_episode

PERTS = [f"P{i}" for i in range(40)]
RES = {p: f"HGNC:{1000 + i}" for i, p in enumerate(PERTS)} | {"ATF6": "HGNC:791", "XBP1": "HGNC:12801",
                                                               "HSPA5": "HGNC:5238"}


class KN:
    def __init__(self):
        self.gene_pathways = defaultdict(set)
        self.gene_groups = defaultdict(set)
        # ATF6 shares a pathway with P0..P4 only; those perturbations make XBP1 DE, every other one does not
        for p in ["ATF6"] + PERTS[:5]:
            self.gene_pathways[RES[p]].add("R-HSA-UPR")
        for p in PERTS[5:]:
            self.gene_groups[RES[p]].add("G-other")


def _rows():
    out, n = {}, 0
    for kind in ("de", "dir"):
        rs = []
        for p in PERTS + ["ATF6"]:
            split = "test" if p == "ATF6" else "train"
            for g in ("XBP1", "HSPA5"):
                n += 1
                y = "1" if (g == "XBP1" and p in PERTS[:5] + ["ATF6"]) or (g == "HSPA5" and n % 3 == 0) else "0"
                rs.append(Row("k562", kind, p, g, y, split, n))
        out[("k562", kind)] = rs
    return out


def test_fit_is_train_minus_dev_union_and_leak_is_refused():
    rows = _rows()
    fits = fit_legacy(rows, RES.get, KN())
    union = dev_union_by_cell(rows)["K562"]
    f = fits[("k562", "de")]
    assert "ATF6" not in f.pert_labels and not (set(f.pert_labels) & union)
    assert f.manifest["partitions"] == ["train"] and f.manifest["n_perturbations"] == 40 - len(union)
    pred = LegacyPredictor(fits, KN())
    with pytest.raises(LegacyLeak):
        pred.neighbours(f, RES[sorted(f.pert_labels)[0]])


def test_gene_prior_is_constant_and_knn_is_perturbation_specific_and_scores():
    rows = _rows()
    kn = KN()
    fits = fit_legacy(rows, RES.get, kn)
    pred = LegacyPredictor(fits, kn)
    by = {r.legacy_id: r for r in rows[("k562", "de")]}
    sh = [s for s in shard_plan(rows[("k562", "de")]) if s["pert"] == "ATF6"][0]
    rec = legacy_episode(sh, by, "test", "metadata_only", RES.get, lambda h: None, None)
    ep = rec.episode
    assert subset_of(ep) == ("k562", "de")
    f = fits[("k562", "de")]
    xb = next(q["readout"]["id"] for q in ep["queries"] if q["readout"]["id"] == RES["XBP1"])
    # the prior is the same for any target; kNN moves toward the UPR neighbours (all XBP1-DE)
    assert pred.p_positive("perturbqa_within_gene_prior", f, "HGNC:791", xb) == pytest.approx(f.gene_prior(xb))
    knn = pred.p_positive("legacy_knn", f, "HGNC:791", xb)
    nbrs = [p for _, p in pred.neighbours(f, "HGNC:791")]
    assert nbrs and set(nbrs) <= set(PERTS[:5])
    assert knn > f.gene_prior(xb)
    # a target without knowledge terms falls back to the prior exactly
    assert pred.p_positive("legacy_knn", f, "symbol:NOVEL", xb) == pytest.approx(f.gene_prior(xb))
    gold = Gold.model_validate(gold_legacy(rec, {r.legacy_id: r for r in rows[("k562", "de")]},
                                           "development_exposed:source_aggregate"))
    for name in ("legacy_base_rate", "perturbqa_within_gene_prior", "legacy_knn"):
        sd = pred.submission(name, ep)
        res = score_episode(Episode.model_validate(ep), gold, "ok", Submission.model_validate(sd))
        assert res.status == "ok" and all(q.status == "scored" for q in res.queries)
        for a in sd["answers"]:
            assert abs(sum(a["probabilities"].values()) - 1.0) < 1e-9
