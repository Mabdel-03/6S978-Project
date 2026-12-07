"""B6: auc_per_gene parity with the PerturbQA evaluator (perturbqa/eval.py@df2fe3a) on tie-heavy fixtures."""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path

import numpy as np
import pytest

from perturb_eval.scoring.metrics import (accuracy, auc_per_gene, auroc, balanced_accuracy, fill_missing,
                                          within_gene_ovr_auroc)

# upstream evaluator at the pinned PerturbQA commit df2fe3a (same git tree D01 was acquired from)
UPSTREAM = Path(os.environ.get("PE_PERTURBQA_REPO", "/orcd/compute/bcs/001/mabdel03/bioreason/ext/perturbqa/repo")) \
    / "perturbqa" / "eval.py"


def _upstream():
    sk = importlib.util.find_spec("sklearn")
    path = UPSTREAM
    if sk is None or not path.exists():
        pytest.skip("upstream evaluator or sklearn not available")
    import sys

    spec = importlib.util.spec_from_file_location("pqa_eval", path)
    mod = importlib.util.module_from_spec(spec)
    old, sys.dont_write_bytecode = sys.dont_write_bytecode, True  # never write into the upstream checkout
    try:
        spec.loader.exec_module(mod)
    finally:
        sys.dont_write_bytecode = old
    return mod


@pytest.mark.parametrize("seed", range(5))
def test_B6_auc_per_gene_matches_upstream(seed):
    up = _upstream()
    rng = np.random.default_rng(seed)
    n = 600
    genes = [f"g{int(x)}" for x in rng.integers(0, 25, n)]
    keys = [(f"p{int(x)}", g) for x, g in zip(rng.integers(0, 40, n), genes)]
    true = rng.integers(0, 2, n)
    pred = np.round(rng.random(n), 1)  # heavy ties
    pred[rng.random(n) < 0.2] = 0.5  # missing-probability fill value
    a = auc_per_gene(keys, pred, true)
    b = up.auc_per_gene(keys, pred, true)
    assert a == pytest.approx(b, abs=1e-12)
    assert auc_per_gene(keys, pred, true, reduce=False) == pytest.approx(up.auc_per_gene(keys, pred, true, False),
                                                                         abs=1e-12)


def test_auroc_basics_and_missing_policy():
    assert auroc([0, 0, 1, 1], [0.1, 0.4, 0.35, 0.8]) == 0.75
    assert auroc([0, 1], [0.5, 0.5]) == 0.5
    assert np.isnan(auroc([1, 1], [0.2, 0.3]))
    filled, n = fill_missing([0.9, None, float("nan")])
    assert filled == [0.9, 0.5, 0.5] and n == 2
    assert accuracy([1, None, 0], [1, 1, 0]) == pytest.approx(2 / 3)  # missing = incorrect
    # constant predictor: balanced accuracy exposes collapse that raw accuracy hides
    assert accuracy(["up"] * 9 + ["up"], ["up"] * 9 + ["down"]) == 0.9
    assert balanced_accuracy(["up"] * 10, ["up"] * 9 + ["down"], ["up", "down"]) == 0.5


def test_within_gene_ovr_auroc():
    keys = [("a", "g1"), ("b", "g1"), ("c", "g1"), ("a", "g2"), ("b", "g2")]
    probs = np.array([[0.8, 0.1, 0.1], [0.1, 0.8, 0.1], [0.2, 0.2, 0.6], [0.6, 0.3, 0.1], [0.2, 0.7, 0.1]])
    r = within_gene_ovr_auroc(keys, probs, [0, 1, 2, 0, 1], 3)
    assert r["macro"] == 1.0 and r["n_genes_per_class"] == {0: 2, 1: 2, 2: 1}
