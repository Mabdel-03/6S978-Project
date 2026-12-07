"""Panels are outcome-blind (T-L05 precursor), deterministic, and exclude the target."""

from __future__ import annotations

import inspect

import numpy as np

from perturb_eval.tasks.panels import PanelContext, select_panel


def _ctx(n=400, seed=0):
    rng = np.random.default_rng(seed)
    genes = [f"HGNC:{i}" for i in range(n)]
    elig = rng.random(n) > 0.2
    m0 = rng.gamma(2, 1, n)
    resp = [g for g, e in zip(genes, elig) if e][:200]
    return PanelContext(genes, elig, m0, resp, "same_context_train", 120)


def test_panel_deterministic_excludes_target_and_ineligible():
    ctx = _ctx()
    nb = {f"HGNC:{i}" for i in range(0, 60, 3)}
    p1 = select_panel("parent-1", ["HGNC:5"], ctx, nb, "salt")
    p2 = select_panel("parent-1", ["HGNC:5"], ctx, nb, "salt")
    assert p1.genes == p2.genes and len(p1.genes) == 48 and len(set(p1.genes)) == 48
    assert "HGNC:5" not in p1.genes
    elig = {g for g, e in zip(ctx.genes, ctx.eligible) if e}
    assert set(p1.genes) <= elig
    assert select_panel("parent-2", ["HGNC:5"], ctx, nb, "salt").genes != p1.genes
    assert len(p1.pools["knowledge_proximal"]) <= 16 and p1.pools["knowledge_proximal"]


def test_shortfall_filled_from_strata_and_recorded():
    ctx = _ctx()
    p = select_panel("parent-1", ["HGNC:5"], ctx, set(), "salt")
    assert p.shortfall.get("knowledge_proximal") == 16 and len(p.genes) == 48


def test_selector_has_no_outcome_argument():
    params = set(inspect.signature(select_panel).parameters)
    assert not params & {"outcome", "outcomes", "delta", "labels", "gold", "private"}
