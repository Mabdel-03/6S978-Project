"""bm.leaf_eval: the per-leaf metric must survive label skew, cluster correctly, and read the wt arm only.

None of `decomposed`, `consistency` or `leaf_keys` had coverage before this file, and the two bugs these
tests pin were both found by running the metric rather than by reading it:
  - raw per-leaf accuracy against 0.5 reads a constant answerer as BELOW chance, because `*-leafatoms`
    is unbalanced by design (P(accept) = 0.395 on rulecomp);
  - `final_eval.sample_index` carries every condition, so iterating it unfiltered counts each leaf once
    per condition and mixes the shuffled / input-removed arms into the attribution.
"""
import numpy as np
import pytest

from dnaharness.bm import leaf_eval as LE


def test_balanced_accuracy_is_half_for_a_constant_answer_under_skew():
    """THE guard. 70/30 skew, model always says accept: raw accuracy is 0.70, balanced is 0.50."""
    pairs = [(1.0, True)] * 70 + [(0.0, False)] * 30          # always "accept"
    raw = float(np.mean([s for s, _ in pairs]))
    assert raw == pytest.approx(0.70)
    assert LE._bal(pairs) == pytest.approx(0.50)


def test_balanced_accuracy_is_half_for_a_constant_reject_too():
    pairs = [(0.0, True)] * 70 + [(1.0, False)] * 30          # always "reject"
    assert LE._bal(pairs) == pytest.approx(0.50)


def test_balanced_accuracy_is_nan_when_a_class_is_absent():
    assert np.isnan(LE._bal([(1.0, True), (1.0, True)]))


def test_balanced_accuracy_rewards_real_signal():
    # the first element is CORRECTNESS, not the predicted class: (1.0, False) is a reject-gold leaf the
    # model got right. 80% of accept-gold right, 90% of reject-gold right -> 0.85.
    pairs = [(1.0, True)] * 80 + [(0.0, True)] * 20 + [(1.0, False)] * 90 + [(0.0, False)] * 10
    assert LE._bal(pairs) == pytest.approx(0.5 * (0.8 + 0.9))


def test_cluster_boot_resamples_clusters_not_rows():
    """With one cluster the CI must be degenerate: every draw picks that same cluster, so a resampler
    that secretly resampled ROWS would produce a spread here."""
    groups = [[(1.0, True), (0.0, False)]]
    pt, lo, hi = LE.cluster_boot(lambda idxs: LE._bal([p for i in idxs for p in groups[i]]), groups, n=200)
    assert pt == pytest.approx(0.5) and lo == pytest.approx(hi)


def test_cluster_boot_handles_unequal_cluster_sizes():
    """Clusters of size 1 and 9. The statistic pools rows across drawn clusters, so the estimate is
    row-weighted within the draw rather than an unweighted mean of cluster means."""
    groups = [[(1.0, True)] + [(1.0, False)] * 8, [(0.0, True)]]
    pt, lo, hi = LE.cluster_boot(lambda idxs: float(np.mean([s for i in idxs for s, _ in groups[i]])),
                                 groups, n=500, seed=0)
    assert pt == pytest.approx(9 / 10)                 # 9 ones and 1 zero pooled
    assert lo < pt <= hi


def test_cluster_boot_is_empty_safe():
    assert all(np.isnan(v) for v in LE.cluster_boot(lambda i: 1.0, [], n=10))


def test_leaf_cell_reports_the_constant_answer_baseline():
    """A per-leaf number is meaningless without the score a constant answer would get, which is what
    made BioReason-Pro RL's raw 0.404 look like sub-chance reading rather than the verdict collapse."""
    import pandas as pd
    df = pd.DataFrame({"item_id": [f"i{i//2}" for i in range(20)],
                       "leaf_key": [f"k{i}" for i in range(20)],
                       "s": [1.0] * 14 + [0.0] * 6,
                       "mapped": [True] * 20,
                       "gold_accept": [True] * 14 + [False] * 6})
    cell = LE.leaf_cell(df, "item_id")
    assert cell["leaf_const_acc"] == pytest.approx(0.7)
    assert cell["leaf_bal_acc"] == pytest.approx(0.5)      # constant accept
    assert cell["n_obs"] == 20 and cell["n_clusters"] == 10


# ---- hermetic fixtures -------------------------------------------------------------------------
# `tests/conftest.py` points DNAH_ROOT at a fresh temp dir, so these cannot read the real runs. They
# stub the two lookups instead, which is what actually guards the bugs: the condition filter and the
# attribution's category partition.

def _stub(monkeypatch, *, arity=3, comp_mapped=True, comp_correct=False, leaf_right=True):
    """Two composite items with `arity` leaves each, present in all three conditions; leaf answers and
    gold wired so the caller can choose whether leaves and the composite verdict are right."""
    import pandas as pd
    from dnaharness.bm import final_eval as FE, ood_compare as OC

    props = ["nucleus", "signal", "mod_res"][:arity]
    rule_id = f"and({','.join(props)})" if arity > 1 else f"is({props[0]})"
    items = ["i0", "i1"]
    comp = pd.DataFrame([{"item_id": i, "condition": c, "rule_id": rule_id, "arity": arity,
                          "cluster": "C", "protein_a": i, "protein_b": None,
                          "leaf_values": {p: True for p in props},
                          "gold": {"scorer": "binary", "answer": "accept"}}
                         for i in items for c in ("wt", "shuf_prot", "no_prot")])
    leaf_keys = [f"{i}|{p}" for i in items for p in props]
    lidx = pd.DataFrame([{"leaf_key": k, "gold": {"scorer": "binary", "answer": "accept"}}
                         for k in leaf_keys])
    leaf_scored = pd.DataFrame([{"leaf_key": k, "s": 1.0 if leaf_right else 0.0, "mapped": True,
                                "predicted": "accept" if leaf_right else "reject"} for k in leaf_keys])
    comp_scored = pd.DataFrame([{"item_id": i, "condition": c,
                                 "mapped": comp_mapped if c == "wt" else False,
                                 "correct": comp_correct if c == "wt" else False,
                                 "s": 1.0 if (comp_correct and c == "wt") else 0.5}
                                for i in items for c in ("wt", "shuf_prot", "no_prot")])

    monkeypatch.setattr(FE, "sample_index", lambda ds: comp)
    monkeypatch.setattr(OC, "sample_index", lambda ds: lidx)
    monkeypatch.setattr(OC, "scored", lambda ds, tag, idx: leaf_scored if ds.endswith("leafatoms")
                        else comp_scored)
    monkeypatch.setattr(LE, "leaf_keys", lambda fam, row: [f"{row['item_id']}|{p}" for p in props])
    return items, props


def test_leaf_frame_uses_the_wt_arm_only(monkeypatch):
    """Regression for the triple-count bug: `sample_index` carries all three conditions, so an
    unfiltered loop yields items x arity x 3 rows and reports a CI computed on triplicated data."""
    _stub(monkeypatch, arity=3)
    df = LE.leaf_frame("rulecomp", "nested", "any-tag")
    assert len(df) == 2 * 3, f"expected items x arity = 6 rows, got {len(df)}"
    assert df.groupby("item_id").size().tolist() == [3, 3]
    assert sorted(df.leaf_pos.unique()) == [0, 1, 2]


def test_attribution_blames_composition_when_every_leaf_was_read_right(monkeypatch):
    """All leaves correct, composite verdict wrong -> comp_wrong, the quantity the composite metric
    alone cannot isolate."""
    _stub(monkeypatch, arity=3, comp_mapped=True, comp_correct=False, leaf_right=True)
    att = LE.attribution("rulecomp", "nested", "any-tag")
    assert att["comp_wrong_share"] == pytest.approx(1.0)
    assert att["leaf_wrong_share"] == 0.0 and att["unmapped_share"] == 0.0


def test_attribution_blames_perception_when_a_leaf_was_read_wrong(monkeypatch):
    _stub(monkeypatch, arity=3, comp_mapped=True, comp_correct=False, leaf_right=False)
    att = LE.attribution("rulecomp", "nested", "any-tag")
    assert att["leaf_wrong_share"] == pytest.approx(1.0)
    assert att["comp_wrong_share"] == 0.0


def test_attribution_categories_partition_the_items(monkeypatch):
    """Exclusive and exhaustive, or the perception-vs-composition split does not mean what it says."""
    for kwargs in ({"comp_mapped": True, "comp_correct": True, "leaf_right": True},
                   {"comp_mapped": True, "comp_correct": False, "leaf_right": True},
                   {"comp_mapped": False, "comp_correct": False, "leaf_right": True}):
        with pytest.MonkeyPatch.context() as mp:
            _stub(mp, arity=2, **kwargs)
            att = LE.attribution("rulecomp", "flat-id", "any-tag")
            shares = [att[f"{k}_share"] for k in ("correct", "comp_wrong", "leaf_wrong", "unmapped")]
            assert sum(shares) == pytest.approx(1.0)
            assert all(0.0 <= s <= 1.0 for s in shares)
