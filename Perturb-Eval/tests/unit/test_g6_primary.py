"""DR-036 primary comparisons: registry integrity, Holm, alignment refusals, failures-as-incorrect, MSE skill
fallback, estimability, and determinism (T-A08, T-A09)."""

from __future__ import annotations

import pytest

from perturb_eval.analysis import primary as P
from perturb_eval.analysis.aggregate import QRow


def _row(ep, q, cluster, gold, label, correct, parent=None, eligible=True, detail=None, view="baseline_profile"):
    return QRow(system="s", draw=0, family="P03", view=view, partition="test", episode_id=ep, query_id=q,
                kind="direction3", readout="r", cluster=cluster, strata={}, eligible=eligible, qstatus="scored",
                estatus="ok", correct=correct, label=label, gold=gold, probs=None,
                classes=["down", "equivalent_mean", "up"], detail=detail or {}, parent=parent or ep)


def _cohort(n_clusters, sys_right=True, cmp_right=False):
    s, c = [], []
    golds = ["up", "down", "equivalent_mean"]
    for i in range(n_clusters):
        g = golds[i % 3]
        wrong = golds[(i + 1) % 3]
        s.append(_row(f"e{i}", "q01", f"T{i}", g, g if sys_right else wrong, 1.0 if sys_right else 0.0))
        c.append(_row(f"e{i}", "q01", f"T{i}", g, g if cmp_right else wrong, 1.0 if cmp_right else 0.0))
    return s, c


def test_registry_is_frozen_and_bounded():
    reg, sha = P.load_registry()
    assert reg["registry_id"] == "core-primary-v1" and len(reg["comparisons"]) == 8
    assert reg["correction"]["method"] == "holm" and reg["test"]["interval"]["B"] == 2000
    assert {c["id"] for c in reg["comparisons"]} == {f"PC{i}" for i in range(1, 9)}
    P.load_registry(expected_sha256=sha)
    with pytest.raises(P.RegistryChanged):
        P.load_registry(expected_sha256="0" * 64)


def test_holm_known_values():
    out = P.holm({"a": 0.01, "b": 0.04, "c": 0.03, "d": 0.5}, 0.05)
    assert out["a"] == {"p_holm": 0.04, "reject": True}
    assert abs(out["c"]["p_holm"] - 0.09) < 1e-12 and abs(out["b"]["p_holm"] - 0.09) < 1e-12  # monotone
    assert out["d"]["p_holm"] == 0.5 and not out["b"]["reject"]


def test_alignment_refuses_comparator_gaps_and_pairs_views_by_parent():
    s, c = _cohort(5)
    with pytest.raises(ValueError, match="does not cover"):
        P.align(s, c[:-1], by_parent=False)
    full = [_row("full1", "q01", "T1", "up", "up", 1.0, parent="u1", view="full")]
    abl = [_row("name1", "q01", "T1", "up", "down", 0.0, parent="u1", view="name_only")]
    pairs = P.align(full, abl, by_parent=True)
    assert len(pairs) == 1 and pairs[0][1].episode_id == "name1"
    with pytest.raises(ValueError):
        P.align(full, abl, by_parent=False)  # different episodes: only parent pairing aligns views


def test_clear_win_failures_count_and_determinism():
    reg, _ = P.load_registry()
    comp = next(c for c in reg["comparisons"] if c["id"] == "PC2")
    s, c = _cohort(45)
    s[0] = _row("e0", "q01", "T0", "up", None, 0.0)  # a model failure stays in the denominator as incorrect
    r1 = P.run_comparison(comp, s, c, reg["test"])
    r2 = P.run_comparison(comp, s, c, reg["test"])
    assert r1 == r2  # T-A09
    assert r1["estimable"] and r1["n_clusters"] == 45 and r1["predicted_class_distribution"]["<failed>"] == 1
    assert 0.9 < r1["estimate"] <= 1.0 and r1["ci95"][0] > 0.8 and r1["p_value"] == 1 / 2000
    same = P.run_comparison(comp, s, s, reg["test"])
    assert same["estimate"] == 0.0 and same["p_value"] == 1.0


def test_not_estimable_enters_family_with_p_one():
    reg, _ = P.load_registry()
    s, c = _cohort(10)  # < 30 clusters
    fam = P.run_family(reg, {"PC1": (s, c)})
    assert fam["comparisons"]["PC1"]["estimable"] is False and fam["comparisons"]["PC1"]["p_value"] == 1.0
    assert all(v["p_holm"] == 1.0 and not v["reject"] for v in fam["comparisons"].values())


def test_mse_skill_uses_no_change_for_missing_numeric():
    f = P.metric_fn("skill_mse_vs_mean_shift", "all")
    a = _row("e", "q01", "T", None, None, None, detail={"all.mse": 1.0, "all.mse_no_change": 4.0})
    a_fail = _row("e", "q01", "T", None, None, None, detail={"all.mse_no_change": 4.0})
    b = _row("e", "q01", "T", None, None, None, detail={"all.mse": 2.0, "all.mse_no_change": 4.0})
    assert f([(a, b)]) == (0.5, 0.0)
    assert f([(a_fail, b)]) == (-1.0, 0.0)  # failure scored as no change: worse than the mean shift


def test_p03_views_pair_on_condition_not_view_specific_parent():
    """P03 parent ids include the view, so DGN01 pairs meet on the view-independent pair key (family|profile|unit)."""
    from perturb_eval.analysis.aggregate import pair_key_of

    g = {"provenance": {"split_profile": "G02"}}
    gq = {"experimental_units": ["D02:cond7"], "strata": {"profile": "G02"}}
    full_ep = {"task_family": "P03", "episode_id": "eF", "parent_episode_id": "pF"}
    meta_ep = {"task_family": "P03", "episode_id": "eM", "parent_episode_id": "pM"}
    kf, km = pair_key_of(full_ep, g, gq), pair_key_of(meta_ep, g, gq)
    assert kf == km == "P03|G02|D02:cond7"
    i02 = {"task_family": "I02", "episode_id": "e", "parent_episode_id": "shared"}
    assert pair_key_of(i02, g, gq) == "shared"  # I02 views already share their parent
    full = [_row("eF", "q01", "T1", "up", "up", 1.0, parent="pF")]
    abl = [_row("eM", "q01", "T1", "up", "down", 0.0, parent="pM", view="metadata_only")]
    full[0].pair_key, abl[0].pair_key = kf, km
    assert len(P.align(full, abl, by_parent=True)) == 1
    abl[0].readout = "other_gene"  # same query id, different readout: never paired
    with pytest.raises(ValueError, match="does not cover"):
        P.align(full, abl, by_parent=True)


def test_mse_skill_failed_row_without_detail_takes_no_change_from_its_pair():
    f = P.metric_fn("skill_mse_vs_mean_shift", "all")
    a_fail = _row("e", "q01", "T", None, None, None, detail={})  # a failed answer carries no detail at all
    b = _row("e", "q01", "T", None, None, None, detail={"all.mse": 2.0, "all.mse_no_change": 4.0})
    assert f([(a_fail, b)]) == (-1.0, 0.0)


def test_pc5_pearson_gain_counts_failures_as_zero_and_filters_to_q01():
    """DR-044: native-scale systems have no MSE; PC5 is the paired mean-Pearson gain over the mean shift."""
    f = P.metric_fn("pearson_gain_vs_mean_shift", "all")
    a1 = _row("e1", "q01", "T1", None, None, None, detail={"all.pearson": 0.5})
    a2 = _row("e2", "q01", "T2", None, None, None, detail={"all.pearson": None})  # constant / failed
    b1 = _row("e1", "q01", "T1", None, None, None, detail={"all.pearson": 0.2, "all.mse": 1.0})
    b2 = _row("e2", "q01", "T2", None, None, None, detail={"all.pearson": 0.1, "all.mse": 1.0})
    va, vb = f([(a1, b1), (a2, b2)])
    assert va == pytest.approx(0.25) and vb == pytest.approx(0.15)
    reg, _ = P.load_registry()
    pc5 = next(c for c in reg["comparisons"] if c["id"] == "PC5")
    assert pc5["metric"] == "pearson_gain_vs_mean_shift" and pc5["query_kind"] == "numeric_delta"
    s, c = [], []
    for i in range(32):
        for q, kind in (("q01", "numeric_delta"), ("q02", "signed_rank")):
            d_s = {"all.pearson": 0.4} if q == "q01" else {}
            d_c = {"all.pearson": 0.1} if q == "q01" else {}
            rs = _row(f"e{i}", q, f"T{i}", None, None, None, detail=d_s)
            rc = _row(f"e{i}", q, f"T{i}", None, None, None, detail=d_c)
            rs.kind = rc.kind = kind
            s.append(rs)
            c.append(rc)
    res = P.run_comparison(pc5, s, c, reg["test"])
    assert res["estimable"] and res["n_queries"] == 32 and res["estimate"] == pytest.approx(0.3)
    assert "predicted_class_distribution" not in res
