"""GX-b: D09 knockdown-strength rule KD-1 (DR-031 §4) and the n-level shape used by P09t / D11 P09.

KD-1 reads only the target gene: kd = 1 − mean_arm(tp10k) / mean_ctrl(tp10k); a control detection < 10% makes the
series ineligible; levels are QC-passing primary arms ranked by kd ascending (ties by guide); ≥ 4 levels per series.
Changing any other gene's counts must not change a strength.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd

from perturb_eval.data.dose import DOSE_ORDER_NM, dose_shape
from perturb_eval.data.titration import knockdown_strength, titration_levels

CTX = "cell_line=K562|screen=t|species=human"


def _store(rows: list[dict[int, int]], lib: list[int]):
    indptr, idx, dat = [0], [], []
    for r in rows:
        for j in sorted(r):
            idx.append(j)
            dat.append(r[j])
        indptr.append(len(idx))
    return SimpleNamespace(indptr=np.array(indptr), indices=np.array(idx, dtype=np.uint16),
                           data=np.array(dat, dtype=np.uint16), obs=pd.DataFrame({"total_counts": lib}))


def _fixture(target_counts_per_guide: dict[str, int], ctrl_count: int = 10, n_ctrl: int = 120, n_arm: int = 60,
             other_gene: int = 3, n_small: int = 0):
    """Gene 0 = target (HGNC:1), gene 1 = another gene. Control: target count ctrl_count in every cell."""
    rows, lib, cons = [], [], []
    a = 0
    rows += [{0: ctrl_count, 1: other_gene}] * n_ctrl
    lib += [1000] * n_ctrl
    cons.append({"is_control": True, "start": 0, "stop": n_ctrl, "construct": "nt", "intervention_key": "control"})
    a = n_ctrl
    for g, c in target_counts_per_guide.items():
        n = n_small if g.endswith("_small") else n_arm
        rows += [({0: c} if c else {}) | {1: other_gene}] * n
        lib += [1000] * n
        cons.append({"is_control": False, "start": a, "stop": a + n, "construct": g,
                     "intervention_key": f"crispri:HGNC:1#{g}"})
        a += n
    c = pd.DataFrame(cons)
    c["context_key"] = CTX
    c["n_cells"] = c.stop - c.start
    c["qc_pass"] = ~c.is_control & (c.n_cells >= 50)
    c["primary_construct"] = ~c.is_control
    c["hgnc_id"] = np.where(c.is_control, None, "HGNC:1")
    c["hgnc_symbol"] = np.where(c.is_control, None, "A1BG")
    c["condition_id"] = [f"DX:x:{k}:{g}" for k, g in zip(c.intervention_key, c.construct)]
    feats = pd.DataFrame({"feature_idx": [0, 1], "hgnc_id": ["HGNC:1", "HGNC:2"], "in_mapped_universe": [True, True]})
    return _store(rows, lib), c, feats


FMT = {"library_size": {"column": "total_counts"}}


def test_kd1_values_ranks_and_series():
    st, cons, feats = _fixture({"g_00": 1, "g_01": 8, "g_02": 5, "g_03": 3, "g_04": 10})
    df = knockdown_strength(st, cons, feats, FMT, "DX", "x", CTX)
    kd = dict(zip(df.guide, df.kd))
    assert np.isclose(kd["g_00"], 0.9) and np.isclose(kd["g_01"], 0.2) and np.isclose(kd["g_04"], 0.0)
    ranks = dict(zip(df.guide, df.level_rank))
    assert [g for g, _ in sorted(ranks.items(), key=lambda x: x[1])] == ["g_04", "g_01", "g_02", "g_03", "g_00"]
    assert set(df.series_status) == {"series"} and set(df.n_levels) == {5}
    lev = titration_levels(df)
    assert [k for _, k in sorted(lev["HGNC:1"], key=lambda x: x[1])] == [1, 2, 3, 4, 5]


def test_kd1_reads_only_the_target_gene():
    a = knockdown_strength(*_fixture({"g_00": 1, "g_01": 8, "g_02": 5, "g_03": 3})[:3], FMT, "DX", "x", CTX)
    b = knockdown_strength(*_fixture({"g_00": 1, "g_01": 8, "g_02": 5, "g_03": 3}, other_gene=40)[:3], FMT, "DX",
                           "x", CTX)
    pd.testing.assert_frame_equal(a, b)


def test_kd1_gates():
    df = knockdown_strength(*_fixture({"g_00": 1, "g_01": 8, "g_02": 5})[:3], FMT, "DX", "x", CTX)
    assert set(df.series_status) == {"lt_4_levels"} and (df.level_rank == 0).all()
    df = knockdown_strength(*_fixture({"g_00": 0, "g_01": 0, "g_02": 0, "g_03": 0}, ctrl_count=0)[:3], FMT, "DX",
                            "x", CTX)
    assert set(df.series_status) == {"target_below_detection"} and df.kd.isna().all()
    # a guide below 50 cells is reported, never a level, never pooled
    df = knockdown_strength(*_fixture({"g_00": 1, "g_01": 8, "g_02": 5, "g_03": 3, "g_09_small": 2}, n_small=10)[:3],
                            FMT, "DX", "x", CTX)
    small = df[df.guide == "g_09_small"].iloc[0]
    assert small.level_rank == 0 and not small.qc_pass and set(df.n_levels) == {4}


def test_shape_over_any_level_order():
    assert dose_shape(["up", "up", "up", "up"]) == "monotone_increasing"  # D06 default order unchanged
    assert dose_shape(["equivalent_mean", "up", "up"], (50.0, 500.0, 5000.0)) == "monotone_increasing"
    assert dose_shape(["equivalent_mean", "up", "up"]) == "unresolved"  # 3 labels never fit the 4-dose D06 order
    assert dose_shape(["down", "equivalent_mean", "down", "down", "down"], (1, 2, 3, 4, 5)) == "nonmonotone"
    assert len(DOSE_ORDER_NM) == 4


def test_titration_labels_end_to_end_every_panel_row_carries_the_series_partition(tmp_path, weissman_writer,
                                                                                   hgnc_mini):
    """build_titration_labels on a real synthetic store: the three treated arms are KD-1 levels 1-3 of one series,
    level 2 held out. Every panel row (one per panel gene, several genes) carries that partition (regression: the
    partition was popped from a one-element set once per gene, so a multi-gene panel raised KeyError)."""
    from perturb_eval.data.build import construct_table, load_field_maps, map_features
    from perturb_eval.data.csr_store import CSRStore, build_store
    from perturb_eval.data.effects import LabelPolicy
    from perturb_eval.data.labels import parents_of, responsiveness_by_profile
    from perturb_eval.data.outcomes import Outcomes, compute_context
    from perturb_eval.data.titration import build_titration_labels

    pol = LabelPolicy(bootstrap_draws=200)
    rng = np.random.default_rng(7)
    spec = [("ATF6", "1_ATF6_P1_ENSG00000118217", "ENSG00000118217", 120),
            ("KLF1", "3_KLF1_P1P2_ENSG00000105610", "ENSG00000105610", 100),
            ("ERN1", "2_ERN1_P1_ENSG00000178607", "ENSG00000178607", 90),
            ("non-targeting", "non-targeting_0001", "non-targeting", 500)]
    weissman_writer(tmp_path / "w.h5ad", spec, rng, mu=[40, 30, 0.5, 20, 30, 60],
                    effects={"ATF6": {0: 0.2, 5: 1 / 3}, "KLF1": {3: 3.0}, "ERN1": {1: 0.3, 5: 0.5}})
    fmt = load_field_maps()["formats"]["weissman_author_raw"]
    build_store(tmp_path / "w.h5ad", tmp_path / "s", source_id="DX", source_sha256="a" * 64,
                sort_cols=list(fmt["sort_cols"]), scratch_root=tmp_path / "scr")
    st = CSRStore(tmp_path / "s")
    f = map_features(st.var, fmt, hgnc_mini, st.manifest["var_index"])
    c = construct_table(st, fmt, {"cell_line": "K562"}, "DX", "w.h5ad", hgnc_mini, f)
    ctx = c.context_key.iloc[0]
    compute_context(st, c, f, fmt, pol, tmp_path / "o.npz", source_id="DX", context_key=ctx)
    o = Outcomes(tmp_path / "o.npz")
    par = parents_of(c, "DX", "w")
    tgt = str(par.hgnc_id.iloc[0])  # the series target; the panel excludes it
    strength = pd.DataFrame({"context_key": ctx, "target_hgnc": tgt, "series_status": "series",
                             "level_rank": [1, 2, 3], "node": list(par.node), "condition_id": list(par.condition_id),
                             "kd": [0.2, 0.5, 0.8], "guide": ["g1", "g2", "g3"]})
    splits = {"G08ti": {n: ("test" if k == 2 else "train") for k, n in zip(strength.level_rank, strength.node)}}
    resp = responsiveness_by_profile([{"cid": ctx, "outcomes": o, "parents": par}], splits, pol)
    rep = build_titration_labels("DX", "w", ctx, st, c, f, fmt, o, strength, splits,
                                 {p: v for (p, _), v in resp.items()}, pol, "vtest", tmp_path / "lab.parquet",
                                 tmp_path / "pan.parquet", hgnc_mini, profiles=("G08ti",))
    pan = pd.read_parquet(tmp_path / "pan.parquet")
    lab = pd.read_parquet(tmp_path / "lab.parquet")
    assert rep["stats"] == {"G08ti:series": 1}
    assert len(pan) > 1 and set(pan.partition) == {"test"}
    assert sorted(set(lab.level_rank)) == [1, 2, 3] and len(lab) == 3 * len(pan)
    assert set(lab.loc[lab.level_rank == 2, "partition"]) == {"test"}
    assert set(lab.loc[lab.level_rank != 2, "partition"]) == {"train"}

