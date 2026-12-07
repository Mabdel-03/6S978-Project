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
