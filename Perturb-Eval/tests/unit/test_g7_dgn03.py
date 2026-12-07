"""DGN03 measured context swap (DR-040): pairing and hand-computed rates."""

from __future__ import annotations

import pytest

from perturb_eval.analysis.aggregate import QRow
from perturb_eval.analysis.dgn import context_swap_pairs, dgn03

HEP = "cell_line=HepG2|screen=essential|species=human"
JUR = "cell_line=Jurkat|screen=essential|species=human"
GWPS = "cell_line=K562|day=8|screen=genome_wide|species=human"


def _r(ctx, target, gene, gold, label, system="s", eligible=True):
    return QRow(system, 0, "P03", "baseline_profile", "test", f"{ctx[:12]}{target}", f"q{gene}", "direction3", gene,
                target, {"context_key": ctx}, eligible, "scored", "ok", float(label == gold), label, gold, None,
                ["down", "equivalent_mean", "up"])


def test_pairs_need_same_target_readout_and_both_contexts():
    rows = [_r(HEP, "T1", "g1", "up", "up"), _r(JUR, "T1", "g1", "down", "down"),
            _r(HEP, "T1", "g2", "up", "up"),                        # no Jurkat partner
            _r(JUR, "T2", "g1", "up", "up"),                        # no HepG2 partner
            _r(GWPS, "T1", "g1", "up", "up"),                       # K562 GWPS is not the declared K562 side
            _r(HEP, "T3", "g1", "up", "up", eligible=False), _r(JUR, "T3", "g1", "up", "up")]
    ps = context_swap_pairs(rows)
    assert [(a.cluster, a.readout, p) for a, b, p in ps] == [("T1", "g1", "HepG2<->Jurkat")]


def test_rates_by_hand():
    rows = []
    # T1: gold differs (up vs down); prediction tracks it -> correct change
    rows += [_r(HEP, "T1", "g1", "up", "up"), _r(JUR, "T1", "g1", "down", "down")]
    # T2: gold differs; prediction constant -> insensitive
    rows += [_r(HEP, "T2", "g1", "up", "up"), _r(JUR, "T2", "g1", "down", "up")]
    # T3: gold agrees; prediction changes -> arbitrary sensitivity
    rows += [_r(HEP, "T3", "g1", "equivalent_mean", "equivalent_mean"), _r(JUR, "T3", "g1", "equivalent_mean", "up")]
    # T4: gold agrees; prediction agrees and correct; one failed side elsewhere
    rows += [_r(HEP, "T4", "g1", "down", "down"), _r(JUR, "T4", "g1", "down", "down")]
    rows += [_r(HEP, "T4", "g2", "down", None), _r(JUR, "T4", "g2", "down", "down")]
    res = dgn03(rows, b=200)["s|0|HepG2<->Jurkat"]
    assert res["n_pairs"] == 5 and res["n_gold_differs"] == 2 and res["n_gold_agrees"] == 3 and res["n_targets"] == 4
    assert res["joint_accuracy"] == pytest.approx(2 / 5)          # T1, T4/g1
    assert res["sensitivity_when_gold_differs"] == pytest.approx(1 / 2)   # T1 changed, T2 did not
    assert res["change_rate_when_gold_agrees"] == pytest.approx(2 / 3)    # T3 changed, T4/g2 failed side counts
    assert res["correct_change_rate"] == pytest.approx(1 / 2) and res["n_failed_side"] == 1
    lo, hi = res["ci95"]["joint_accuracy"]
    assert 0.0 <= lo <= 2 / 5 <= hi <= 1.0
