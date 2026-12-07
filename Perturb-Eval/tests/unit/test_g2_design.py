"""T-D08: declared design vs measured arms; a missing arm is reported, never synthesized."""

from __future__ import annotations

import pandas as pd

from perturb_eval.data.design import design_coverage

DESIGN = {"context_column": "treatment", "contexts": ["Tm", "DMSO"], "arms": [[], ["ATF6"], ["ATF6", "ERN1"]]}


def _rows(drop=None):
    rows = []
    for t in ("Tm", "DMSO"):
        ck = f"cell_line=K562|species=human|treatment={t}"
        rows.append(dict(context_key=ck, is_control=True, qc_pass=False, hgnc_symbol=None, n_cells=300))
        for sym in ("ATF6", "ERN1+ATF6"):
            if (t, sym) == drop:
                continue
            rows.append(dict(context_key=ck, is_control=False, qc_pass=True, hgnc_symbol=sym, n_cells=120))
    return pd.DataFrame(rows)


def test_complete_design_passes_and_counts_cells():
    cov = design_coverage(_rows(), DESIGN)
    assert cov["complete_factorial"] and cov["declared_arms"] == 6 and cov["measured_declared_arms"] == 6
    assert cov["per_context"]["Tm"]["cells"]["ATF6+ERN1"] == 120 and cov["min_cells_per_arm"] == 120


def test_missing_arm_reported_not_synthesized():
    cov = design_coverage(_rows(drop=("DMSO", "ERN1+ATF6")), DESIGN)
    assert not cov["complete_factorial"] and cov["synthesized_arms"] == 0
    assert cov["per_context"]["DMSO"]["missing"] == ["ATF6+ERN1"]
