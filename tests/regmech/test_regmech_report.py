"""Sensitivity re-scoring, M2 power arithmetic, claim summaries and report tables (no runs needed)."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from dnaharness.bm.regmech import analysis as A
from dnaharness.bm.regmech import m2 as M2
from dnaharness.bm.regmech import report as RP
from dnaharness.bm.regmech.collect import claims_summary


def _frame(seed: int = 0) -> pd.DataFrame:
    """Synthetic B_missing trials: 6 components x 2 families x 3 days x 2 attempts x 3 conditions, one model."""
    rng = np.random.default_rng(seed)
    rows = []
    c = 2.05
    for comp in range(6):
        for fam in range(2):
            fid = f"f{comp}_{fam}"
            for day in (0, 3, 6):
                y11 = rng.normal(0, 1)
                for cond, noise in (("b_missing_raw", 0.3), ("b_missing_annotations", 0.8),
                                    ("b_missing_wrongdna_raw", 0.8)):
                    for att in (0, 1):
                        yh = y11 + rng.normal(0, noise) if rng.random() > 0.1 else np.nan
                        loss = 1.0 if np.isnan(yh) else min(abs(yh - y11) / c, 1.0)
                        rows.append({"model": "m", "condition": cond, "track": "B_missing", "attempt": att,
                                     "query_id": f"{fid}|d{day}", "family_id": fid, "component_id": f"g{comp}",
                                     "day": day, "y11_hat": yh, "y11_measured": y11, "reward": 1.0 - loss,
                                     "high_precision": fam == 0})
    return pd.DataFrame(rows)


def test_component_weights_equal_registered_hierarchy():
    T = _frame()
    g = T[T["condition"] == "b_missing_raw"]
    loss = 1.0 - g["reward"].to_numpy()
    via_w = A._comp_loss(g, loss)
    ref = A.b_component_loss(T, "m", "b_missing_raw")
    assert np.allclose(via_w.sort_index().to_numpy(), ref.sort_index().to_numpy())


def test_sensitivity_reproduces_scorer_and_scales_c():
    T = _frame()
    fd = T.drop_duplicates(["family_id", "day"])[["family_id", "day", "y11_measured"]].rename(
        columns={"y11_measured": "y11_b123"})
    covs = {f: np.eye(12) * 0.01 for f in T["family_id"].unique()}
    s = A.sensitivity(T, fd, covs, 2.05, n_draws=20)
    assert s["reproduction_max_abs_diff"] < 1e-12
    # b1-b3 gold identical to the measured gold -> identical contrasts
    k = "m|H1:raw"
    assert math.isclose(s["replicates_b1_b3"]["contrasts"][k]["mean"], A.paired(
        A.b_component_loss(T, "m", "b_missing_raw"), A.b_component_loss(T, "m", "b_missing_annotations"))["mean"])
    # halving c can only raise every bounded loss (clipped at 1)
    assert s["c_half"]["contrasts"][k]["loss_a"] >= s["replicates_b1_b3"]["contrasts"][k]["loss_a"] - 1e-12
    assert s["high_precision"]["n_trials"] == int(T["high_precision"].sum())
    gr = s["gold_redraw"]["contrasts"][k]
    assert gr["lo"] <= gr["mean"] <= gr["hi"] and s["gold_redraw"]["n_draws"] == 20


def test_power_curve_matches_closed_form():
    pc = M2.power_curve(0.2, 0.0244, ns=[100])
    z = math.sqrt(100) * 0.0244 / 0.2 - 1.96
    assert math.isclose(pc["power"].iloc[0], 0.5 * (1 + math.erf(z / math.sqrt(2))))
    # n_req from the analysis formula reaches power ~0.80
    n_req = math.ceil(((1.96 + 0.84) * 0.2 / 0.0244) ** 2)
    assert 0.79 <= M2.power_curve(0.2, 0.0244, ns=[n_req])["power"].iloc[0] <= 0.82


def test_claims_summary_by_kind():
    ev = {"n_claims": 3, "factual_rate": 0.5, "support_rate": 1.0, "relevance_rate": 1.0, "epistemic_rate": 0.67,
          "cites_hidden_target": False,
          "claims": [{"kind": "hypothesis", "schema_valid": True, "factual": None, "supported": True,
                      "epistemic_ok": False},
                     {"kind": "hypothesis", "schema_valid": True, "factual": None, "supported": True,
                      "epistemic_ok": True},
                     {"kind": "substring", "schema_valid": True, "factual": True, "supported": True,
                      "epistemic_ok": True}]}
    s = claims_summary(ev)
    assert s["by_kind"]["hypothesis"] == {"n": 2, "schema_valid": 2, "factual": 0, "supported": 2, "epistemic_ok": 1}
    assert claims_summary(None) is None
    tr = [{"model_id": "m", "track": "B_missing", "parse_status": "valid", "component_scores": {"claims": s}}]
    ev_t = RP.t_evidence(pd.DataFrame(), tr)
    assert ev_t.loc[0, "causal_claims"] == 2 and ev_t.loc[0, "unsupported_causal_rate"] == 0.5


def test_report_tables_and_panel_order():
    an = {"B": {"m": {"loss": {"b_missing_raw": {"mean": 0.3, "n_components": 6}},
                      "collapse": {"b_missing_raw": {"additive_copy_rate": 0.1, "modal_share": 0.1, "identity": {},
                                                     "collapsed": False}},
                      "contrasts": {"H1:raw": {"n": 6, "mean": 0.05, "lo": 0.01, "hi": 0.09, "p_le_0": 0.01,
                                               "loss_a": 0.3, "loss_b": 0.35}}}},
          "holm": {"m|H1:raw": {"p": 0.01, "holm_threshold": 0.05, "reject": True}},
          "validity": {"m": {"atomic": {"status": "TESTS"}, "B_missing": {"status": "TESTS"}}}}
    bc = RP.t_b_contrasts(an)
    assert bc.loc[0, "holm_reject"] and bc.loc[0, "diff"] == 0.05
    assert list(RP.t_validity(an).columns) == ["model", "B_missing", "atomic"]
    keys = ["H3:raw:B4", "S1:raw:no_dna", "H2:native", "H1:raw", "H1:native"]
    assert sorted(keys, key=RP._panel_key) == ["H1:native", "H1:raw", "H2:native", "S1:raw:no_dna", "H3:raw:B4"]
    assert RP._f(None) == "-" and RP._f(True) == "yes" and RP._f(np.int64(3)) == "3" and RP._f(0.12345) == "0.123"


def test_eval_plans_honour_per_model_secondary_attempts(tmp_path):
    from pathlib import Path

    import yaml
    sup = {"strict_supported": True, "minimal_supported": True, "strict_json_parse": 1.0}
    fz = {"5_model_matrix": {"supported": {"qwen3-32b": sup, "qwen3-4b": sup}},
          "4_token_budget": {"qwen3-32b": {"policy": "regmech_sampled_16k", "max_generated_tokens": 16384},
                             "qwen3-4b": {"policy": "regmech_sampled", "max_generated_tokens": 12288}},
          "7_attempts": {"qwen3-32b": {"primary": 3, "secondary": 1}, "qwen3-4b": {"primary": 3, "secondary": 3}}}
    fp = tmp_path / "freeze.yaml"
    fp.write_text(yaml.safe_dump(fz))
    out = M2.eval_plans(str(fp), str(tmp_path / "plans"), models=["qwen3-32b", "qwen3-4b"])
    plans = {k: yaml.safe_load(Path(v).read_text()) for k, v in out.items()}
    cells = {k: {c["model"]: c for c in p["cells"]} for k, p in plans.items()}
    assert plans["eval_core"]["attempts"] == 3 and plans["eval_exact"]["attempts"] == 1
    assert plans["eval_bsec"]["attempts"] == 3
    assert cells["eval_bsec"]["qwen3-32b"]["attempts"] == 1 and "attempts" not in cells["eval_bsec"]["qwen3-4b"]
    assert all("attempts" not in c for k in ("eval_core", "eval_exact") for c in cells[k].values())
    assert cells["eval_core"]["qwen3-32b"]["policy"] == "regmech_sampled_16k"
    assert "policy" not in cells["eval_core"]["qwen3-4b"]
