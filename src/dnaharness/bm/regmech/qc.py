"""Pilot QC policy (spec 7.7), calibrated without targets and frozen after M2.

  Q1 barcode DNA >= 5 reads to enter K_s                     (normalization.barcode_keep)
  Q2 >= 3 barcodes in K_s per construct                       construct flag `few_barcodes`
  Q3 construct DNA total (sum over K_s) >= 100                construct flag `low_dna`
  Q4 replicate exclusion from CONTROL constructs only: per day, leave-one-out Pearson r of a replicate's control
     log ratios vs the mean of the others < median(r) - 0.10, or library < 0.25 x median library -> excluded.
     The authors' b1-b3 set is always run as a sensitivity.
  Q5 zero RNA with adequate DNA is a valid (possibly inactive) reporter: never a missing value
  Q6 flag endpoints whose construct SE(y) > 1.0 (kept; excluded from the high-precision subset)
  Q7 pseudocount sensitivity: |eps(alpha=1) - eps(alpha=0.5)| > 0.25 -> exclude (pseudocount-dominated);
     > 0.10 -> flag
  Q8 main set excludes the 2 identity-control families (kept as an identity-control set), the 5 overlapping-
     window families, and any invalid mapping; triples are a separate exploratory panel.
"""
from __future__ import annotations

from typing import Dict, List, Sequence

import numpy as np
import pandas as pd

from .normalization import DAYS, REPS

QC_DEFAULTS = {
    "q2_min_barcodes": 3, "q3_min_construct_dna": 100, "q4_loo_drop": 0.10, "q4_min_library_frac": 0.25,
    "q6_max_se_y": 1.0, "q7_exclude": 0.25, "q7_flag": 0.10, "min_reps": 2,
}


def replicate_selection(cd: pd.DataFrame, constructs: pd.DataFrame, totals: Dict[str, float],
                        cfg: Dict = QC_DEFAULTS) -> Dict:
    """Q4 on control constructs passing Q2/Q3. Returns {"reps_included": {day: [...]}, "diagnostics": {...}}."""
    ctrl_ids = set(constructs.loc[constructs["construct_kind"] == "control", "construct_id"])
    good = cd[cd["construct_id"].isin(ctrl_ids) & (cd["n_bc_kept"] >= cfg["q2_min_barcodes"]) &
              (cd["D"] >= cfg["q3_min_construct_dna"])]
    out, diag = {}, {}
    for day in DAYS:
        sub = good[good["day"] == day]
        Y = np.column_stack([sub[f"y_b{r}"].to_numpy() for r in REPS])
        loo = []
        for i, r in enumerate(REPS):
            others = np.delete(Y, i, axis=1).mean(axis=1)
            loo.append(float(np.corrcoef(Y[:, i], others)[0, 1]))
        libs = [totals[f"d{day}_b{r}"] for r in REPS]
        med_r, med_l = float(np.median(loo)), float(np.median(libs))
        keep = [r for r, rr, lib in zip(REPS, loo, libs)
                if rr >= med_r - cfg["q4_loo_drop"] and lib >= cfg["q4_min_library_frac"] * med_l]
        out[day] = keep
        diag[day] = {"loo_r": dict(zip([f"b{r}" for r in REPS], loo)), "library": dict(zip([f"b{r}" for r in REPS], libs)),
                     "median_loo_r": med_r, "kept": [f"b{r}" for r in keep], "n_controls": int(len(sub)),
                     "pairwise_r": np.corrcoef(Y.T).round(4).tolist()}
    return {"reps_included": out, "diagnostics": diag}


def construct_flags(cd: pd.DataFrame, cfg: Dict = QC_DEFAULTS) -> pd.DataFrame:
    f = cd[["construct_id", "day"]].copy()
    f["few_barcodes"] = cd["n_bc_kept"] < cfg["q2_min_barcodes"]
    f["low_dna"] = cd["D"] < cfg["q3_min_construct_dna"]
    f["se_flag"] = cd["se_rep"] > cfg["q6_max_se_y"]
    f["rna_zero_all_reps"] = cd["rna_zero_reps"] == cd["n_reps"]
    return f


def attrition_waterfall(steps: List[Dict]) -> pd.DataFrame:
    return pd.DataFrame(steps)
