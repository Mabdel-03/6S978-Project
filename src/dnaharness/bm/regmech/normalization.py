"""benchmark_log_ratio_v1 estimator (spec 7.4; REQ-DATA-005).

For construct s, day t, experiment replicate r, fixed construct barcode set K_s (design validity + DNA coverage,
never RNA or targets; identical across days/replicates):
    R_s,t,r = sum_{k in K_s} R_k,t,r          D_s = sum_{k in K_s} D_k
    N_t,r   = RNA library total over the fixed universe (every deposited count row; absent rows = 0)
    N_D     = plasmid library total over that universe          (no pseudocounts in totals)
    y_s,t,r = log2((R_s,t,r + alpha_R) / N_t,r) - log2((D_s + alpha_D) / N_D)
    y_s,t   = mean_r y_s,t,r
alpha_R = alpha_D = 0.5, added ONCE per aggregated construct. The RNA term a = log2(R + alpha_R) and the DNA term
d = log2(D + alpha_D) are stored separately so contrasts cancel library offsets exactly and cross-day contrasts
cancel d exactly.

This is NOT the author pipeline (`author_reproduction`: RNA fractions x plasmid fractions + DESeq2 rlog); the two
normalization IDs never mix within a contrast (spec 7.3). The denominator is the initial plasmid abundance, not
matched integrated reporter DNA.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

NORMALIZATION_ID = "benchmark_log_ratio_v1"
DAYS = (0, 3, 6)
REPS = (1, 2, 3, 4)
RNA_COLS = [f"d{d}_b{b}" for d in DAYS for b in REPS]


@dataclass(frozen=True)
class NormConfig:
    alpha_rna: float = 0.5
    alpha_dna: float = 0.5
    min_barcode_dna: int = 5           # Q1
    min_barcodes: int = 3              # Q2
    min_construct_dna: int = 100       # Q3
    normalization_id: str = NORMALIZATION_ID

    def __post_init__(self):
        if self.normalization_id != NORMALIZATION_ID:
            raise ValueError("benchmark estimator only; author_reproduction is a different pipeline/ID")


def library_totals(barcodes: pd.DataFrame) -> Dict[str, float]:
    """Totals over the full deposited universe: every design row, absent rows / blank cells counted as 0."""
    out = {c: float(barcodes[c + "_used"].sum()) for c in RNA_COLS}
    out["plasmid"] = float(barcodes["plasmid_used"].sum())
    return out


def barcode_keep(barcodes: pd.DataFrame, cfg: NormConfig) -> pd.Series:
    """Q1: a barcode enters K_s iff it has a count row and >= min_barcode_dna plasmid reads (DNA only)."""
    return (~barcodes["source_missing"]) & (barcodes["plasmid_used"] >= cfg.min_barcode_dna)


def aggregate(barcodes: pd.DataFrame, keep: pd.Series) -> pd.DataFrame:
    """Construct-level pooled counts over K_s (wide): construct_id, n_bc_total, n_bc_kept, D, R_<day>_<rep>."""
    b = barcodes.assign(_keep=keep.values)
    kept = b[b["_keep"]]
    g = kept.groupby("construct_id")
    agg = g[[c + "_used" for c in RNA_COLS] + ["plasmid_used"]].sum()
    agg.columns = [f"R_{c}" for c in RNA_COLS] + ["D"]
    agg["n_bc_kept"] = g.size()
    tot = b.groupby("construct_id").size().rename("n_bc_total")
    out = tot.to_frame().join(agg, how="left")
    out["n_bc_kept"] = out["n_bc_kept"].fillna(0).astype(int)
    for c in [f"R_{c}" for c in RNA_COLS] + ["D"]:
        out[c] = out[c].fillna(0.0)
    return out.reset_index()


def log_ratio_table(agg: pd.DataFrame, totals: Dict[str, float], cfg: NormConfig,
                    reps_included: Optional[Dict[int, Sequence[int]]] = None) -> pd.DataFrame:
    """Long table one row per (construct_id, day) with per-replicate a, y and the day mean.

    reps_included: day -> replicate list (Q4 output); default all four."""
    reps_included = reps_included or {d: list(REPS) for d in DAYS}
    ln2 = np.log(2.0)
    d_term = np.log2(agg["D"].to_numpy() + cfg.alpha_dna)
    log_nd = np.log2(totals["plasmid"])
    rows = []
    for day in DAYS:
        cols = {}
        for r in REPS:
            R = agg[f"R_d{day}_b{r}"].to_numpy()
            a = np.log2(R + cfg.alpha_rna)
            y = a - np.log2(totals[f"d{day}_b{r}"]) - d_term + log_nd
            cols[f"R_b{r}"] = R
            cols[f"a_b{r}"] = a
            cols[f"y_b{r}"] = y
        inc = list(reps_included[day])
        Y = np.column_stack([cols[f"y_b{r}"] for r in inc])
        frame = pd.DataFrame({"construct_id": agg["construct_id"].to_numpy(), "day": day, **cols})
        frame["y"] = Y.mean(axis=1)
        frame["n_reps"] = len(inc)
        frame["sd_reps"] = Y.std(axis=1, ddof=1) if len(inc) > 1 else np.nan
        frame["se_rep"] = frame["sd_reps"] / np.sqrt(len(inc))
        frame["reps_included"] = ",".join(f"b{r}" for r in inc)
        frame["D"] = agg["D"].to_numpy()
        frame["d"] = d_term
        frame["var_d_poisson"] = 1.0 / ((agg["D"].to_numpy() + cfg.alpha_dna) * ln2 ** 2)
        frame["n_bc_kept"] = agg["n_bc_kept"].to_numpy()
        frame["rna_zero_reps"] = sum((cols[f"R_b{r}"] == 0).astype(int) for r in inc)
        rows.append(frame)
    return pd.concat(rows, ignore_index=True)


def y_value(R: float, D: float, N: float, ND: float, alpha_rna: float = 0.5, alpha_dna: float = 0.5) -> float:
    """Single pooled-construct log ratio (hand-calculation reference used by tests)."""
    return float(np.log2((R + alpha_rna) / N) - np.log2((D + alpha_dna) / ND))


def epsilon_from_counts(R4: Sequence[float], D4: Sequence[float], alpha_rna: float = 0.5,
                        alpha_dna: float = 0.5) -> float:
    """epsilon on one replicate from pooled counts in state order 00,10,01,11; library terms cancel."""
    c = np.array([1.0, -1.0, -1.0, 1.0])
    a = np.log2(np.asarray(R4, float) + alpha_rna)
    d = np.log2(np.asarray(D4, float) + alpha_dna)
    return float(c @ a - c @ d)
