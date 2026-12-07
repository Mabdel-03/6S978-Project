"""Canonical effect scale (spec §6.3; T-D02; plan A2).

    z_ig = log(1 + 1e4 * x_ig / L_i)          natural log, TP10k, L_i = declared library size
    m_cg = mean_{i in c} z_ig
    Δ_pcg = m_pcg - m_0cg                      -> EffectScale.mean_log1p_tp10k_delta

This is a difference of mean log-normalized expression, NOT a log2 fold change. ``library_size_source`` is
declared per source (A2: ``obs.UMI_count`` for the Replogle/Nadig author files, cross-checked against the
stored-feature row sum, which can only be smaller because the author matrix keeps a feature subset).
"""

from __future__ import annotations

import numpy as np

from ..schemas.enums import EffectScale

EFFECT_SCALE = EffectScale.mean_log1p_tp10k_delta
EXPRESSION_BASE = "e"  # natural log
UNITS = "log1p(transcripts per 10k)"
TARGET_SUM = 1e4


def log1p_tp10k(counts: np.ndarray, library_size: np.ndarray) -> np.ndarray:
    lib = np.asarray(library_size, dtype=np.float64)
    if np.any(lib <= 0):
        raise ValueError("library sizes must be positive")
    x = np.asarray(counts, dtype=np.float64)
    return np.log1p(TARGET_SUM * x / lib[:, None])


def mean_log1p_tp10k(counts: np.ndarray, library_size: np.ndarray) -> np.ndarray:
    return log1p_tp10k(counts, library_size).mean(axis=0)


def delta(m_pert: np.ndarray, m_ctrl: np.ndarray) -> tuple[np.ndarray, EffectScale]:
    return np.asarray(m_pert) - np.asarray(m_ctrl), EFFECT_SCALE


def library_crosscheck(umi_count: np.ndarray, row_sum: np.ndarray) -> dict[str, float]:
    """A2: obs.UMI_count must be >= the stored-feature row sum; report the captured fraction."""
    u = np.asarray(umi_count, dtype=np.float64)
    r = np.asarray(row_sum, dtype=np.float64)
    frac = np.divide(r, u, out=np.full_like(r, np.nan), where=u > 0)
    return {"n": int(u.size), "frac_violations": float(np.mean(r > u + 0.5)),
            "captured_fraction_median": float(np.nanmedian(frac)),
            "captured_fraction_p05": float(np.nanpercentile(frac, 5)),
            "captured_fraction_p95": float(np.nanpercentile(frac, 95)),
            "corr": float(np.corrcoef(u, r)[0, 1]) if u.size > 2 else float("nan")}
