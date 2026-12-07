"""Uncertainty for benchmark_log_ratio_v1 contrasts (spec 7.5). Method IDs:

  rep_cond_plasmid_v1            contrast computed within matched replicate columns, then mean and sd/sqrt(n) over
                                 replicates; CONDITIONAL on the observed plasmid counts (d fixed).
  rep_cond_plasmid_moderated_v1  PRIMARY: same, with an empirical-Bayes moderated variance (limma fitFDist moment
                                 estimator; prior d0, s0^2 fit on TRAIN endpoints only).
  barcode_joint_boot_v1          sensitivity: resample barcode identities within each construct (one draw per
                                 resample reused for the plasmid and all 12 RNA samples), 2,000 resamples, seed 1729.
  unconditional_withinday_v1     moderated replicate variance + shared-DNA term sum_s c_s^2 Var(d_s), Var(d_s) by the
                                 Poisson delta method 1/((D_s+alpha) ln^2 2).
  crossday_unpaired_v1           delta_epsilon_tu = mean_r a-contrast(u) - mean_r a-contrast(t): d cancels exactly;
                                 Var = s_u^2/n_u + s_t^2/n_t (replicate series not assumed paired across days).
  cov_propagation_v1             per-family 12x12 covariance over (state, day): block-diagonal replicate covariance of
                                 day means + the shared DNA term on every (s,t),(s,u) pair; Var(c'y) = c' Sigma c.
"""
from __future__ import annotations

from typing import Dict, Optional, Sequence, Tuple

import numpy as np

EPS_COEF = np.array([1.0, -1.0, -1.0, 1.0])
STATE_ORDER = ("00", "10", "01", "11")


# ----------------------------------------------------------------------------------------- moderation

def _trigamma_inverse(x: np.ndarray) -> np.ndarray:
    """limma::trigammaInverse (Newton on 1/trigamma)."""
    from scipy.special import polygamma
    x = np.asarray(x, float)
    y = 0.5 + 1.0 / x
    for _ in range(50):
        tri = polygamma(1, y)
        dif = tri * (1 - tri / x) / polygamma(2, y)
        y = y + dif
        if np.all(np.abs(-dif / y) < 1e-8):
            break
    return y


def fit_moderation_prior(s2: np.ndarray, df: np.ndarray) -> Tuple[float, float]:
    """limma fitFDist moment estimator. Returns (d0, s0^2). d0 = inf when the variances look homogeneous."""
    from scipy.special import digamma, polygamma
    s2 = np.asarray(s2, float)
    df = np.asarray(df, float)
    ok = np.isfinite(s2) & (s2 > 0) & (df > 0)
    s2, df = s2[ok], df[ok]
    z = np.log(s2)
    e = z - digamma(df / 2) + np.log(df / 2)
    emean = e.mean()
    evar = e.var(ddof=1) - np.mean(polygamma(1, df / 2))
    if evar > 0:
        d0 = float(2 * _trigamma_inverse(np.array([evar]))[0])
        s0sq = float(np.exp(emean + digamma(d0 / 2) - np.log(d0 / 2)))
    else:
        d0, s0sq = float("inf"), float(np.exp(emean))
    return d0, s0sq


def moderate(s2: np.ndarray, df: np.ndarray, d0: float, s0sq: float) -> Tuple[np.ndarray, np.ndarray]:
    """Posterior variance and its df."""
    s2 = np.asarray(s2, float)
    df = np.asarray(df, float)
    if not np.isfinite(d0):
        return np.full_like(s2, s0sq), np.full_like(df, np.inf)
    return (d0 * s0sq + df * s2) / (d0 + df), d0 + df


def t_interval(point: np.ndarray, se: np.ndarray, df: np.ndarray, level: float = 0.95) -> Tuple[np.ndarray, np.ndarray]:
    from scipy.stats import norm, t
    q = np.where(np.isfinite(df), t.ppf(0.5 + level / 2, np.where(np.isfinite(df), df, 1.0)), norm.ppf(0.5 + level / 2))
    return point - q * se, point + q * se


# ----------------------------------------------------------------------------------------- propagation

def propagate(c: Sequence[float], sigma: np.ndarray) -> float:
    c = np.asarray(c, float)
    return float(c @ sigma @ c)


def family_covariance(y_reps: Dict[int, np.ndarray], var_d: np.ndarray, days: Sequence[int] = (0, 3, 6),
                      unconditional: bool = True) -> np.ndarray:
    """Sigma (12x12) over index (state i, day j) -> 4*j + i in STATE_ORDER x days.

    y_reps[day]: array (4 states, n_reps) of per-replicate log ratios. Day blocks: sample covariance / n (cross-day
    RNA covariance 0: unpaired). Shared DNA: Var(d_s) added to every (s,t),(s,u) entry (the same -d_s enters y_s at
    every day)."""
    nd = len(days)
    sig = np.zeros((4 * nd, 4 * nd))
    for j, t in enumerate(days):
        Y = np.asarray(y_reps[t], float)
        n = Y.shape[1]
        if n > 1:
            sig[4 * j:4 * j + 4, 4 * j:4 * j + 4] = np.cov(Y, ddof=1) / n
    if unconditional:
        for i in range(4):
            for j in range(nd):
                for k in range(nd):
                    sig[4 * j + i, 4 * k + i] += var_d[i]
    return sig


def contrast_vector(name: str, day_index: int, n_days: int = 3, other_day_index: Optional[int] = None) -> np.ndarray:
    """Coefficient vector over the 12 (state, day) entries."""
    v = np.zeros(4 * n_days)
    if name == "epsilon":
        v[4 * day_index:4 * day_index + 4] = EPS_COEF
    elif name == "delta_epsilon":
        v[4 * other_day_index:4 * other_day_index + 4] += EPS_COEF
        v[4 * day_index:4 * day_index + 4] -= EPS_COEF
    elif name == "y11":
        v[4 * day_index + 3] = 1.0
    else:
        raise ValueError(name)
    return v


# ----------------------------------------------------------------------------------------- barcode bootstrap

def barcode_joint_boot(bc_counts: np.ndarray, bc_mask: np.ndarray, quartets: np.ndarray, n_boot: int = 2000,
                       seed: int = 1729, alpha_rna: float = 0.5, alpha_dna: float = 0.5,
                       day_cols: Sequence[Sequence[int]] = ((0, 1, 2, 3), (4, 5, 6, 7), (8, 9, 10, 11)),
                       reps_included: Optional[Sequence[Sequence[int]]] = None, chunk: int = 50,
                       ) -> np.ndarray:
    """Joint barcode resampling.

    bc_counts: (n_constructs, max_bc, 13) kept-barcode counts (12 RNA columns in d0b1..d6b4 order, then plasmid);
    bc_mask: (n_constructs, max_bc) True for kept barcodes (K_s); quartets: (n_families, 4) construct row indices
    in state order. Each resample draws |K_s| barcodes with replacement per construct ONCE and reuses that draw for
    the plasmid and every RNA column. Returns eps_boot (n_boot, n_families, n_days)."""
    rng = np.random.default_rng(seed)
    n_cons, max_bc, _ = bc_counts.shape
    k = bc_mask.sum(axis=1)
    order = np.argsort(~bc_mask, axis=1, kind="stable")           # kept barcodes first
    packed = np.take_along_axis(bc_counts, order[:, :, None], axis=1)
    reps_included = reps_included or [list(range(4))] * len(day_cols)
    n_fam = quartets.shape[0]
    out = np.empty((n_boot, n_fam, len(day_cols)))
    kk = np.maximum(k, 1)[:, None]
    for b0 in range(0, n_boot, chunk):
        nb = min(chunk, n_boot - b0)
        u = rng.random((nb, n_cons, max_bc))
        idx = np.minimum((u * kk).astype(np.int64), max_bc - 1)          # (nb, n_cons, max_bc)
        valid = (np.arange(max_bc)[None, None, :] < k[None, :, None])
        g = np.take_along_axis(packed[None, :, :, :], idx[:, :, :, None], axis=2)  # (nb,n_cons,max_bc,13)
        sums = (g * valid[..., None]).sum(axis=2)                          # (nb, n_cons, 13)
        a = np.log2(sums[:, :, :12] + alpha_rna)
        d = np.log2(sums[:, :, 12] + alpha_dna)
        for j, cols in enumerate(day_cols):
            inc = [cols[r] for r in reps_included[j]]
            a_bar = a[:, :, inc].mean(axis=2)                              # (nb, n_cons)
            yq = a_bar[:, quartets] - d[:, quartets]                       # (nb, n_fam, 4)
            out[b0:b0 + nb, :, j] = yq @ EPS_COEF
    return out


def crossday_unpaired(eps_reps_t: np.ndarray, eps_reps_u: np.ndarray) -> Tuple[float, float]:
    """delta_epsilon_tu from RNA-term contrasts only (d cancels). Inputs: per-replicate a-contrasts c'a_{t,r}."""
    et, eu = np.asarray(eps_reps_t, float), np.asarray(eps_reps_u, float)
    point = eu.mean() - et.mean()
    var = eu.var(ddof=1) / len(eu) + et.var(ddof=1) / len(et)
    return float(point), float(np.sqrt(var))
