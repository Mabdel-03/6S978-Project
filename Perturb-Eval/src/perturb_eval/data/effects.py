"""Effects, simultaneous intervals and four-state labels (spec §6.3-6.4; plan A4/A5; T-D05, T-D06).

Policy ``conditional_bootstrap_max_t_v1``
----------------------------------------
* Resampling unit: cell, multinomial (Efron) bootstrap within each arm; inference_scope = conditional_screen.
* Weights come from a Philox generator keyed by SHA-256(policy_seed, source, context, arm). The CONTROL key does
  not depend on any panel or treated arm, so one control draw per (source, context, b) is shared by every
  condition in that context: shared-control dependence is preserved across a contrast panel.
* Arm means per draw: M*_b = W_b · Z / n  (W_b multinomial counts, Z = log1p-TP10k per cell), computed EXACTLY in
  float64 on a 2^-30 grid so the bits do not depend on the BLAS kernel or CPU (``exact_weighted_sums``; DR-017).
* Δ*_bg = M*_p,bg − M*_0,bg ; se_g = sd_b(Δ*_bg) floored at ``variance_floor`` (0.005);
  a gene with zero bootstrap variance AND zero control detection is ineligible (zero_information_policy).
* t_bg = (Δ*_bg − Δ̂_g)/se_g; c = 95th percentile over b of max_g |t_bg| across the panel's eligible genes;
  interval Δ̂_g ± c·se_g (simultaneous over the named panel, under the bootstrap's assumptions).
* Eligibility: control mean m0_g ≥ 0.10 and detection ≥ 10% among the context-POOLED control cells (outcome-blind;
  DR-014: under plate matching the arm's plate-group control supplies Δ̂ and the bootstrap, never eligibility).
* Labels with margin ε: up if L > ε; down if U < −ε; equivalent_mean if [L, U] ⊆ [−ε, ε]; else unresolved.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Any

import numpy as np

POLICY = "conditional_bootstrap_max_t_v1"


@dataclass(frozen=True)
class LabelPolicy:
    name: str = POLICY
    confidence_level: float = 0.95
    bootstrap_draws: int = 2000
    seed: int = 20261206
    resampling_unit: str = "cell"
    pairing_fields: tuple[str, ...] = ()
    simultaneous_family: str = "parent_episode_query_panel"
    zero_information_policy: str = "ineligible_if_zero_variance_and_undetected"
    variance_floor: float = 0.005
    effect_scale: str = "mean_log1p_tp10k_delta"
    equivalence_margin: float = 0.10
    min_control_mean: float = 0.10
    min_control_detection: float = 0.10
    inference_scope: str = "conditional_screen"

    def as_dict(self) -> dict[str, Any]:
        return {k: (list(v) if isinstance(v, tuple) else v) for k, v in self.__dict__.items()}

    def sha256(self) -> str:
        import json

        return hashlib.sha256(json.dumps(self.as_dict(), sort_keys=True).encode()).hexdigest()


def philox(policy_seed: int, *parts: str) -> np.random.Generator:
    h = hashlib.sha256("\x1f".join([str(policy_seed), *parts]).encode()).digest()
    key = np.frombuffer(h[:16], dtype=np.uint64)
    return np.random.Generator(np.random.Philox(key=key))


def multinomial_weights(rng: np.random.Generator, n: int, draws: int) -> np.ndarray:
    return rng.multinomial(n, np.full(n, 1.0 / n), size=draws).astype(np.float32)


GRID_MAX_BITS = 30  # values are put on the 2^-S grid, S <= 30: a no-op for float32 log1p-TP10k values >= 2^-7


def grid_bits(z: np.ndarray, max_row_weight: float) -> int:
    """Largest S <= GRID_MAX_BITS with max_row_weight * max|z| * 2^S < 2^52: every partial sum of W·Q is then an
    integer multiple of 2^-S below 2^52 * 2^-S in magnitude, i.e. exactly representable in float64."""
    import math

    amax = float(max(np.max(z), -np.min(z))) if z.size else 0.0  # no |z| temporary (GWPS controls: 2.4 GB)
    if amax == 0.0 or max_row_weight == 0:
        return GRID_MAX_BITS
    e = math.frexp(max_row_weight * (amax + 1.0))[1]  # bound < 2^e (the +1 absorbs the rounding to the grid)
    s = min(GRID_MAX_BITS, 52 - e)
    if s < 8:
        raise ValueError(f"exact weighted sums impossible: bound 2^{e} leaves {s} grid bits")
    return s


def exact_weighted_sums(w: np.ndarray, z: np.ndarray, gene_block: int = 1024) -> np.ndarray:
    """W·Z for nonnegative integer weights W (rows × cells) and real Z (cells × genes), returned in float64 and
    independent of the BLAS kernel, the CPU and the summation order (DR-017 amendment 2).

    Z is rounded to the grid 2^-S (``grid_bits``; for log1p-TP10k inputs this changes no value >= 2^-7 and moves
    smaller ones by < 2^-31). Products and every partial sum are then exact in float64, so dgemm returns the exact
    sum whatever its blocking or FMA order. The sgemm used before was not CPU-invariant even with
    OPENBLAS_CORETYPE forced (Zen3/Sapphire Rapids vs Zen4/Zen5 gave different bits; DGEMM segfaulted on Zen5)."""
    w64 = np.asarray(w, dtype=np.float64)
    if w64.size and (np.any(w64 < 0) or np.any(w64 != np.rint(w64))):
        raise ValueError("exact_weighted_sums needs nonnegative integer weights")
    s = grid_bits(z, float(w64.sum(axis=1).max()) if w64.size else 0.0)
    out = np.empty((w64.shape[0], z.shape[1]), dtype=np.float64)
    for g in range(0, z.shape[1], gene_block):
        q = np.ldexp(np.rint(np.ldexp(np.asarray(z[:, g:g + gene_block], dtype=np.float64), s)), -s)
        out[:, g:g + gene_block] = w64 @ q
    return out


def bootstrap_means(z: np.ndarray, rng: np.random.Generator, draws: int, chunk: int = 250) -> np.ndarray:
    """(draws × genes) bootstrap arm means; z is (cells × genes). Exact and CPU-invariant (``exact_weighted_sums``)."""
    n = z.shape[0]
    out = np.empty((draws, z.shape[1]), dtype=np.float64)
    for s in range(0, draws, chunk):
        w = multinomial_weights(rng, n, min(chunk, draws - s))
        out[s:s + w.shape[0]] = exact_weighted_sums(w, z) / n
    return out


@dataclass
class ControlDraws:
    """Shared control bootstrap for one (source, context): computed once, reused by every treated arm."""

    source: str
    context: str
    mean: np.ndarray  # (genes,)
    detection: np.ndarray  # (genes,)
    draws: np.ndarray  # (B, genes)
    n_cells: int
    key: str

    @classmethod
    def build(cls, z0: np.ndarray, policy: LabelPolicy, source: str, context: str) -> "ControlDraws":
        rng = philox(policy.seed, source, context, "__control__")
        return cls(source, context, z0.mean(0).astype(np.float64), (z0 > 0).mean(0).astype(np.float64),
                   bootstrap_means(z0, rng, policy.bootstrap_draws), z0.shape[0],
                   f"{policy.seed}|{source}|{context}|__control__")


@dataclass
class PanelResult:
    genes: list[int]
    delta: np.ndarray
    se: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    critical_value: float
    eligible: np.ndarray
    labels: list[str]
    ineligible_reasons: dict[int, str] = field(default_factory=dict)


def label_from_interval(lo: float, hi: float, eps: float) -> str:
    if lo > eps:
        return "up"
    if hi < -eps:
        return "down"
    if lo >= -eps and hi <= eps:
        return "equivalent_mean"
    return "unresolved"


def is_plate_group_control(ctrl: ControlDraws) -> bool:
    """True when ``ctrl`` is a plate-matched control group (``outcomes.control_context`` adds the group)."""
    return "|control_group=" in ctrl.context


def base_eligibility(ctrl: ControlDraws, panel: list[int], policy: LabelPolicy,
                     eligible_base: np.ndarray | None) -> np.ndarray:
    """Control-expression eligibility of the panel genes (DR-014 decision 1: the CONTEXT-POOLED control decides
    eligibility and panel selection; a plate group's control only supplies Δ̂ and the bootstrap).

    ``eligible_base`` is the pooled mask over the full universe (``labels.eligible_mask(outcomes)``). Without it the
    thresholds are applied to ``ctrl``, which is the pooled control for every non-plate-matched source; for a plate
    group that would let about 676 vehicle cells overrule the pooled rule, so it is refused (audit B3, DR-055)."""
    if eligible_base is not None:
        return np.asarray(eligible_base, dtype=bool)[list(panel)].copy()
    if is_plate_group_control(ctrl):
        raise ValueError(f"plate-matched control {ctrl.context!r}: pass the context-pooled eligibility (DR-014)")
    return (ctrl.mean[panel] >= policy.min_control_mean) & (ctrl.detection[panel] >= policy.min_control_detection)


def panel_intervals(zp: np.ndarray, ctrl: ControlDraws, panel: list[int], policy: LabelPolicy, arm_key: str,
                    eps: float | None = None, eligible_base: np.ndarray | None = None) -> PanelResult:
    """Simultaneous max-t intervals for one treated arm over a fixed panel of gene indices.
    ``eligible_base``: the context-pooled control eligibility over the universe (``base_eligibility``)."""
    eps = policy.equivalence_margin if eps is None else eps
    panel = list(panel)
    rng = philox(policy.seed, ctrl.source, ctrl.context, arm_key)
    zp_panel = zp[:, panel]
    mp = zp_panel.mean(0).astype(np.float64)
    d_hat = mp - ctrl.mean[panel]
    boot = bootstrap_means(zp_panel, rng, policy.bootstrap_draws) - ctrl.draws[:, panel]
    se_raw = boot.std(axis=0, ddof=1)
    eligible = base_eligibility(ctrl, panel, policy, eligible_base)
    reasons = {}
    for i, g in enumerate(panel):
        if not eligible[i]:
            reasons[g] = "control_expression_below_threshold"
        elif se_raw[i] == 0:
            eligible[i] = False
            reasons[g] = "zero_information"
    se = np.maximum(se_raw, policy.variance_floor)
    if eligible.any():
        t = np.abs(boot[:, eligible] - d_hat[eligible]) / se[eligible]
        c = float(np.quantile(t.max(axis=1), policy.confidence_level))
    else:
        c = float("nan")
    lo, hi = d_hat - c * se, d_hat + c * se
    labels = [label_from_interval(lo[i], hi[i], eps) if eligible[i] else "ineligible" for i in range(len(panel))]
    return PanelResult(panel, d_hat, se, lo, hi, c, eligible, labels, reasons)


def nt_null_rate(z_nt: np.ndarray, arm_sizes: list[int], panels: list[list[int]], policy: LabelPolicy,
                 source: str, context: str, n_pseudo: int = 200) -> dict[str, Any]:
    """NT pseudo-perturbation null: split NT cells into calibration/control pools; size-matched pseudo-arms
    from the calibration pool go through the full labeling against the control pool. Returns the fraction of
    pseudo-panels with ANY directional (up/down) call; gate: <= 5%."""
    rng = philox(policy.seed, source, context, "__nt_split__")
    perm = rng.permutation(z_nt.shape[0])
    half = z_nt.shape[0] // 2
    calib, pool = z_nt[perm[:half]], z_nt[perm[half:]]
    ctrl = ControlDraws.build(pool, policy, source, context + "|nt_null_pool")
    hits, n_det, n_eq, total = 0, 0, 0, 0
    for k in range(n_pseudo):
        size = int(arm_sizes[k % len(arm_sizes)])
        size = min(size, calib.shape[0])
        idx = philox(policy.seed, source, context, f"__nt_pseudo_{k}__").choice(calib.shape[0], size, replace=False)
        panel = panels[k % len(panels)]
        r = panel_intervals(calib[idx], ctrl, panel, policy, f"__nt_pseudo_{k}__")
        directional = sum(1 for lab in r.labels if lab in ("up", "down"))
        hits += directional > 0
        n_det += directional
        n_eq += sum(1 for lab in r.labels if lab == "equivalent_mean")
        total += int(r.eligible.sum())
    return {"n_pseudo_panels": n_pseudo, "frac_panels_with_directional_call": hits / n_pseudo,
            "directional_calls": n_det, "equivalent_calls": n_eq, "eligible_readouts": total,
            "calibration_cells": int(calib.shape[0]), "control_pool_cells": int(pool.shape[0])}
