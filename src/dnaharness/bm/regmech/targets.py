"""Canonical states, target formulas and edit algebra (spec 4).

States are ordered 00, 10, 01, 11:
  00 native/reference insert; 10 designed disruption of motif A; 01 of motif B; 11 joint, with its OWN actual
  assayed insert (independently scrambled: not the union of the 10 and 01 edits in this source).

All formulas are on the benchmark log2 RNA/plasmid scale. `epsilon` is the assay-scale four-construct contrast
(nonadditivity on the log scale); it is NOT molecular synergy and, for this source, not an isolated causal
interaction of two exact edits (0/1,517 strict nucleotide factorial families).
"""
from __future__ import annotations

from fractions import Fraction
from typing import Dict, List, Mapping, Optional, Sequence, Set, Tuple

STATES: Tuple[str, ...] = ("00", "10", "01", "11")
STATE_INDEX = {s: i for i, s in enumerate(STATES)}

# Contrast coefficient vectors over (y00, y10, y01, y11).
COEF: Dict[str, Tuple[int, int, int, int]] = {
    "epsilon": (1, -1, -1, 1),
    "contrast_10_vs_00": (-1, 1, 0, 0),
    "contrast_11_vs_01": (0, 0, -1, 1),
    "contrast_01_vs_00": (-1, 0, 1, 0),
    "contrast_11_vs_10": (0, -1, 0, 1),
}

TARGET_DEFINITIONS = {
    "logratio_four_construct_v1": "epsilon_t = y11_t - y10_t - y01_t + y00_t (log2 RNA/plasmid, benchmark_log_ratio_v1)",
    "logratio_activity_v1": "y_s,t on the benchmark log2 RNA/plasmid scale",
    "logratio_delta_epsilon_v1": "delta_epsilon_tu = epsilon_u - epsilon_t",
    "logratio_arm_contrasts_v1": "contrast_10_vs_00 = y10 - y00; contrast_11_vs_01 = y11 - y01",
    "controlled_rule_output_v1": "deterministic execution of the declared synthetic rule graph",
}


def contrast(name: str, y: Mapping[str, float]) -> float:
    c = COEF[name]
    return float(sum(ci * y[s] for ci, s in zip(c, STATES)))


def epsilon(y00: float, y10: float, y01: float, y11: float) -> float:
    return y11 - y10 - y01 + y00


def additive_y11(y00: float, y10: float, y01: float) -> float:
    """Log-additive (multiplicative-null) forecast of the double: a baseline assumption, not a law (spec 4.5)."""
    return y10 + y01 - y00


def implied_epsilon(y11_hat: float, y00: float, y10: float, y01: float) -> float:
    """Contrast implied by a primitive y11 forecast and the visible singles (B_missing authoritative rule)."""
    return y11_hat - y10 - y01 + y00


def delta_epsilon(eps_t: float, eps_u: float) -> float:
    return eps_u - eps_t


def classify_interval(lower: float, upper: float, delta: Optional[float]) -> str:
    """spec 4.4. delta=None (the default release: equivalence_margin_log2 null) disables classes."""
    if delta is None:
        raise ValueError("class labels are disabled: equivalence_margin_log2 is null (continuous-only release)")
    if lower > upper:
        raise ValueError("interval lower > upper")
    if lower > delta:
        return "positive"
    if upper < -delta:
        return "negative"
    if lower >= -delta and upper <= delta:
        return "equivalent_to_null"
    return "unresolved"


# ----------------------------------------------------------------------------------------- edit algebra

def diff_positions(a: str, b: str) -> List[int]:
    if len(a) != len(b):
        raise ValueError("diff_positions needs equal-length substitution-only sequences")
    return [i for i, (x, y) in enumerate(zip(a, b)) if x != y]


def runs(positions: Sequence[int]) -> List[Tuple[int, int]]:
    """Sorted positions -> maximal half-open runs [(start, end), ...]."""
    out: List[Tuple[int, int]] = []
    for p in sorted(positions):
        if out and p == out[-1][1]:
            out[-1] = (out[-1][0], p + 1)
        else:
            out.append((p, p + 1))
    return out


def span(positions: Sequence[int]) -> Optional[Tuple[int, int]]:
    """Half-open bounding span of changed positions (None when no change)."""
    if not positions:
        return None
    return (min(positions), max(positions) + 1)


def is_permutation(a: str, b: str) -> bool:
    return sorted(a) == sorted(b)


def factorial_audit(s00: str, s10: str, s01: str, s11: str) -> Tuple[str, List[str], Dict[str, List[int]]]:
    """Strict nucleotide-factorial audit (spec 4.3). Returns (status, failure reasons, diff sets).

    status: strict_nucleotide_factorial | motif_state_panel_only | incomplete | invalid_mapping."""
    seqs = (s00, s10, s01, s11)
    if any(s is None or s == "" for s in seqs):
        return "incomplete", ["missing_state"], {}
    if len({len(s) for s in seqs}) != 1:
        return "invalid_mapping", ["unequal_lengths_or_indels"], {}
    n = len(s00)
    d_a = set(diff_positions(s00, s10))
    d_b = set(diff_positions(s00, s01))
    d_ab = set(diff_positions(s00, s11))
    reasons: List[str] = []
    if not d_a:
        reasons.append("D_A_empty")
    if not d_b:
        reasons.append("D_B_empty")
    if d_a & d_b:
        reasons.append("D_A_D_B_overlap")
    if any(s11[i] != s10[i] for i in d_a):
        reasons.append("S11_differs_from_S10_on_D_A")
    if any(s11[i] != s01[i] for i in d_b):
        reasons.append("S11_differs_from_S01_on_D_B")
    if any(s11[i] != s00[i] for i in set(range(n)) - d_a - d_b):
        reasons.append("S11_changes_outside_D_A_union_D_B")
    diffs = {"D_A": sorted(d_a), "D_B": sorted(d_b), "D_AB": sorted(d_ab)}
    if not reasons:
        return "strict_nucleotide_factorial", [], diffs
    return "motif_state_panel_only", reasons, diffs


def window_cross_count(s00: str, s11: str, win_a: Tuple[int, int], win_b: Tuple[int, int]) -> int:
    """Bases of S11 inside the A window that came from the B window's S00 composition: a cheap indicator of the
    joint (union) shuffle. Returns the absolute composition change inside window A (0 = no cross-window move)."""
    from collections import Counter
    a0 = Counter(s00[win_a[0]:win_a[1]])
    a1 = Counter(s11[win_a[0]:win_a[1]])
    return sum(abs(a0[b] - a1[b]) for b in "ACGT") // 2


# ----------------------------------------------------------------------------------------- affine audit

def affine_reconstructable(rows: Sequence[Sequence[float]], target: Sequence[float]) -> bool:
    """Is `target` in the row span of `rows`? Exact rational elimination (spec 9.4).

    rows: visible affine features over primitive log activities (coefficients only; intercepts do not change
    span membership of the linear part). target: coefficient vector of the hidden quantity."""
    m = [[Fraction(x).limit_denominator(10**6) for x in r] for r in rows]
    t = [Fraction(x).limit_denominator(10**6) for x in target]
    return _rank(m + [t]) == _rank(m)


def _rank(mat: List[List[Fraction]]) -> int:
    a = [r[:] for r in mat if any(x != 0 for x in r)]
    if not a:
        return 0
    ncol = len(a[0])
    rank, row = 0, 0
    for col in range(ncol):
        piv = next((r for r in range(row, len(a)) if a[r][col] != 0), None)
        if piv is None:
            continue
        a[row], a[piv] = a[piv], a[row]
        for r in range(len(a)):
            if r != row and a[r][col] != 0:
                f = a[r][col] / a[row][col]
                a[r] = [x - f * y for x, y in zip(a[r], a[row])]
        row += 1
        rank += 1
        if row == len(a):
            break
    return rank


def unit(n: int, i: int) -> List[int]:
    v = [0] * n
    v[i] = 1
    return v


def b_missing_visible_rows(n_days_visible: int = 1) -> List[List[int]]:
    """Coefficient rows (over y00,y10,y01,y11 of one day) that a B_missing episode exposes."""
    return [unit(4, 0), unit(4, 1), unit(4, 2)]


def set_of(xs: Sequence[int]) -> Set[int]:
    return set(xs)
