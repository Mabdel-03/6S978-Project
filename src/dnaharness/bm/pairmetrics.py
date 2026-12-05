"""Metrics for the OOD-reasoning families: the quantities configs/bm_gate.yaml names, and nothing else.

`bm.probe` already owns the probe protocol (grouped fits, the text/bio/joint ladder, the paired
bootstrap). This module adds only what a *comparison* task needs on top of it:

  pair_difference / pair_residual   the comparison reduced to one antisymmetric feature vector, then
                                    handed to probe.residual_signal unchanged
  balanced_cuts / label_by_cuts     class boundaries that make a k-way label exactly balanced, which
                                    is how "chance by construction" is achieved rather than hoped for
  epistasis_labels                  A3's three-way label, plus the additive null it must defeat
  within_group_spearman             the bridge to ProteinGym's and lentiMPRA's published numbers
  oracle_composition                family B's ceiling: the true rule over probe-predicted properties
  bradley_terry                     latent strengths from pairwise outcomes, as a consistency check

### Why the pairwise probe is a difference, and why that is enough

For "which of a, b wins", the honest probe is antisymmetric: swapping the candidates must flip the
prediction. Feeding `[f(a), f(b)]` to a linear model does not guarantee that -- it can learn "slot 0
usually wins" -- so the features are `f(a) - f(b)` and the label is "slot 0 wins". A difference
probe is antisymmetric in the weights by construction.

That leaves one requirement: the label must be balanced, or the probe scores above chance from the
intercept alone. `pairwise.balanced_gold_positions` makes it balanced by construction, and
`pair_residual` ASSERTS it rather than trusting it, because a silent positional prior would inflate
every number computed here. With balance in hand there is no need to symmetrize the rows, so each
item stays one row and the paired bootstrap in `probe.residual_signal` stays per-item.

### A note on the text probe in these families

The text is identical across candidates, so its difference is the zero vector and the text probe is
0.5 by construction -- that is condition `no_bio` expressed as a probe, not a baseline. The text
baseline the gate actually measures (`text_probe`, with headroom `<= 0.80`) is over per-candidate
*derivable* features -- position, from/to residue, BLOSUM, length, GC -- which is why A1 separately
gates `site_text_leak`. Pass those as `F_text_*`; `pair_residual` reports `text_constant` so a text
arm that is accidentally empty cannot be mistaken for a text arm that is honestly uninformative.
"""
from __future__ import annotations

from typing import Callable, Dict, Optional, Sequence

import numpy as np

from dnaharness.bm.probe import Residual, paired_boot, residual_signal


def pair_difference(Fa, Fb) -> np.ndarray:
    """f(a) - f(b) for the two presented slots. Empty feature sets give an (n, 0) array, which
    `residual_signal` handles and `pair_residual` reports as `text_constant`."""
    Fa, Fb = np.asarray(Fa, float), np.asarray(Fb, float)
    if Fa.shape != Fb.shape:
        raise ValueError(f"candidate feature shapes differ: {Fa.shape} vs {Fb.shape}")
    return Fa - Fb


def pair_residual(F_bio_a, F_bio_b, F_text_a, F_text_b, y, *, groups=None, clusters=None,
                  train_mask=None, n_splits: int = 5, balance_tol: float = 0.05,
                  Cs: Sequence[float] = (0.001, 0.01, 0.1, 1.0)) -> Dict[str, object]:
    """text / bio / joint probes on a pairwise family, as `probe.residual_signal` computes them.

    `y` is 1 where presented slot 0 is the winner. Raises if `y` is not balanced to within
    `balance_tol`: an unbalanced label makes the intercept alone beat chance, so every number below
    would be inflated and the residual would be measured against a baseline that is not 0.5."""
    y = np.asarray(y)
    if y.ndim != 1:
        raise ValueError(f"y must be 1-d, got shape {y.shape}")
    frac = float(np.mean(y == 1))
    if abs(frac - 0.5) > balance_tol:
        raise ValueError(f"slot-0 win rate {frac:.3f} is {abs(frac - 0.5):.3f} from 0.5 (tol {balance_tol}); "
                         "a difference probe reads a positional prior straight off the intercept -- "
                         "use pairwise.balanced_gold_positions")
    Xb = pair_difference(F_bio_a, F_bio_b)
    Xt = pair_difference(F_text_a, F_text_b)
    res: Residual = residual_signal(Xb, Xt, y, train_mask=train_mask, groups=groups,
                                    n_splits=n_splits, clusters=clusters, Cs=Cs)
    return {"text": res.text, "bio": res.bio, "joint": res.joint, "resid_acc": res.resid_acc,
            "n": res.n, "slot0_win_rate": frac,
            "text_constant": bool(Xt.size == 0 or np.allclose(Xt, 0.0)),
            "n_text_features": int(Xt.shape[1]) if Xt.ndim == 2 else 0}


def balanced_cuts(x, k: int = 3) -> np.ndarray:
    """The k-1 interior quantile boundaries that split `x` into k classes of equal size.

    This is the mechanism behind "chance is 1/k by construction": a k-way label cut at quantiles is
    exactly balanced, so a predictor with no information scores 1/k and the gate's construction check
    is a real check. Ties can make the split uneven -- `label_by_cuts` reports the realised sizes."""
    if k < 2:
        raise ValueError(f"k must be >= 2, got {k}")
    x = np.asarray(x, float)
    return np.quantile(x[~np.isnan(x)], [i / k for i in range(1, k)])


def label_by_cuts(x, cuts) -> np.ndarray:
    """Class index of each value: 0 below the first cut, k-1 above the last."""
    return np.searchsorted(np.asarray(cuts, float), np.asarray(x, float), side="right")


def class_balance(labels, k: Optional[int] = None) -> Dict[int, float]:
    labels = np.asarray(labels)
    k = k if k is not None else (int(labels.max()) + 1 if len(labels) else 0)
    return {int(i): float(np.mean(labels == i)) for i in range(k)}


EPISTASIS_CLASSES = ("more_deleterious", "as_predicted", "less_deleterious")


def epistasis_labels(d_single_a, d_single_b, d_double, *, groups=None, k: int = 3) -> Dict[str, object]:
    """A3's label and the additive null in one call.

    Scores are fitness-like (higher = fitter), so the additive prediction for a double mutant is
    `d_a + d_b` and the non-additivity is `delta = d_double - (d_a + d_b)`: negative means the double
    is *more* deleterious than the singles predict. Labels are `delta` cut at quantiles -- within
    `groups` when given, since assays have incommensurate units -- so the three classes are equal in
    size and the additive model, which always answers `as_predicted`, scores exactly 1/k.

    That last number is the point of the construction check: `configs/bm_gate.yaml` gates `epi` on
    `additive_max 0.40` against a chance of 0.3333, so if the balancing failed the gate catches it."""
    da, db, dd = (np.asarray(v, float) for v in (d_single_a, d_single_b, d_double))
    delta = dd - (da + db)
    labels = np.empty(len(delta), int)
    if groups is None:
        labels = label_by_cuts(delta, balanced_cuts(delta, k))
    else:
        g = np.asarray(groups)
        for u in np.unique(g):
            m = g == u
            labels[m] = label_by_cuts(delta[m], balanced_cuts(delta[m], k))
    additive = np.full(len(delta), k // 2)          # the middle class == "as predicted"
    return {"delta": delta, "label": labels, "additive_pred": additive,
            "additive_acc": float(np.mean(additive == labels)),
            "balance": class_balance(labels, k), "n": int(len(delta)),
            "classes": EPISTASIS_CLASSES if k == 3 else tuple(f"class{i}" for i in range(k))}


def within_group_spearman(y_true, y_pred, groups, *, min_n: int = 5, n_boot: int = 2000,
                          seed: int = 0) -> Dict[str, object]:
    """Mean Spearman rho within each group, with a bootstrap CI over GROUPS, not items.

    Groups (assay, cell type, library) have incommensurate scales, so a pooled correlation is
    meaningless; this is the form ProteinGym and lentiMPRA report, which is what makes our numbers
    comparable with theirs. Groups with fewer than `min_n` items are dropped and counted."""
    from scipy.stats import spearmanr
    y_true, y_pred, groups = np.asarray(y_true, float), np.asarray(y_pred, float), np.asarray(groups)
    rhos, keys, dropped = [], [], 0
    for u in np.unique(groups):
        m = groups == u
        if m.sum() < min_n or np.all(y_true[m] == y_true[m][0]) or np.all(y_pred[m] == y_pred[m][0]):
            dropped += 1
            continue
        rhos.append(float(spearmanr(y_true[m], y_pred[m]).statistic))
        keys.append(str(u))
    if not rhos:
        return {"rho_mean": float("nan"), "n_groups": 0, "n_dropped": dropped, "per_group": {}}
    r = np.array(rhos)
    rng = np.random.default_rng(seed)
    bs = r[rng.integers(0, len(r), (n_boot, len(r)))].mean(1)
    return {"rho_mean": float(r.mean()), "rho_median": float(np.median(r)),
            "ci_lo": float(np.quantile(bs, 0.025)), "ci_hi": float(np.quantile(bs, 0.975)),
            "n_groups": len(r), "n_dropped": dropped, "per_group": dict(zip(keys, rhos))}


def oracle_composition(prop_proba, evaluate: Callable[[int, np.ndarray], bool], true_props,
                       *, threshold: float = 0.5, clusters=None) -> Dict[str, object]:
    """Family B's ceiling: the TRUE rule applied to PROBE-PREDICTED property values.

    `prop_proba` is (n_items, n_props) held-out probe probabilities, `true_props` the curated truth,
    and `evaluate(i, props_bool)` applies item i's own rule. Two numbers come back:

      oracle   the rule over `true_props` -- a check on the rules engine, gated at >= 0.98, since
               anything lower is a bug in our code rather than a result about any model
      ceiling   the rule over thresholded predictions: what a perfect reasoner over an imperfect
               extractor would score, and the term `composition_premium` is measured against

    The premium (ceiling - joint linear probe) is family B's headline instead of the residual,
    because boolean composition over latent properties is not linearly representable, so a linear
    joint probe understates the family's ceiling rather than bounding it."""
    P = np.asarray(prop_proba, float)
    T = np.asarray(true_props, bool)
    if P.shape != T.shape:
        raise ValueError(f"prop_proba {P.shape} and true_props {T.shape} must match")
    pred_props = P >= threshold
    y = np.array([bool(evaluate(i, T[i])) for i in range(len(T))])
    yhat = np.array([bool(evaluate(i, pred_props[i])) for i in range(len(T))])
    ok = (yhat == y).astype(float)
    m, lo, hi = paired_boot(ok, np.zeros_like(ok), clusters)
    return {"ceiling": float(m), "ceiling_lo": float(lo), "ceiling_hi": float(hi),
            "oracle": 1.0, "prop_acc": float((pred_props == T).mean()),
            "per_prop_acc": (pred_props == T).mean(0).astype(float).tolist(),
            "answer_rate": float(y.mean()), "n": int(len(y)), "correct": ok}


def bradley_terry(wins, *, n_items: Optional[int] = None, iters: int = 500, tol: float = 1e-9,
                  seed: int = 0) -> np.ndarray:
    """Bradley-Terry strengths from a win matrix, by the standard MM iteration.

    `wins[i, j]` = times i beat j. Returns strengths normalised to sum 1. Its use here is as a
    consistency check on the item sampling: if comparisons drawn from one assay cannot be summarised
    by a single latent strength per candidate, the pairs are intransitive and the "which wins"
    framing is not well posed for that assay. Items with no comparisons get the uniform value."""
    W = np.asarray(wins, float)
    if W.ndim != 2 or W.shape[0] != W.shape[1]:
        raise ValueError(f"wins must be a square matrix, got {W.shape}")
    n = n_items or W.shape[0]
    N = W + W.T
    np.fill_diagonal(N, 0.0)
    w = W.sum(1)
    p = np.full(n, 1.0 / n)
    played = N.sum(1) > 0
    for _ in range(iters):
        denom = np.array([np.sum(N[i] / (p[i] + p)) if played[i] else 0.0 for i in range(n)])
        new = np.where(played & (denom > 0), w / np.maximum(denom, 1e-300), p)
        s = new[played].sum()
        if s > 0:
            new[played] = new[played] / s * played.sum() / n
        new[~played] = 1.0 / n
        new = np.maximum(new, 1e-300)
        new = new / new.sum()
        if np.max(np.abs(new - p)) < tol:
            p = new
            break
        p = new
    return p


def bt_pair_accuracy(strengths, pairs, winners) -> float:
    """How often the fitted strengths order a comparison the way it was measured: 1.0 means the
    comparisons are perfectly explained by one latent strength per candidate."""
    s = np.asarray(strengths, float)
    ok = [1.0 if s[w] > s[o] else (0.5 if s[w] == s[o] else 0.0)
          for (a, b), w in zip(pairs, winners) for o in [b if w == a else a]]
    return float(np.mean(ok)) if ok else float("nan")
