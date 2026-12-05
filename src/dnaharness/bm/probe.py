"""Shared probe protocol for the bm survey: how much task signal a biological input carries, and how much of
it is NOT already in the text the model also receives.

BioMirage (Sec. 4.1, App. B.3) fits L2 logistic probes on standardized, mean-pooled foundation-model output
and compares with a text-only predictor. This repo's KEGG lesson (docs/STATUS.md "What the Evo2 probe signal
is") is that the right reference is the BEST text(+shallow-feature) predictor, and the quantity that matters is
the residual  joint(bio + text) - text  on the same held-out items. Every family reports, on its eval items:

  text    probe on text-derived features only (what the model could get without reading the bio input)
  bio     probe on the biological representation only
  joint   probe on [bio, text]
  resid   joint - text, paired bootstrap CI over items (or clusters)
  model   the reasoning model's own score on the same items (wt), and wt - shuf (its usage)

so  unused exploitable signal ~= joint - max(model, text)  when model usage (wt - shuf) is ~0.

Probes are fit on a TRAIN pool disjoint from the eval items (grouped split: same gene / family / donor never
on both sides) whenever a train pool exists; otherwise grouped K-fold out-of-fold predictions.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Sequence

import numpy as np


def _clf(C: float, multiclass: bool, max_iter: int = 2000):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    return make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=max_iter))


def fit_predict(Xtr, ytr, Xte, Cs: Sequence[float] = (0.001, 0.01, 0.1, 1.0), groups_tr=None, inner_folds: int = 3,
                seed: int = 0):
    """Fit an L2 logistic probe with C chosen by inner grouped CV on the train pool; return P(y|x) on Xte
    (n_te x n_classes) and the classes. Binary and multiclass both supported."""
    from sklearn.model_selection import GroupKFold, StratifiedKFold
    ytr = np.asarray(ytr)
    classes = np.unique(ytr)
    multiclass = len(classes) > 2
    if len(Cs) > 1:
        if groups_tr is not None and len(np.unique(groups_tr)) >= inner_folds:
            splits = list(GroupKFold(inner_folds).split(Xtr, ytr, groups_tr))
        else:
            splits = list(StratifiedKFold(inner_folds, shuffle=True, random_state=seed).split(Xtr, ytr))
        best, bestC = -np.inf, Cs[0]
        for C in Cs:
            s = []
            for a, b in splits:
                if len(np.unique(ytr[a])) < 2:
                    continue
                m = _clf(C, multiclass).fit(Xtr[a], ytr[a])
                p = m.predict_proba(Xtr[b])
                lab = m.classes_
                idx = {c: i for i, c in enumerate(lab)}
                s.append(np.mean([np.log(max(p[i, idx[y]], 1e-9)) if y in idx else np.log(1e-9)
                                  for i, y in enumerate(ytr[b])]))
            if s and np.mean(s) > best:
                best, bestC = np.mean(s), C
        C = bestC
    else:
        C = Cs[0]
    m = _clf(C, multiclass).fit(Xtr, ytr)
    return m.predict_proba(Xte), m.classes_, C


def oof_predict(X, y, groups, n_splits: int = 5, Cs=(0.001, 0.01, 0.1, 1.0), seed: int = 0):
    """Grouped K-fold out-of-fold probabilities (n x n_classes, columns = np.unique(y))."""
    from sklearn.model_selection import GroupKFold
    y = np.asarray(y)
    classes = np.unique(y)
    P = np.zeros((len(y), len(classes)))
    for tr, te in GroupKFold(n_splits).split(X, y, groups):
        p, cl, _ = fit_predict(X[tr], y[tr], X[te], Cs=Cs, groups_tr=np.asarray(groups)[tr], seed=seed)
        for j, c in enumerate(cl):
            P[te, np.searchsorted(classes, c)] = p[:, j]
    return P, classes


def metrics_from_proba(P, classes, y) -> Dict[str, float]:
    from sklearn.metrics import balanced_accuracy_score, roc_auc_score
    y = np.asarray(y)
    pred = classes[P.argmax(1)]
    out = {"acc": float((pred == y).mean()), "bal_acc": float(balanced_accuracy_score(y, pred))}
    if len(classes) == 2:
        try:
            out["auroc"] = float(roc_auc_score(y == classes[1], P[:, 1]))
        except ValueError:
            out["auroc"] = float("nan")
    return out


def paired_boot(a: np.ndarray, b: np.ndarray, clusters: Optional[np.ndarray] = None, n: int = 2000, seed: int = 0):
    """Mean of a-b with a (cluster) bootstrap 95% CI; a, b are per-item scores (e.g. 0/1 correctness)."""
    d = np.asarray(a, float) - np.asarray(b, float)
    r = np.random.default_rng(seed)
    if clusters is None:
        bs = d[r.integers(0, len(d), (n, len(d)))].mean(1)
    else:
        cl = np.asarray(clusters)
        u, inv = np.unique(cl, return_inverse=True)
        s = np.bincount(inv, weights=d)
        c = np.bincount(inv)
        draw = r.integers(0, len(u), (n, len(u)))
        bs = s[draw].sum(1) / c[draw].sum(1)
    return float(d.mean()), float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))


@dataclass
class Residual:
    text: Dict[str, float]
    bio: Dict[str, float]
    joint: Dict[str, float]
    resid_acc: tuple          # (mean, lo, hi) of joint - text per-item correctness
    n: int


def residual_signal(X_bio, X_text, y, train_mask=None, groups=None, n_splits: int = 5, clusters=None,
                    Cs=(0.001, 0.01, 0.1, 1.0)) -> Residual:
    """text / bio / joint probes on the same items. With train_mask: fit on train, score on ~train_mask.
    Without: grouped out-of-fold over all items."""
    y = np.asarray(y)
    feats = {"text": X_text, "bio": X_bio, "joint": np.hstack([X_bio, X_text])}
    res, correct = {}, {}
    for k, X in feats.items():
        X = np.asarray(X, float)
        if train_mask is not None:
            tm = np.asarray(train_mask, bool)
            P, cl, _ = fit_predict(X[tm], y[tm], X[~tm], Cs=Cs,
                                   groups_tr=None if groups is None else np.asarray(groups)[tm])
            yy = y[~tm]
        else:
            P, cl = oof_predict(X, y, groups, n_splits=n_splits, Cs=Cs)
            yy = y
        res[k] = metrics_from_proba(P, cl, yy)
        correct[k] = (cl[P.argmax(1)] == yy).astype(float)
    cls = None if clusters is None else (np.asarray(clusters)[~np.asarray(train_mask, bool)]
                                         if train_mask is not None else np.asarray(clusters))
    return Residual(res["text"], res["bio"], res["joint"], paired_boot(correct["joint"], correct["text"], cls),
                    int(len(correct["text"])))
