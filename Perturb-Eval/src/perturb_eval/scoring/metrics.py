"""Deterministic metrics, stdlib + numpy only (vendored into the verifier image; shared with host aggregation).

Spec §13; plan B6. ``auc_per_gene`` reimplements the PerturbQA evaluator (``perturbqa/eval.py@df2fe3a``):
group by readout gene (``key[1]``) in first-appearance order, skip groups with a single class, ROC-AUC per group,
mean over groups. ROC-AUC is the Mann-Whitney statistic with midranks for ties, which equals sklearn's
``roc_auc_score`` (trapezoidal ROC) exactly. A parity fixture against the upstream function is in the tests.

Missing-prediction policy (B6): a missing probability counts as 0.5 for AUROC and as incorrect for accuracy;
both are applied by the caller through ``fill_missing`` so the count of filled items is always reported.

``rouge1_recall_perturbqa`` reimplements the I01 compatibility metric ``perturbqa/eval.py@df2fe3a:rouge1_recall``,
which calls ``torchmetrics.text.rouge.ROUGEScore()`` with its defaults (torchmetrics 1.7.1
``functional/text/rouge.py``): lower-case, every run of characters outside ``[a-z0-9]`` becomes one space, split on
whitespace, drop empty tokens, no stemmer; recall = clipped unigram hits / target unigram count, 0 when either side
has no token; returned as a float32 tensor (reproduced by rounding to float32). A parity fixture computed with
torchmetrics itself is in the tests. PerturbQA's second GSE metric (BERTScore with biobert) needs model weights and a
GPU and is not computed in the verifier.
"""

from __future__ import annotations

import math
import re
from collections import Counter, OrderedDict
from typing import Any, Iterable, Sequence

import numpy as np


def midranks(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    order = np.argsort(x, kind="mergesort")
    xs = x[order]
    ranks = np.empty(len(x), dtype=np.float64)
    i = 0
    n = len(x)
    while i < n:
        j = i
        while j + 1 < n and xs[j + 1] == xs[i]:
            j += 1
        ranks[order[i:j + 1]] = 0.5 * (i + j) + 1.0
        i = j + 1
    return ranks


def auroc(y: Sequence[int], s: Sequence[float]) -> float:
    """Binary ROC-AUC (Mann-Whitney U / (n1 n0)) with midranks; NaN if one class is absent."""
    y = np.asarray(y).astype(bool)
    s = np.asarray(s, dtype=np.float64)
    n1, n0 = int(y.sum()), int((~y).sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = midranks(s)
    return float((r[y].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def auc_per_gene(keys: Sequence[tuple[str, str]], pred: Sequence[float], true: Sequence[int],
                 reduce: bool = True) -> float | list[float]:
    groups: "OrderedDict[str, list[int]]" = OrderedDict()
    for i, k in enumerate(keys):
        groups.setdefault(k[1], []).append(i)
    p = np.asarray(pred, dtype=np.float64)
    t = np.asarray(true)
    out = []
    for idx in groups.values():
        ts = t[idx]
        if ts.sum() == 0 or ts.sum() == len(ts):
            continue
        out.append(auroc(ts, p[idx]))
    if reduce:
        return float(np.mean(out)) if out else float("nan")
    return out


def fill_missing(pred: Iterable[float | None], fill: float = 0.5) -> tuple[list[float], int]:
    out, n = [], 0
    for v in pred:
        if v is None or (isinstance(v, float) and math.isnan(v)):
            out.append(fill)
            n += 1
        else:
            out.append(float(v))
    return out, n


def accuracy(pred_labels: Sequence[Any], true: Sequence[Any]) -> float:
    """Missing (None) predictions are incorrect."""
    if not true:
        return float("nan")
    return float(sum(p is not None and p == t for p, t in zip(pred_labels, true)) / len(true))


def balanced_accuracy(pred_labels: Sequence[Any], true: Sequence[Any], classes: Sequence[Any]) -> float:
    rec = []
    for c in classes:
        idx = [i for i, t in enumerate(true) if t == c]
        if idx:
            rec.append(sum(pred_labels[i] == c for i in idx) / len(idx))
    return float(np.mean(rec)) if rec else float("nan")


def macro_f1(pred_labels: Sequence[Any], true: Sequence[Any], classes: Sequence[Any]) -> float:
    f1s = []
    for c in classes:
        tp = sum(p == c and t == c for p, t in zip(pred_labels, true))
        fp = sum(p == c and t != c for p, t in zip(pred_labels, true))
        fn = sum(p != c and t == c for p, t in zip(pred_labels, true))
        if tp + fp + fn == 0:
            continue
        f1s.append(2 * tp / (2 * tp + fp + fn))
    return float(np.mean(f1s)) if f1s else float("nan")


def brier_multiclass(probs: np.ndarray, true_idx: Sequence[int]) -> float:
    probs = np.asarray(probs, dtype=np.float64)
    onehot = np.zeros_like(probs)
    onehot[np.arange(len(true_idx)), np.asarray(true_idx)] = 1.0
    return float(np.mean(np.sum((probs - onehot) ** 2, axis=1)))


def log_loss(probs: np.ndarray, true_idx: Sequence[int], eps: float = 1e-12) -> float:
    probs = np.clip(np.asarray(probs, dtype=np.float64), eps, 1.0)
    return float(-np.mean(np.log(probs[np.arange(len(true_idx)), np.asarray(true_idx)])))


def within_gene_ovr_auroc(keys: Sequence[tuple[str, str]], probs: np.ndarray, true_idx: Sequence[int],
                          n_classes: int) -> dict[str, Any]:
    """P03: per readout gene, one-vs-rest AUROC for each class present with both outcomes; macro over genes."""
    probs = np.asarray(probs, dtype=np.float64)
    t = np.asarray(true_idx)
    per_class: dict[int, list[float]] = {c: [] for c in range(n_classes)}
    groups: "OrderedDict[str, list[int]]" = OrderedDict()
    for i, k in enumerate(keys):
        groups.setdefault(k[1], []).append(i)
    for idx in groups.values():
        for c in range(n_classes):
            y = (t[idx] == c).astype(int)
            if 0 < y.sum() < len(y):
                per_class[c].append(auroc(y, probs[idx, c]))
    macro = [float(np.mean(v)) for v in per_class.values() if v]
    return {"per_class": {c: (float(np.mean(v)) if v else None) for c, v in per_class.items()},
            "n_genes_per_class": {c: len(v) for c, v in per_class.items()},
            "macro": float(np.mean(macro)) if macro else float("nan")}


def class_distribution(labels: Sequence[Any]) -> dict[str, int]:
    """Reported beside every accuracy (verdict-collapse lesson)."""
    out: dict[str, int] = {}
    for v in labels:
        out[str(v)] = out.get(str(v), 0) + 1
    return dict(sorted(out.items()))


def per_class_prf(pred_labels: Sequence[Any], true: Sequence[Any], classes: Sequence[Any]) -> dict[str, dict]:
    """Per-class precision/recall/F1 (zero-division -> 0.0) and support; None predictions count as misses."""
    out: dict[str, dict] = {}
    for c in classes:
        tp = sum(p == c and t == c for p, t in zip(pred_labels, true))
        fp = sum(p == c and t != c for p, t in zip(pred_labels, true))
        fn = sum(p != c and t == c for p, t in zip(pred_labels, true))
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 0.0
        out[str(c)] = {"precision": prec, "recall": rec, "f1": f1, "support": tp + fn, "n_predicted": tp + fp}
    return out


_ROUGE_NON_ALNUM = re.compile(r"[^a-z0-9]+")


def rouge_tokens(text: str) -> list[str]:
    """torchmetrics ROUGEScore default normalizer + tokenizer (no stemmer)."""
    return [t for t in re.split(r"\s+", _ROUGE_NON_ALNUM.sub(" ", text.lower())) if t]


def rouge1_recall_perturbqa(pred: str, true: str) -> float:
    """PerturbQA I01 compatibility metric (``rouge1_recall`` @df2fe3a), float32-rounded like the upstream tensor."""
    p, t = rouge_tokens(pred), rouge_tokens(true)
    if not p or not t:
        return 0.0
    cp, ct = Counter(p), Counter(t)
    hits = sum(min(cp[w], ct[w]) for w in cp)
    return float(np.float32(hits / len(t)))


# M04 reference-path overlap DIAGNOSTIC (spec §M01/§M04: graph overlap is a reference-match diagnostic, never
# experimental causal truth). Relation signs: PertReasonQA vocabulary @73ee605 vs the benchmark ClaimRelation enum;
# unsigned relations ("regulates", "binds", ...) never count as sign agreement or disagreement.
PERTREASON_RELATION_SIGN = {"activates": 1, "activates (AGONIST)": 1, "increases the amount of": 1, "inhibits": -1,
                            "blocks": -1, "decreases the amount of": -1}
CLAIM_RELATION_SIGN = {"activates": 1, "positively_regulates": 1, "inhibits": -1, "negatively_regulates": -1}


def reference_path_overlap(claims: Sequence[tuple[str, str, str]], reference: Sequence[Sequence[str]],
                           entities: Sequence[str]) -> dict[str, Any]:
    """Claims (subject, relation, object) vs reference triplets; entity names compared case-insensitively."""
    def norm(x: str) -> str:
        return x.strip().upper()

    ref: dict[tuple[str, str], set[int]] = {}
    for a, r, b in reference:
        ref.setdefault((norm(a), norm(b)), set()).add(PERTREASON_RELATION_SIGN.get(r, 0))
    ent = {norm(e) for e in entities}
    n = len(claims)
    pairs = [(norm(s), norm(o)) for s, _, o in claims]
    hits = sum(p in ref for p in pairs)
    comparable = [(CLAIM_RELATION_SIGN[r], p) for (s, r, o), p in zip(claims, pairs)
                  if CLAIM_RELATION_SIGN.get(r) and p in ref and ref[p] - {0}]
    agree = sum(sg in ref[p] for sg, p in comparable)
    return {"n_claims": n, "pair_precision": hits / n if n else None,
            "ref_pair_recall": len(set(pairs) & set(ref)) / len(ref) if ref else None,
            "n_sign_comparable": len(comparable), "sign_agreement": agree / len(comparable) if comparable else None,
            "n_claims_outside_entity_set": sum(s not in ent or o not in ent for s, o in pairs)}
