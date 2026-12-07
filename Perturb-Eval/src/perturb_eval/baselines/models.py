"""Non-LLM baselines for P03/P04/P07 (spec §12; plan "Baselines (CPU)"; A6). Outcome-trained, train-only.

Every baseline is fitted per (split profile, store context) on ``SupportView`` rows (TRAIN arms only; T-L04), and
records a ``FitManifest`` that ``support.preflight`` checks (T-L07). Predictions are a mean effect vector on the
fixed mapped universe (P04) plus 3-class probabilities (down, equivalent_mean, up) on query genes (P03).

Probability model (shared by every mean-type baseline): the true effect of gene g is taken as N(μ_g, s_g²), where
s_g² = (baseline dispersion)² + (median TRAIN measurement s.e. of g)²; then P(up) = P(Δ > ε), P(down) = P(Δ < −ε),
P(equivalent_mean) = the rest. Unresolved is not a predicted class (the scorer masks it).

* ``no_change``: μ = 0.
* ``gene_prior``: class frequencies of each gene over TRAIN arms (pointwise labels at c_ref), Laplace-smoothed; μ =
  TRAIN mean. Constant per gene, so its within-gene AUROC is 0.5 by construction (it is the pooled-metric floor).
* ``mean_shift``: μ = n/(n+k)·TRAIN mean (shrinkage k=5); dispersion = TRAIN sd across arms.
* ``knn``: similarity-weighted mean of the k most similar TRAIN arms, shrunk toward ``mean_shift``. Similarity:
  identical target set in another permitted context = 1; otherwise the Jaccard similarity of the targets' pinned
  knowledge terms (leaf Reactome pathways + leaf HGNC groups); compounds: same compound, 1/(1+|log10 dose ratio|).
* ``ridge``: dual ridge from target knowledge-term indicators (terms with >= 3 TRAIN targets) to Δ on the universe;
  λ chosen by closed-form leave-one-out error on TRAIN only (no dev, no test).
* ``additive``: Δ_A + Δ_B from TRAIN singles of the same context; a missing single falls back to ``mean_shift`` for
  that component and the row is flagged ``partial``.
* ``control_expression``: multinomial logistic on [1, log1p(m0), det0] of the control readout, fitted on TRAIN
  pointwise labels; μ = TRAIN mean Δ within the gene's control-expression decile. Perturbation-blind (A6).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import numpy as np

from .support import FitManifest, SupportView

CLASSES = ("down", "equivalent_mean", "up")
BASELINES = ("no_change", "gene_prior", "mean_shift", "knn", "ridge", "additive", "control_expression")


def _norm_cdf(x: np.ndarray) -> np.ndarray:
    from scipy.special import ndtr

    return ndtr(np.asarray(x, np.float64))


def normal_class_probs(mu: np.ndarray, s: np.ndarray, eps: float) -> np.ndarray:
    s = np.maximum(np.asarray(s, np.float64), 1e-6)
    p_down = _norm_cdf((-eps - mu) / s)
    p_up = 1.0 - _norm_cdf((eps - mu) / s)
    p_eq = np.clip(1.0 - p_down - p_up, 0.0, 1.0)
    p = np.stack([p_down, p_eq, p_up], axis=-1)
    p = np.clip(p, 1e-6, 1.0)
    return p / p.sum(axis=-1, keepdims=True)


def pointwise_labels(delta: np.ndarray, se: np.ndarray, c: float, eps: float, floor: float) -> np.ndarray:
    """0=down, 1=equivalent_mean, 2=up, -1=unresolved (interval Δ̂ ± c·max(se, floor))."""
    s = np.maximum(se, floor)
    lo, hi = delta - c * s, delta + c * s
    out = np.full(delta.shape, -1, np.int8)
    out[lo > eps] = 2
    out[hi < -eps] = 0
    out[(lo >= -eps) & (hi <= eps)] = 1
    return out


@dataclass
class Query:
    condition_id: str
    targets: tuple[str, ...]  # HGNC ids, or (compound_id,)
    modality: str
    dose_nM: float | None = None
    components: tuple[str, ...] = ()  # condition_ids of measured single components in the same context (P07)


@dataclass
class SupportArm:
    condition_id: str
    targets: tuple[str, ...]
    modality: str
    delta: np.ndarray
    context: str
    dose_nM: float | None = None


@dataclass
class FittedContext:
    """Everything every baseline needs for one (profile, context): train-only statistics and the manifests."""

    profile: str
    universe: list[str]
    eligible: np.ndarray
    m0: np.ndarray
    det0: np.ndarray
    mean: np.ndarray
    sd: np.ndarray
    n_train: int
    noise: np.ndarray  # median TRAIN s.e. per gene
    class_freq: np.ndarray  # (genes, 3)
    arms: list[SupportArm]
    singles: dict[str, np.ndarray]  # same-context TRAIN single arms by target HGNC id
    arm_delta: np.ndarray  # (n_arms, U) float32, NaN where the arm's context does not measure the gene
    arm_terms: Any  # scipy.sparse CSR (n_arms, n_vocab) of knowledge-term indicators
    term_index: dict[str, int]
    arm_term_size: np.ndarray
    by_target_set: dict[frozenset, list[int]]
    by_condition: dict[str, int]
    chem_arms: list[int]
    ce_coef: np.ndarray | None
    ce_bins: np.ndarray
    ce_bin_mean: np.ndarray
    ridge: dict[str, Any] | None
    manifests: list[FitManifest] = field(default_factory=list)
    eps: float = 0.10
    c_ref: float = 3.0


def _terms(knowledge, targets: Sequence[str]) -> set[str]:
    out: set[str] = set()
    for t in targets:
        out |= {f"R:{p}" for p in knowledge.gene_pathways.get(t, ())}
        out |= {f"G:{g}" for g in knowledge.gene_groups.get(t, ())}
    return out


def _fit_multinomial(X: np.ndarray, y: np.ndarray, iters: int = 200, l2: float = 1e-3) -> np.ndarray:
    """Plain full-batch softmax regression (Newton-free, deterministic gradient descent with a fixed schedule)."""
    k = 3
    W = np.zeros((X.shape[1], k))
    Y = np.eye(k)[y]
    lr = 0.5
    for _ in range(iters):
        Z = X @ W
        Z -= Z.max(axis=1, keepdims=True)
        P = np.exp(Z)
        P /= P.sum(axis=1, keepdims=True)
        W -= lr * (X.T @ (P - Y) / len(X) + l2 * W)
    return W


def _ce_features(m0: np.ndarray, det0: np.ndarray) -> np.ndarray:
    return np.stack([np.ones_like(m0), np.log1p(m0), det0], axis=1).astype(np.float64)


def fit_context(profile: str, own: SupportView, others: Sequence[SupportView], meta: Mapping[str, dict[str, Any]],
                knowledge, *, eps: float = 0.10, c_ref: float = 3.0, floor: float = 0.005, shrink_k: float = 5.0,
                ridge_lambdas: Sequence[float] = (1.0, 10.0, 100.0, 1000.0), max_ce_rows: int = 2_000_000,
                seed: int = 20261206) -> FittedContext:
    """``meta``: condition_id -> {targets, modality, dose_nM, context} for every arm in ``own`` and ``others``."""
    o = own.o
    U = len(o.hgnc_ids)
    elig = (o.m0 >= 0.10) & (o.det0 >= 0.10)
    D = own.delta_matrix().astype(np.float64)
    S = own.se_matrix().astype(np.float64)
    pooled = False
    if len(D) == 0:  # e.g. G04 held-out context: pool other contexts' TRAIN arms per HGNC gene
        pooled = True
        num, den, sq = np.zeros(U), np.zeros(U), np.zeros(U)
        noise_l = []
        for v in others:
            Dv = v.delta_matrix().astype(np.float64)
            if not len(Dv):
                continue
            idx = np.array([v.o.pos.get(h, -1) for h in o.hgnc_ids])
            ok = idx >= 0
            num[ok] += Dv[:, idx[ok]].sum(0)
            sq[ok] += (Dv[:, idx[ok]] ** 2).sum(0)
            den[ok] += len(Dv)
            Sv = v.se_matrix().astype(np.float64)
            nz = np.full(U, np.nan)
            nz[ok] = np.median(Sv[:, idx[ok]], axis=0)
            noise_l.append(nz)
        mean = np.where(den > 0, num / np.maximum(den, 1), 0.0)
        var = np.where(den > 1, sq / np.maximum(den, 1) - mean ** 2, 0.0)
        sd = np.sqrt(np.maximum(var, 0.0))
        n_train = int(sum(len(v.rows) for v in others))
        noise = np.nanmedian(np.stack(noise_l), axis=0) if noise_l else np.full(U, floor)
        noise = np.where(np.isfinite(noise), noise, floor)
        freq = np.tile(np.array([0.1, 0.8, 0.1]), (U, 1))
        lab_rows = None
    else:
        n_train = len(D)
        mean = D.mean(0)
        sd = D.std(0, ddof=1) if len(D) > 1 else np.zeros(U)
        noise = np.median(np.maximum(S, floor), axis=0)
        lab = pointwise_labels(D, S, c_ref, eps, floor)
        freq = np.stack([(lab == k).sum(0) for k in range(3)], axis=1).astype(np.float64) + 1.0
        freq /= freq.sum(axis=1, keepdims=True)
        lab_rows = lab
    shrunk = (n_train / (n_train + shrink_k)) * mean
    # control-expression-only (A6)
    m0, det0 = o.m0.astype(np.float64), o.det0.astype(np.float64)
    q = np.quantile(m0[elig], np.linspace(0, 1, 11)[1:-1]) if elig.any() else np.zeros(9)
    bins = np.digitize(m0, q)
    bin_mean = np.array([mean[(bins == b) & elig].mean() if ((bins == b) & elig).any() else 0.0 for b in range(10)])
    ce_coef = None
    if lab_rows is not None:
        rr, gg = np.nonzero((lab_rows >= 0) & elig[None, :])
        if len(rr) > max_ce_rows:
            pick = np.random.Generator(np.random.Philox(seed)).choice(len(rr), max_ce_rows, replace=False)
            rr, gg = rr[np.sort(pick)], gg[np.sort(pick)]
        if len(rr) and len(np.unique(lab_rows[rr, gg])) > 1:
            Xc = _ce_features(m0[gg], det0[gg])
            mu_x, sd_x = Xc[:, 1:].mean(0), Xc[:, 1:].std(0) + 1e-9
            Xc[:, 1:] = (Xc[:, 1:] - mu_x) / sd_x
            ce_coef = np.concatenate([_fit_multinomial(Xc, lab_rows[rr, gg].astype(int)).ravel(), mu_x, sd_x])
    # support arms for kNN / additive
    arms: list[SupportArm] = []
    singles: dict[str, np.ndarray] = {}
    for v, same in [(own, True)] + [(w, False) for w in others]:
        idx = None if same else np.array([v.o.pos.get(h, -1) for h in o.hgnc_ids])
        for cid in v.condition_ids:
            m = meta[cid]
            d = v.delta(cid).astype(np.float64)
            if idx is not None:
                d = np.where(idx >= 0, d[np.maximum(idx, 0)], np.nan)
            arms.append(SupportArm(cid, tuple(m["targets"]), m["modality"], d, m["context"], m.get("dose_nM")))
            if same and len(m["targets"]) == 1 and m["modality"] != "chemical":
                singles[m["targets"][0]] = d
    from scipy import sparse

    term_index: dict[str, int] = {}
    ti, tj = [], []
    for i, a in enumerate(arms):
        if a.modality == "chemical" or knowledge is None:
            continue
        for t in _terms(knowledge, a.targets):
            ti.append(i)
            tj.append(term_index.setdefault(t, len(term_index)))
    arm_terms = sparse.csr_matrix((np.ones(len(ti), np.float32), (ti, tj)), shape=(len(arms), max(len(term_index), 1)))
    arm_delta = np.stack([a.delta for a in arms]).astype(np.float32) if arms else np.zeros((0, U), np.float32)
    by_set: dict[frozenset, list[int]] = {}
    by_cid: dict[str, int] = {}
    chem: list[int] = []
    for i, a in enumerate(arms):
        by_cid.setdefault(a.condition_id, i)
        if a.modality == "chemical":
            chem.append(i)
        else:
            by_set.setdefault(frozenset(a.targets), []).append(i)
    for a in arms:
        a.delta = None  # kept once, in arm_delta
    # ridge on same-context TRAIN arms (genetic only)
    ridge = None
    gen = [(cid, meta[cid]) for cid in own.condition_ids if meta[cid]["modality"] != "chemical"]
    if len(gen) >= 20 and knowledge is not None:
        tsets = [_terms(knowledge, m["targets"]) for _, m in gen]
        counts: dict[str, int] = {}
        for ts in tsets:
            for t in ts:
                counts[t] = counts.get(t, 0) + 1
        vocab = sorted(t for t, c in counts.items() if c >= 3)
        if vocab:
            col = {t: i for i, t in enumerate(vocab)}
            X = np.zeros((len(gen), len(vocab)))
            for i, ts in enumerate(tsets):
                for t in ts:
                    if t in col:
                        X[i, col[t]] = 1.0
            Y = np.stack([own.delta(cid) for cid, _ in gen]).astype(np.float64)
            Yc = Y - Y.mean(0)
            # primal ridge via eigh(XᵀX): hat diag h_i = Σ_k (XQ)_ik² / (s_k + λ); λ by closed-form LOO on TRAIN
            # arms over a fixed, outcome-blind subset of eligible genes (every 16th eligible universe position)
            s_eig, Q = np.linalg.eigh(X.T @ X)
            XQ = X @ Q
            sel = np.flatnonzero(elig)[::16] if elig.any() else np.arange(min(U, 512))
            QtXtY_sel = XQ.T @ Yc[:, sel]
            best = None
            for lam in ridge_lambdas:
                fitted = XQ @ (QtXtY_sel / (s_eig + lam)[:, None])
                h = (XQ ** 2 / (s_eig + lam)).sum(1)
                res = (Yc[:, sel] - fitted) / np.maximum(1.0 - h, 1e-6)[:, None]
                loo = float(np.mean(res ** 2))
                if best is None or loo < best[0]:
                    best = (loo, lam)
            lam = best[1]
            B = Q @ ((XQ.T @ Yc) / (s_eig + lam)[:, None])  # (terms, U)
            ridge = {"vocab": col, "B": B, "intercept": Y.mean(0), "lambda": lam, "loo_mse": best[0],
                     "n": len(gen), "n_terms": len(vocab)}
    fc = FittedContext(profile, list(o.hgnc_ids), elig, m0, det0, shrunk, sd, n_train, noise, freq, arms, singles,
                       arm_delta, arm_terms, term_index, np.asarray(arm_terms.sum(axis=1)).ravel(), by_set, by_cid,
                       chem, ce_coef, q, bin_mean, ridge, eps=eps, c_ref=c_ref)
    fc.manifests = [own.manifest("baselines:same_context", pooled_other_contexts=pooled)] + [
        w.manifest("baselines:other_context") for w in others if len(w.rows)]
    return fc


def neighbour_similarity(fc: FittedContext, q: Query, knowledge) -> np.ndarray:
    """Similarity of the query to every TRAIN support arm (0 = not a neighbour)."""
    n = len(fc.arms)
    sim = np.zeros(n)
    if q.modality == "chemical":
        for i in fc.chem_arms:
            a = fc.arms[i]
            if a.targets == q.targets:
                sim[i] = (1.0 / (1.0 + abs(math.log10(q.dose_nM / a.dose_nM)))) if (q.dose_nM and a.dose_nM) else 0.5
    else:
        qterms = _terms(knowledge, q.targets) if knowledge is not None else set()
        qt = [fc.term_index[t] for t in qterms if t in fc.term_index]
        if qt and n:
            x = np.zeros(fc.arm_terms.shape[1], np.float32)
            x[qt] = 1.0
            inter = fc.arm_terms @ x
            union = fc.arm_term_size + len(qterms) - inter
            sim = np.where(union > 0, inter / np.maximum(union, 1e-12), 0.0)
        for i in fc.by_target_set.get(frozenset(q.targets), ()):
            sim[i] = 1.0
    i = fc.by_condition.get(q.condition_id)
    if i is not None:  # a query never supports itself
        sim[i] = 0.0
    return sim


def predict(fc: FittedContext, q: Query, knowledge, k: int = 20) -> dict[str, dict[str, Any]]:
    """{baseline: {delta: (U,), sd: (U,), status, flags}} for one query parent (never its own outcome)."""
    U = len(fc.universe)
    out: dict[str, dict[str, Any]] = {}
    out["no_change"] = {"delta": np.zeros(U), "sd": fc.noise, "status": "ok"}
    out["gene_prior"] = {"delta": fc.mean, "sd": np.sqrt(fc.sd ** 2 + fc.noise ** 2), "probs": fc.class_freq,
                         "status": "ok"}
    out["mean_shift"] = {"delta": fc.mean, "sd": np.sqrt(fc.sd ** 2 + fc.noise ** 2), "status": "ok"}
    # kNN
    qterms = _terms(knowledge, q.targets) if (knowledge is not None and q.modality != "chemical") else set()
    sim = neighbour_similarity(fc, q, knowledge)
    order = [i for i in np.lexsort((np.array([a.condition_id for a in fc.arms]), -sim)) if sim[i] > 0][:k] if len(sim) else []
    if order:
        W = sim[order]
        M = fc.arm_delta[order].astype(np.float64)
        valid = np.isfinite(M)
        Wm = np.where(valid, W[:, None], 0.0)
        M0 = np.where(valid, M, 0.0)
        wsum = Wm.sum(0)
        mu_nb = np.where(wsum > 0, (M0 * Wm).sum(0) / np.maximum(wsum, 1e-12), fc.mean)
        lam = wsum / (wsum + 1.0)
        mu = lam * mu_nb + (1 - lam) * fc.mean
        disp2 = np.where(wsum > 0, (Wm * (M0 - mu_nb) ** 2).sum(0) / np.maximum(wsum, 1e-12), fc.sd ** 2)
        out["knn"] = {"delta": mu, "sd": np.sqrt(disp2 + fc.noise ** 2), "status": "ok",
                      "flags": {"n_neighbours": len(order), "max_sim": float(W.max())}}
    else:
        out["knn"] = {"delta": fc.mean, "sd": np.sqrt(fc.sd ** 2 + fc.noise ** 2), "status": "ok",
                      "flags": {"n_neighbours": 0, "fallback": "mean_shift"}}
    # ridge
    if fc.ridge is not None and q.modality != "chemical":
        x = np.zeros(len(fc.ridge["vocab"]))
        for t in qterms:
            if t in fc.ridge["vocab"]:
                x[fc.ridge["vocab"][t]] = 1.0
        mu = fc.ridge["intercept"] + x @ fc.ridge["B"]
        out["ridge"] = {"delta": mu, "sd": np.sqrt(fc.sd ** 2 + fc.noise ** 2), "status": "ok",
                        "flags": {"n_active_terms": int(x.sum()), "lambda": fc.ridge["lambda"]}}
    else:
        out["ridge"] = {"status": "unsupported", "reason": "no same-context genetic TRAIN arms" if fc.ridge is None
                        else "chemical queries have no knowledge-term features"}
    # additive (combinations only)
    if len(q.targets) >= 2 and q.modality != "chemical":
        comps, partial = [], False
        for t in q.targets:
            if t in fc.singles:
                comps.append(fc.singles[t])
            else:
                comps.append(fc.mean)
                partial = True
        out["additive"] = {"delta": np.sum(comps, axis=0), "sd": np.sqrt(fc.sd ** 2 + fc.noise ** 2) * math.sqrt(len(comps)),
                           "status": "ok", "flags": {"partial": partial}}
    else:
        out["additive"] = {"status": "not_applicable", "reason": "single perturbation"}
    # control-expression-only
    mu_ce = fc.ce_bin_mean[np.digitize(fc.m0, fc.ce_bins)]
    if fc.ce_coef is not None:
        W = fc.ce_coef[:9].reshape(3, 3)
        mu_x, sd_x = fc.ce_coef[9:11], fc.ce_coef[11:13]
        X = _ce_features(fc.m0, fc.det0)
        X[:, 1:] = (X[:, 1:] - mu_x) / sd_x
        Z = X @ W
        Z -= Z.max(axis=1, keepdims=True)
        P = np.exp(Z)
        P /= P.sum(axis=1, keepdims=True)
        out["control_expression"] = {"delta": mu_ce, "sd": np.sqrt(fc.sd ** 2 + fc.noise ** 2), "probs": P, "status": "ok"}
    else:
        out["control_expression"] = {"delta": mu_ce, "sd": np.sqrt(fc.sd ** 2 + fc.noise ** 2), "status": "ok"}
    return out


def class_probs(rec: dict[str, Any], idx: Sequence[int], eps: float) -> np.ndarray:
    """(len(idx), 3) probabilities over CLASSES for the given universe positions."""
    idx = np.asarray(idx, dtype=np.int64)
    if "probs" in rec:
        return np.asarray(rec["probs"])[idx]
    return normal_class_probs(np.asarray(rec["delta"])[idx], np.asarray(rec["sd"])[idx], eps)
