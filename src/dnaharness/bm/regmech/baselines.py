"""Step-0 signal gate G9 (spec 19.2; plan Phase C). TRAIN and DEV only. The eval split is sealed: eval rows are
dropped at load, and `_sealed` asserts on every fit/predict call.

    sbatch --export=ALL,MOD=dnaharness.bm.regmech.baselines,ARGS="all" slurm/bm/bm_cpu_py.sbatch   # envs/bm-brp
    -> $R/bm/regmech/step0/{g9.json, preds_dev.parquet, preds_oof.parquet, features/*.npz}
       results/regmech/step0/{g9.json, summary.md}

The quantity is the B_missing primitive. Given visible y00/y10/y01 at day d, predict y11. The loss is
min(|y11_hat - y11| / c, 1), which equals min(|eps_hat - eps| / c, 1) because the visible singles are given.
Losses are averaged item -> family -> component, and components are weighted equally (plan E4).

Baselines (plan C4):

| ID | Model | DNA |
|---|---|---|
| B0 | per-day train median epsilon | no |
| B1 | additive (epsilon = 0) | no |
| B2 | shrunken (label, day) means | no |
| B3 | per-day isotonic global epistasis, y11 ~ iso(y10 + y01 - y00) | no |
| B4a | HGB on visible values, day and labels (plan-literal) | no |
| B4 | B4a + window positions and spacing: exactly what annotations_only shows, so it is H1's comparator (decision D-G9-B4) | no |
| B5 | B4 + sequence-derived edit features (edit counts, cross-window moves, GC, window GC) | yes |
| B6 | ridge on the composed canonical 4/5-mer difference phi(11) - phi(10) - phi(01) + phi(00), plus the B4 numerics | yes |
| B7 | ridge on the composed JASPAR hit-count difference (p < 1e-4 scan), plus the B4 numerics | yes |
| B8 | ridge on composed Evo2-1B official-path embeddings (mean, last token, edit-window mean), plus the B4 numerics | yes |
| B9 | per-construct activity ridge (k-mers + Evo2 mean) per day, composed exactly into epsilon | yes |
| B10 | non-negative stack of B4..B9 on inner grouped OOF predictions: the strong baseline with DNA | yes |

Gate (plan C5/C6, registered in configs/regmech/gates.yaml):
  * ISV = L(best without DNA) - L(B10), with a paired equal-weight component bootstrap (10k);
  * premium_ceiling = L(best without DNA) - L_oracle, where L_oracle = E[min(|N(0, se^2)|, c)] / c;
  * delta = 0.05 log2 practical effect = 0.05 / c in loss units.
"""
from __future__ import annotations

import hashlib
import json
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from dnaharness import config

REPO = Path(__file__).resolve().parents[4]
BUILD_ID = "kim2021_v1_9708bbe971"
STATES = ("00", "10", "01", "11")
DAYS = (0, 3, 6)
N_BOOT = 10_000
BOOT_SEED = 1729
OOF_SEEDS = (1729, 1730, 1731)
N_FOLDS = 5
DELTA_LOG2 = 0.05


def root() -> Path:
    return Path(config.path("root")) / "bm" / "regmech"


def step0_dir() -> Path:
    p = root() / "step0"
    p.mkdir(parents=True, exist_ok=True)
    return p


# ------------------------------------------------------------------------------------------------ data

@dataclass
class Step0Data:
    items: pd.DataFrame            # one row per eligible (family, day), train + dev only
    fam: pd.DataFrame              # curated families (train + dev only), indexed by family_id
    cons: pd.DataFrame             # per-construct per-day activity for pair-state constructs of train/dev families
    c: float
    report: dict


_EVAL_UNSEALED = False          # set only inside eval_predictions(), after the eval release is frozen


def _sealed(df: pd.DataFrame, role: str = "train") -> None:
    """Eval rows may never be fit on; they may be PREDICTED only after the eval release is frozen (H3 baselines)."""
    if "split" in df and (df["split"] == "eval").any():
        if role == "test" and _EVAL_UNSEALED:
            return
        raise AssertionError("eval split is sealed during step 0")


def load(build_id: str = BUILD_ID, include_eval: bool = False) -> Step0Data:
    if include_eval and not _EVAL_UNSEALED:
        raise AssertionError("eval rows load only inside eval_predictions() (frozen eval release)")
    mdir = root() / "measure" / build_id
    fd = pd.read_parquet(mdir / "family_day.parquet")
    rep = json.loads((mdir / "measure_report.json").read_text())
    splits = ["train", "dev", "eval"] if include_eval else ["train", "dev"]
    items = fd[fd["eligible_main"].astype(bool) & fd["split"].isin(splits)].copy()
    items = items[np.isfinite(items[["y00", "y10", "y01", "y11", "epsilon"]]).all(axis=1)]
    items["day"] = items["day"].astype(int)
    items = items.reset_index(drop=True)
    fam = pd.read_parquet(root() / "curated" / build_id / "families.parquet").set_index("family_id", drop=False)
    fam = fam.loc[sorted(set(items["family_id"]))]
    cd = pd.read_parquet(mdir / "construct_day.parquet")
    long = []
    for s in STATES:
        long.append(pd.DataFrame({"family_id": fam["family_id"].values, "state": s,
                                  "construct_id": fam[f"construct_{s}"].values}))
    long = pd.concat(long, ignore_index=True)
    cons = long.merge(cd[["construct_id", "day", "y", "se_rep"]], on="construct_id", how="inner")
    cons = cons.merge(items[["family_id", "split", "component_id"]].drop_duplicates("family_id"), on="family_id")
    cons = cons[np.isfinite(cons["y"])].reset_index(drop=True)
    _sealed(items, "test" if include_eval else "train")
    _sealed(cons, "test" if include_eval else "train")
    return Step0Data(items=items, fam=fam, cons=cons, c=float(rep["bounded_loss"]["c"]), report=rep)


# -------------------------------------------------------------------------------------------- features

_CAT = None


def _codes(items: pd.DataFrame, fam: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
    global _CAT
    if _CAT is None:
        names = sorted(set(fam["motif_a"]) | set(fam["motif_b"]))
        _CAT = {n: i for i, n in enumerate(names)}
    f = fam.loc[items["family_id"]]
    return f["motif_a"].map(_CAT).to_numpy(), f["motif_b"].map(_CAT).to_numpy()


def x_values(items: pd.DataFrame) -> pd.DataFrame:
    X = pd.DataFrame({"y00": items["y00"], "y10": items["y10"], "y01": items["y01"]})
    X["add"] = X["y10"] + X["y01"] - X["y00"]
    X["c10"] = X["y10"] - X["y00"]
    X["c01"] = X["y01"] - X["y00"]
    for d in DAYS:
        X[f"day{d}"] = (items["day"].to_numpy() == d).astype(float)
    return X.reset_index(drop=True)


def x_windows(items: pd.DataFrame, fam: pd.DataFrame) -> pd.DataFrame:
    """Design annotations visible in annotations_only: window coordinates, positions, spacing, order."""
    f = fam.loc[items["family_id"]].reset_index(drop=True)
    return pd.DataFrame({"pos_a": f["pos_a"], "pos_b": f["pos_b"], "spacing": f["spacing"].abs(),
                         "a_first": (f["pos_a"] < f["pos_b"]).astype(float),
                         "win_a_start": f["win_a_start"], "win_a_end": f["win_a_end"],
                         "win_b_start": f["win_b_start"], "win_b_end": f["win_b_end"]})


def _gc(s: str) -> float:
    return (s.count("G") + s.count("C")) / max(len(s), 1)


def x_edits(items: pd.DataFrame, fam: pd.DataFrame) -> pd.DataFrame:
    """Sequence-derived edit features (need the DNA): edit counts, moves, GC overall and inside each window."""
    f = fam.loc[items["family_id"]].reset_index(drop=True)
    rows = []
    for _, r in f.iterrows():
        s00 = r["insert_00"].upper()
        wa = s00[int(r["win_a_start"]):int(r["win_a_end"])]
        wb = s00[int(r["win_b_start"]):int(r["win_b_end"])]
        rows.append({"n_diff_10": r["n_diff_10"], "n_diff_01": r["n_diff_01"], "n_diff_11": r["n_diff_11"],
                     "d11_outside_union": r["d11_outside_union"], "cross_window_moves": r["cross_window_moves"],
                     "gc": r["gc_fraction"], "gc_win_a": _gc(wa), "gc_win_b": _gc(wb)})
    return pd.DataFrame(rows).astype(float)


def _canon_kmers(k: int) -> Dict[str, int]:
    comp = str.maketrans("ACGT", "TGCA")
    idx: Dict[str, int] = {}
    import itertools
    for t in itertools.product("ACGT", repeat=k):
        s = "".join(t)
        rc = s.translate(comp)[::-1]
        key = min(s, rc)
        if key not in idx:
            idx[key] = len(idx)
    out = {}
    for t in itertools.product("ACGT", repeat=k):
        s = "".join(t)
        out[s] = idx[min(s, s.translate(comp)[::-1])]
    return out


def kmer_matrix(seqs: List[str], ks=(4, 5)) -> np.ndarray:
    maps = [_canon_kmers(k) for k in ks]
    widths = [max(m.values()) + 1 for m in maps]
    X = np.zeros((len(seqs), sum(widths)), dtype=np.float32)
    for i, s in enumerate(seqs):
        s = s.upper()
        off = 0
        for k, m, w in zip(ks, maps, widths):
            for j in range(len(s) - k + 1):
                v = m.get(s[j:j + k])
                if v is not None:
                    X[i, off + v] += 1
            off += w
    return X


def construct_features(data: Step0Data, evo2_dir: Optional[Path]) -> Dict[str, Dict[str, np.ndarray]]:
    """Per construct (keyed by construct_id): kmer, pwm counts, evo2 poolings. Cached under step0/features."""
    fdir = step0_dir() / "features"
    fdir.mkdir(exist_ok=True)
    fam = data.fam
    cids, seqs, wins = [], [], []
    for _, r in fam.iterrows():
        for s in STATES:
            cids.append(r[f"construct_{s}"])
            seqs.append(r[f"insert_{s}"].upper())
            wins.append((int(r["win_a_start"]), int(r["win_a_end"]), int(r["win_b_start"]), int(r["win_b_end"])))
    key = hashlib.sha256(("|".join(cids)).encode()).hexdigest()[:12]
    out: Dict[str, Dict[str, np.ndarray]] = {}
    kp = fdir / f"kmer_{key}.npz"
    if kp.exists():
        km = np.load(kp)["X"]
    else:
        km = kmer_matrix(seqs)
        np.savez_compressed(kp, X=km)
    out["kmer"] = dict(zip(cids, km))
    hits = pd.read_parquet(root() / "motifs" / "jaspar_hits_p1e-4.parquet", columns=["seq_id", "motif_id"])
    motifs = sorted(hits["motif_id"].unique())
    mi = {m: i for i, m in enumerate(motifs)}
    pw = np.zeros((len(cids), len(motifs)), dtype=np.float32)
    ci = {c: i for i, c in enumerate(cids)}
    h = hits[hits["seq_id"].isin(ci)]
    for sid, mid in zip(h["seq_id"], h["motif_id"]):
        pw[ci[sid], mi[mid]] += 1
    out["pwm"] = dict(zip(cids, pw))
    if evo2_dir is not None:
        ep = fdir / f"evo2_{key}.npz"
        if ep.exists():
            z = np.load(ep)
            mean, last, win = z["mean"], z["last"], z["win"]
        else:
            import torch
            mean = np.zeros((len(cids), 1920), np.float32)
            last = np.zeros_like(mean)
            win = np.zeros_like(mean)
            missing = []
            for i, (s, w) in enumerate(zip(seqs, wins)):
                p = Path(evo2_dir) / f"{hashlib.sha256(s.encode()).hexdigest()}.pt"
                if not p.exists():
                    missing.append(cids[i])
                    continue
                e = torch.load(p, map_location="cpu").float().numpy()
                mean[i] = e.mean(0)
                last[i] = e[-1]
                idx = sorted(set(range(w[0], w[1])) | set(range(w[2], w[3])))
                win[i] = e[idx].mean(0)
            if missing:
                raise RuntimeError(f"evo2 cache lacks {len(missing)} inserts (e.g. {missing[:3]}); run the "
                                   f"official-path cache first (cli evo2 export + slurm/evo2_cache.sbatch)")
            np.savez_compressed(ep, mean=mean, last=last, win=win)
        out["evo2_mean"] = dict(zip(cids, mean))
        out["evo2_last"] = dict(zip(cids, last))
        out["evo2_win"] = dict(zip(cids, win))
    return out


def composed(items: pd.DataFrame, fam: pd.DataFrame, feats: Dict[str, np.ndarray]) -> np.ndarray:
    f = fam.loc[items["family_id"]]
    g = lambda s: np.stack([feats[c] for c in f[f"construct_{s}"]])
    return g("11") - g("10") - g("01") + g("00")


# ---------------------------------------------------------------------------------------------- models

def _numeric_nodna(items, fam) -> np.ndarray:
    return pd.concat([x_values(items), x_windows(items, fam)], axis=1).to_numpy(float)


ALPHAS = np.logspace(-1, 6, 15)


SVD_FALLBACKS = {"gesvd": 0, "eigh": 0}   # reported in g9.json


def _svd(Z: np.ndarray):
    """Thin SVD. numpy's LAPACK divide-and-conquer driver (gesdd) can fail to converge on finite, rank-deficient
    inputs (job 31853341, B9); fall back to gesvd (QR iteration), then to the eigen route on the smaller Gram
    matrix. Ridge only needs the non-null singular triplets, so dropping S ~ 0 there is exact for its fit."""
    try:
        return np.linalg.svd(Z, full_matrices=False)
    except np.linalg.LinAlgError:
        pass
    import scipy.linalg as sl
    try:
        out = sl.svd(Z, full_matrices=False, lapack_driver="gesvd")
        SVD_FALLBACKS["gesvd"] += 1
        return out
    except np.linalg.LinAlgError:
        pass
    SVD_FALLBACKS["eigh"] += 1
    n, p = Z.shape
    w, E = np.linalg.eigh(Z @ Z.T if n <= p else Z.T @ Z)
    w, E = np.clip(w[::-1], 0.0, None), E[:, ::-1]
    S = np.sqrt(w)
    keep = S > (S[0] if S.size else 0.0) * 1e-10
    S, E = S[keep], E[:, keep]
    if n <= p:
        return E, S, (E.T @ Z) / S[:, None]
    return (Z @ E) / S, S, E.T


def _svd_fit(X, y):
    if not (np.isfinite(X).all() and np.isfinite(y).all()):
        raise ValueError(f"ridge input not finite: X {int((~np.isfinite(X)).sum())}, y {int((~np.isfinite(y)).sum())}")
    mu, sd = X.mean(0), X.std(0)
    sd[sd < 1e-9] = 1.0
    Z = (X - mu) / sd
    ym = y.mean()
    U, S, Vt = _svd(Z)
    return mu, sd, ym, U, S, Vt, U.T @ (y - ym)


def _svd_predict(fit, X, alpha):
    mu, sd, ym, U, S, Vt, Uty = fit
    coef = Vt.T @ (S / (S * S + alpha) * Uty)
    return ym + ((X - mu) / sd) @ coef


def _ridge(X_tr, y_tr, X_te, groups=None, c: float = 2.05, seed: int = 0):
    """Standardized ridge; alpha chosen by component-grouped 5-fold CV on the bounded loss (rows of one family
    share DNA features across days, so leave-one-out GCV leaks and under-regularizes)."""
    X_tr, X_te, y_tr = np.asarray(X_tr, float), np.asarray(X_te, float), np.asarray(y_tr, float)
    if groups is None:
        groups = np.arange(len(y_tr))
    ug = np.unique(groups)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(ug))
    gfold = dict(zip(ug[perm], np.arange(len(ug)) % N_FOLDS))
    fo = np.array([gfold[g] for g in groups])
    err = np.zeros(len(ALPHAS))
    for k in range(N_FOLDS):
        a, b = fo != k, fo == k
        if b.sum() == 0 or a.sum() < 10:
            continue
        fit = _svd_fit(X_tr[a], y_tr[a])
        for j, al in enumerate(ALPHAS):
            err[j] += np.minimum(np.abs(_svd_predict(fit, X_tr[b], al) - y_tr[b]) / c, 1.0).sum()
    best = ALPHAS[int(np.argmin(err))]
    return _svd_predict(_svd_fit(X_tr, y_tr), X_te, best)


def _hgb(X_tr, y_tr, X_te, cat_mask, seed):
    from sklearn.ensemble import HistGradientBoostingRegressor
    m = HistGradientBoostingRegressor(loss="absolute_error", max_iter=400, learning_rate=0.05, max_leaf_nodes=15,
                                      min_samples_leaf=20, l2_regularization=1.0, categorical_features=cat_mask,
                                      random_state=seed)
    m.fit(X_tr, y_tr)
    return m.predict(X_te)


class Ctx:
    """Everything a model may read: the training items, the test items, families and construct features."""

    def __init__(self, data: Step0Data, feats, tr: pd.DataFrame, te: pd.DataFrame, seed: int):
        _sealed(tr)
        _sealed(te, "test")
        self.data, self.feats, self.tr, self.te, self.seed = data, feats, tr, te, seed


def m_b0(x: Ctx):
    med = x.tr.groupby("day")["epsilon"].median()
    return x.te["day"].map(med).fillna(x.tr["epsilon"].median()).to_numpy()


def m_b1(x: Ctx):
    return np.zeros(len(x.te))


def m_b2(x: Ctx):
    tr = x.tr
    day_mean = tr.groupby("day")["epsilon"].mean()
    g = tr.groupby(["label_ordered", "day"])["epsilon"]
    stats = pd.DataFrame({"m": g.mean(), "n": g.size(), "v": g.var(ddof=1)})
    s2w = float(np.nanmean(stats["v"]))
    tau2 = max(float(np.var(stats["m"] - stats.index.get_level_values("day").map(day_mean), ddof=1))
               - s2w / max(float(stats["n"].mean()), 1.0), 1e-6)
    k = s2w / tau2
    out = []
    for lab, d in zip(x.te["label_ordered"], x.te["day"]):
        base = float(day_mean.get(d, tr["epsilon"].mean()))
        if (lab, d) in stats.index:
            r = stats.loc[(lab, d)]
            out.append(base + r["n"] / (r["n"] + k) * (r["m"] - base))
        else:
            out.append(base)
    return np.asarray(out)


def m_b3(x: Ctx):
    from sklearn.isotonic import IsotonicRegression
    out = np.zeros(len(x.te))
    for d in DAYS:
        mtr, mte = (x.tr["day"] == d).to_numpy(), (x.te["day"] == d).to_numpy()
        if not mte.any():
            continue
        a_tr = (x.tr["y10"] + x.tr["y01"] - x.tr["y00"]).to_numpy()[mtr]
        a_te = (x.te["y10"] + x.te["y01"] - x.te["y00"]).to_numpy()[mte]
        iso = IsotonicRegression(out_of_bounds="clip").fit(a_tr, x.tr["y11"].to_numpy()[mtr])
        out[mte] = iso.predict(a_te) - a_te
    return out


def _b4_X(items, fam, literal: bool, edits: bool):
    a, b = _codes(items, fam)
    parts = [x_values(items)]
    if not literal:
        parts.append(x_windows(items, fam))
    if edits:
        parts.append(x_edits(items, fam))
    X = pd.concat(parts, axis=1).to_numpy(float)
    X = np.column_stack([a, b, X])
    mask = np.zeros(X.shape[1], bool)
    mask[:2] = True
    return X, mask


def _m_hgb(literal: bool, edits: bool):
    def m(x: Ctx):
        Xtr, mask = _b4_X(x.tr, x.data.fam, literal, edits)
        Xte, _ = _b4_X(x.te, x.data.fam, literal, edits)
        return _hgb(Xtr, x.tr["epsilon"].to_numpy(), Xte, mask, x.seed)
    return m


MIN_NONZERO = 20


def _m_ridge(keys: Tuple[str, ...]):
    """Ridge on composed DNA features, fitted to the residual of the B3 isotonic global-epistasis model (a linear
    model cannot represent that shape). Composed features with < MIN_NONZERO nonzero training rows are dropped:
    standardized rare counts otherwise extrapolate wildly."""
    def m(x: Ctx):
        fam = x.data.fam
        Dtr = np.column_stack([composed(x.tr, fam, x.feats[k]) for k in keys])
        Dte = np.column_stack([composed(x.te, fam, x.feats[k]) for k in keys])
        keep = (np.abs(Dtr) > 1e-9).sum(0) >= MIN_NONZERO
        Xtr = np.column_stack([_numeric_nodna(x.tr, fam), Dtr[:, keep]])
        Xte = np.column_stack([_numeric_nodna(x.te, fam), Dte[:, keep]])
        base_tr = m_b3(Ctx(x.data, x.feats, x.tr, x.tr, x.seed))
        base_te = m_b3(x)
        return base_te + _ridge(Xtr, x.tr["epsilon"].to_numpy() - base_tr, Xte,
                                groups=x.tr["component_id"].to_numpy(), c=x.data.c, seed=x.seed)
    return m


def m_b9(x: Ctx):
    """Per-construct activity model (per day), composed exactly: eps_hat = f(11) - f(10) - f(01) + f(00)."""
    keys = [k for k in ("kmer", "evo2_mean") if k in x.feats]
    cons = x.data.cons
    tr_f = set(x.tr["family_id"])
    out = np.zeros(len(x.te))
    fam = x.data.fam
    for d in DAYS:
        # one row per construct: a WT insert shared by several families of a region (same component, so the
        # same fold) would otherwise be over-weighted and duplicate rows make the design exactly rank-deficient
        ctr = cons[(cons["day"] == d) & cons["family_id"].isin(tr_f)].drop_duplicates("construct_id")
        mte = (x.te["day"] == d).to_numpy()
        if not mte.any() or len(ctr) < 50:
            continue
        Xc = np.column_stack([np.stack([x.feats[k][c] for c in ctr["construct_id"]]) for k in keys])
        te = x.te[mte]
        f = fam.loc[te["family_id"]]
        preds = {}
        for s in STATES:
            Xs = np.column_stack([np.stack([x.feats[k][c] for c in f[f"construct_{s}"]]) for k in keys])
            preds[s] = Xs
        Xall = np.vstack([preds[s] for s in STATES])
        yhat = _ridge(Xc, ctr["y"].to_numpy(), Xall, groups=ctr["component_id"].to_numpy(), c=x.data.c,
                      seed=x.seed)
        n = len(te)
        p = {s: yhat[i * n:(i + 1) * n] for i, s in enumerate(STATES)}
        out[mte] = p["11"] - p["10"] - p["01"] + p["00"]
    return out


BASE_MODELS: Dict[str, Tuple[Callable, bool]] = {   # name -> (fn, uses DNA)
    "B0": (m_b0, False), "B1": (m_b1, False), "B2": (m_b2, False), "B3": (m_b3, False),
    "B4a": (_m_hgb(True, False), False), "B4": (_m_hgb(False, False), False),
    "B5": (_m_hgb(False, True), True), "B6": (_m_ridge(("kmer",)), True), "B7": (_m_ridge(("pwm",)), True),
    "B8": (_m_ridge(("evo2_mean", "evo2_last", "evo2_win")), True), "B9": (m_b9, True),
}
STACK_INPUTS = ("B4", "B5", "B6", "B7", "B8", "B9")


def folds(items: pd.DataFrame, seed: int, k: int = N_FOLDS) -> np.ndarray:
    comps = np.array(sorted(items["component_id"].unique()))
    rng = np.random.default_rng(seed)
    rng.shuffle(comps)
    f = {c: i % k for i, c in enumerate(comps)}
    return items["component_id"].map(f).to_numpy()


def fit_predict(data, feats, tr, te, seed, models=None) -> Dict[str, np.ndarray]:
    models = models or [m for m in BASE_MODELS if m != "B8" or "evo2_mean" in feats]
    x = Ctx(data, feats, tr, te, seed)
    lo, hi = np.quantile(tr["epsilon"], [0.005, 0.995])
    out = {m: np.clip(np.asarray(BASE_MODELS[m][0](x), float), lo, hi) for m in models}
    stack_in = [m for m in STACK_INPUTS if m in out]
    if stack_in:
        out["B10"] = stack(data, feats, tr, te, seed, stack_in, out)
    return out


def stack(data, feats, tr, te, seed, inputs, te_preds) -> np.ndarray:
    """Non-negative linear stack fitted on inner grouped OOF predictions of the training items."""
    from scipy.optimize import nnls
    inner = folds(tr, seed + 100)
    Z = np.zeros((len(tr), len(inputs)))
    for k in range(N_FOLDS):
        a, b = tr[inner != k], tr[inner == k]
        x = Ctx(data, feats, a.reset_index(drop=True), b.reset_index(drop=True), seed)
        lo, hi = np.quantile(a["epsilon"], [0.005, 0.995])
        for j, m in enumerate(inputs):
            Z[(inner == k), j] = np.clip(BASE_MODELS[m][0](x), lo, hi)
    y = tr["epsilon"].to_numpy()
    mu = y.mean()
    w, _ = nnls(Z - Z.mean(0), y - mu)
    b0 = mu - Z.mean(0) @ w
    Zte = np.column_stack([te_preds[m] for m in inputs])
    lo, hi = np.quantile(y, [0.005, 0.995])
    return np.clip(b0 + Zte @ w, lo, hi)


# ------------------------------------------------------------------------------------- loss + bootstrap

def item_loss(eps_hat: np.ndarray, items: pd.DataFrame, c: float) -> np.ndarray:
    return np.minimum(np.abs(np.asarray(eps_hat) - items["epsilon"].to_numpy()) / c, 1.0)


def component_means(loss: np.ndarray, items: pd.DataFrame) -> pd.Series:
    d = pd.DataFrame({"l": loss, "f": items["family_id"].to_numpy(), "g": items["component_id"].to_numpy()})
    fam = d.groupby(["g", "f"])["l"].mean()
    return fam.groupby(level=0).mean()


def boot_diff(a: pd.Series, b: pd.Series, n: int = N_BOOT, seed: int = BOOT_SEED) -> dict:
    """Paired component bootstrap of mean(a) - mean(b) (components equally weighted)."""
    idx = a.index.intersection(b.index)
    d = (a.loc[idx] - b.loc[idx]).to_numpy()
    rng = np.random.default_rng(seed)
    bs = d[rng.integers(0, len(d), size=(n, len(d)))].mean(1)
    return {"estimate": float(d.mean()), "lo95": float(np.quantile(bs, 0.025)),
            "hi95": float(np.quantile(bs, 0.975)), "n_components": int(len(d)),
            "p_le_0": float((bs <= 0).mean())}


def oracle_loss(items: pd.DataFrame, c: float, se_col: str = "se_eps_uncond") -> Tuple[float, pd.Series]:
    """E[min(|e|, c)] / c for e ~ N(0, se^2), aggregated like any loss. Primary se = se_eps_uncond (moderated
    replicate SE plus the plasmid-DNA counting variance, which is shared across replicates); sensitivity:
    se_eps_boot (barcode joint bootstrap)."""
    from scipy.stats import norm
    s = items[se_col].to_numpy(float)
    s = np.where(np.isfinite(s) & (s > 0), s, np.nanmedian(s))
    e = s * math.sqrt(2 / math.pi) * (1 - np.exp(-c * c / (2 * s * s))) + 2 * c * (1 - norm.cdf(c / s))
    comp = component_means(e / c, items)
    return float(comp.mean()), comp


# -------------------------------------------------------------------------------------------- noise

def noise_ceiling(data: Step0Data) -> dict:
    tr = data.items[data.items["split"] == "train"]
    out = {"per_day": {}}
    for d in DAYS:
        t = tr[tr["day"] == d]
        v = float(np.var(t["epsilon"], ddof=1))
        me = float(np.nanmean(t["se_eps_uncond"] ** 2))
        me_boot = float(np.nanmean(t["se_eps_boot"] ** 2))
        dna = float(np.nanmean(t["var_eps_dna"]))
        reps = t[["eps_b1", "eps_b2", "eps_b3", "eps_b4"]]
        ok = reps.notna().all(axis=1)
        A = reps.loc[ok, ["eps_b1", "eps_b2"]].mean(axis=1)
        B = reps.loc[ok, ["eps_b3", "eps_b4"]].mean(axis=1)
        r = float(np.corrcoef(A, B)[0, 1]) if ok.sum() > 10 else float("nan")
        rs = float(pd.Series(A).corr(pd.Series(B), method="spearman")) if ok.sum() > 10 else float("nan")
        sb = 2 * r / (1 + r) if np.isfinite(r) else float("nan")
        out["per_day"][f"day{d}"] = {"n": int(len(t)), "var_eps": v, "mean_se2_uncond": me,
                                     "reliability_varcomp": 1 - me / v if v > 0 else float("nan"),
                                     "reliability_varcomp_barcode_boot": 1 - me_boot / v if v > 0 else float("nan"),
                                     "split_half_r": r, "split_half_spearman": rs, "spearman_brown": sb,
                                     # replicate halves share the plasmid DNA term: remove it from the "signal"
                                     "spearman_brown_dna_adj": sb - dna / v if np.isfinite(sb) else float("nan"),
                                     "mean_var_eps_dna": dna, "n_split_half": int(ok.sum())}
    v = float(np.var(tr["epsilon"], ddof=1))
    me = float(np.nanmean(tr["se_eps_uncond"] ** 2))
    out["pooled"] = {"reliability_varcomp": 1 - me / v, "var_eps": v, "mean_se2_uncond": me,
                     "reliability_varcomp_barcode_boot": 1 - float(np.nanmean(tr["se_eps_boot"] ** 2)) / v}
    dm = tr.groupby("family_id").agg(e=("epsilon", "mean"), s2=("se_eps_uncond", lambda s: float(np.nanmean(s ** 2))),
                                     n=("epsilon", "size"))
    vdm = float(np.var(dm["e"], ddof=1))
    medm = float(np.nanmean(dm["s2"] / dm["n"]))
    out["day_mean"] = {"reliability_varcomp": 1 - medm / vdm, "var": vdm, "mean_se2": medm}
    out["reliability_eps"] = float(np.nanmedian([out["per_day"][k]["spearman_brown_dna_adj"] for k in out["per_day"]]))
    out["reliability_rule"] = ("median over days of the Spearman-Brown replicate split-half ({b1,b2} vs {b3,b4}) "
                               "minus the shared plasmid-DNA variance share")
    return out


def label_icc(data: Step0Data) -> dict:
    tr = data.items[data.items["split"] == "train"]
    out = {}
    for d in DAYS:
        t = tr[tr["day"] == d]
        g = t.groupby("label_ordered")["epsilon"]
        n0 = float(g.size().mean())
        msb = float((g.size() * (g.mean() - t["epsilon"].mean()) ** 2).sum() / max(g.ngroups - 1, 1))
        msw = float(((t["epsilon"] - g.transform("mean")) ** 2).sum() / max(len(t) - g.ngroups, 1))
        out[f"day{d}"] = (msb - msw) / (msb + (n0 - 1) * msw) if msb + (n0 - 1) * msw > 0 else float("nan")
    return out


def targeted_vs_null(data: Step0Data, build_id: str = BUILD_ID) -> dict:
    """|single-scramble effect| for the designed (targeted) windows vs clean off-target null scrambles of the same WT."""
    nulls = pd.read_parquet(root() / "curated" / build_id / "nulls.parquet")
    nulls = nulls[~nulls["touches_target_window"].astype(bool) & ~nulls["identical_to_wt"].astype(bool)]
    cd = pd.read_parquet(root() / "measure" / build_id / "construct_day.parquet")[["construct_id", "day", "y"]]
    fam = data.fam
    tr_f = set(data.items.loc[data.items["split"] == "train", "family_id"])
    ex2fam = {e: f for e, f in zip(fam["source_example_id"], fam["family_id"]) if f in tr_f}
    nn = nulls[nulls["source_example_id"].isin(ex2fam)].copy()
    nn["family_id"] = nn["source_example_id"].map(ex2fam)
    nn = nn.merge(cd, on="construct_id")
    wt = data.cons[data.cons["state"] == "00"][["family_id", "day", "y"]].rename(columns={"y": "y00"})
    nn = nn.merge(wt, on=["family_id", "day"])
    tr = data.items[data.items["split"] == "train"]
    targ = np.concatenate([np.abs(tr["y10"] - tr["y00"]), np.abs(tr["y01"] - tr["y00"])])
    null = np.abs(nn["y"] - nn["y00"]).to_numpy()
    return {"median_abs_targeted": float(np.median(targ)), "median_abs_null": float(np.median(null)) if len(null) else None,
            "n_targeted": int(len(targ)), "n_null": int(len(null)),
            "ratio": float(np.median(targ) / np.median(null)) if len(null) else None}


# ------------------------------------------------------------------------------------------------ gate

def g9_decision(rel: float, rel_daymean: float, premium: float, isv: dict, delta: float) -> Tuple[str, str]:
    if rel < 0.15:
        if rel_daymean >= 0.30:
            return "fail:noise_dominated", "B exploratory; fallback day-mean epsilon (reliability >= 0.30) + B_panel"
        return "fail:noise_dominated", "B exploratory; day-mean fallback also unreliable"
    if premium < delta:
        return "fail:no_headroom", "B exploratory: best no-DNA baseline is within delta of the noise ceiling"
    if isv["estimate"] < delta / 2 or isv["lo95"] <= 0:
        return "inconclusive:exploratory", "B runs as planned; a model can still earn the claim via H1+H2"
    return "pass:validated", "B_missing is the primary confirmatory endpoint"


def run_all(evo2_dir: Optional[str] = None, quick: bool = False) -> dict:
    t0 = time.time()
    data = load()
    edir = Path(evo2_dir) if evo2_dir else Path(config.path("root")) / "evo2_cache_te"
    try:
        feats = construct_features(data, edir)
        evo2_ok = True
    except RuntimeError as e:
        print(f"[step0] evo2 features unavailable: {e}", file=sys.stderr)
        feats = construct_features(data, None)
        evo2_ok = False
    c = data.c
    delta = DELTA_LOG2 / c
    items = data.items
    tr = items[items["split"] == "train"].reset_index(drop=True)
    dev = items[items["split"] == "dev"].reset_index(drop=True)
    # dev: fit on train
    pdev = fit_predict(data, feats, tr, dev, OOF_SEEDS[0])
    dev_loss = {m: component_means(item_loss(p, dev, c), dev) for m, p in pdev.items()}
    # OOF over train + dev, grouped by component, 3 seeds
    tv = items.reset_index(drop=True)
    seeds = OOF_SEEDS[:1] if quick else OOF_SEEDS
    oof_item = {}
    for sd in seeds:
        fo = folds(tv, sd)
        pred = {}
        for k in range(N_FOLDS):
            a, b = tv[fo != k].reset_index(drop=True), tv[fo == k].reset_index(drop=True)
            pk = fit_predict(data, feats, a, b, sd)
            for m, p in pk.items():
                pred.setdefault(m, np.zeros(len(tv)))[fo == k] = p
        for m, p in pred.items():
            oof_item.setdefault(m, []).append(item_loss(p, tv, c))
        print(f"[step0] oof seed {sd} done ({time.time() - t0:.0f}s)", flush=True)
    oof_loss = {m: component_means(np.mean(v, axis=0), tv) for m, v in oof_item.items()}
    nodna = [m for m in oof_loss if m in BASE_MODELS and not BASE_MODELS[m][1]]
    best_nodna = min(nodna, key=lambda m: oof_loss[m].mean())
    l_or_oof, or_oof = oracle_loss(tv, c)
    l_or_dev, or_dev = oracle_loss(dev, c)
    l_or_oof_boot, _ = oracle_loss(tv, c, "se_eps_boot")
    isv_oof = boot_diff(oof_loss[best_nodna], oof_loss["B10"])
    isv_dev = boot_diff(dev_loss[best_nodna], dev_loss["B10"])
    noise = noise_ceiling(data)
    premium = float(oof_loss[best_nodna].mean() - l_or_oof)
    status, consequence = g9_decision(noise["reliability_eps"], noise["day_mean"]["reliability_varcomp"],
                                      premium, isv_oof, delta)
    res = {
        "schema_version": "regmech.g9.v1", "gate": "G9", "status": status, "consequence": consequence,
        "build_id": BUILD_ID, "split_hash": data.report.get("split_hash"),
        "family_day_sha256": data.report.get("family_day_sha256"), "c": c, "delta_log2": DELTA_LOG2,
        "delta_loss": delta, "evo2_features": evo2_ok, "n_items": {"train": int(len(tr)), "dev": int(len(dev))},
        "n_components": {"train": int(tr["component_id"].nunique()), "dev": int(dev["component_id"].nunique())},
        "loss_dev": {m: float(v.mean()) for m, v in dev_loss.items()},
        "loss_oof": {m: float(v.mean()) for m, v in oof_loss.items()},
        "best_nodna": best_nodna, "strong_dna": "B10",
        "L_oracle": {"oof": l_or_oof, "dev": l_or_dev, "oof_barcode_boot_sensitivity": l_or_oof_boot},
        "premium_ceiling_B_barcode_boot_sensitivity": float(oof_loss[best_nodna].mean() - l_or_oof_boot),
        "isv": {"oof": isv_oof, "dev": isv_dev}, "premium_ceiling_B": premium,
        "noise": noise, "label_icc": label_icc(data), "targeted_vs_null": targeted_vs_null(data),
        "dna_vs_nodna_each": {m: boot_diff(oof_loss[best_nodna], oof_loss[m])
                              for m in oof_loss if m in ("B5", "B6", "B7", "B8", "B9", "B10")},
        "rules": "reliability<0.15 -> fail:noise_dominated; premium<delta -> fail:no_headroom; "
                 "ISV_oof<delta/2 or ISV_oof CI lo<=0 -> inconclusive:exploratory; else pass:validated",
        "oof_seeds": list(seeds), "n_boot": N_BOOT, "runtime_s": round(time.time() - t0, 1),
        "svd_fallbacks": dict(SVD_FALLBACKS),
    }
    out = step0_dir()
    pd.DataFrame({**{"family_id": dev["family_id"], "day": dev["day"]}, **pdev}).to_parquet(out / "preds_dev.parquet")
    (out / "g9.json").write_text(json.dumps(res, indent=1, sort_keys=True, default=float))
    rdir = REPO / "results" / "regmech" / "step0"
    rdir.mkdir(parents=True, exist_ok=True)
    (rdir / "g9.json").write_text(json.dumps(res, indent=1, sort_keys=True, default=float))
    (rdir / "summary.md").write_text(summary_md(res))
    return res


def summary_md(r: dict) -> str:
    lines = [f"# RegMech step 0 -- G9 signal gate: `{r['status']}`", "",
             f"{r['consequence']}.", "",
             f"Train {r['n_items']['train']} items / {r['n_components']['train']} components; dev "
             f"{r['n_items']['dev']} items / {r['n_components']['dev']} components; c = {r['c']}; "
             f"delta = {r['delta_log2']} log2 = {r['delta_loss']:.4f} loss.", "",
             "| baseline | OOF loss | dev loss |", "|---|---|---|"]
    for m in sorted(r["loss_oof"], key=lambda k: (len(k), k)):
        lines.append(f"| {m} | {r['loss_oof'][m]:.4f} | {r['loss_dev'].get(m, float('nan')):.4f} |")
    io, idv = r["isv"]["oof"], r["isv"]["dev"]
    lines += ["", f"* best without DNA: {r['best_nodna']}; strong with DNA: B10",
              f"* ISV (OOF) = {io['estimate']:.4f} [{io['lo95']:.4f}, {io['hi95']:.4f}]; "
              f"ISV (dev) = {idv['estimate']:.4f} [{idv['lo95']:.4f}, {idv['hi95']:.4f}]",
              f"* L_oracle (OOF) = {r['L_oracle']['oof']:.4f}; premium ceiling = {r['premium_ceiling_B']:.4f}",
              f"* reliability(eps) = {r['noise']['reliability_eps']:.3f} ({r['noise']['reliability_rule']}); "
              f"day-mean reliability = {r['noise']['day_mean']['reliability_varcomp']:.3f}",
              f"* label ICC by day: " + ", ".join(f"{k} {v:.3f}" for k, v in r["label_icc"].items()),
              f"* targeted vs null scramble |effect| medians: {r['targeted_vs_null']}"]
    return "\n".join(lines) + "\n"


def eval_predictions(release: str, seed: int = OOF_SEEDS[0]) -> Path:
    """H3 baselines on the locked eval split (plan E4): every baseline fit on TRAIN + DEV, predicted on the eval
    items. Refused unless `release` is an eval release that `regmech freeze` has frozen. Training rows never include
    eval (Ctx keeps _sealed(tr) strict); eval rows are only predicted. -> step0/preds_eval.parquet"""
    global _EVAL_UNSEALED
    from dnaharness import config as _cfg
    fam_, rel_ = release.split("/")
    man = json.loads((Path(_cfg.path("datasets")) / fam_ / rel_ / "release_manifest.json").read_text())
    if man.get("purpose") != "eval" or not man.get("frozen"):
        raise AssertionError(f"{release}: eval baselines only after the eval release is frozen")
    _EVAL_UNSEALED = True
    try:
        data = load(include_eval=True)
        feats = construct_features(data, Path(config.path("root")) / "evo2_cache_te")
        tr = data.items[data.items["split"].isin(["train", "dev"])].reset_index(drop=True)
        te = data.items[data.items["split"] == "eval"].reset_index(drop=True)
        p = fit_predict(data, feats, tr, te, seed)
    finally:
        _EVAL_UNSEALED = False
    out = step0_dir() / "preds_eval.parquet"
    pd.DataFrame({"family_id": te["family_id"], "day": te["day"], **p}).to_parquet(out)
    (step0_dir() / "preds_eval.json").write_text(json.dumps(
        {"release": release, "frozen_record_sha256": man["frozen"].get("record_sha256"), "fit": "train+dev",
         "seed": seed, "n_train": int(len(tr)), "n_eval": int(len(te)), "models": sorted(p)}, indent=1))
    return out


if __name__ == "__main__":
    args = sys.argv[1:]
    if args and args[0] == "eval":
        print(eval_predictions(args[args.index("--release") + 1]))
        sys.exit(0)
    if not args or args[0] == "all":
        print(json.dumps(run_all(quick="--quick" in args), indent=1, default=float)[:4000])
    elif args[0] == "noise":
        print(json.dumps(noise_ceiling(load()), indent=1))
