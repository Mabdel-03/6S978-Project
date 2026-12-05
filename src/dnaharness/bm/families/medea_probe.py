"""bm-medea probes: does the TranscriptFormer input carry target signal beyond gene identity / text?

Ranking probes over the 5 candidates of each item (conditional logit: score_j = w . f(item, j), softmax over the
item's candidates, L2 penalty chosen by context-grouped CV on ID-train), trained on ID-train items, evaluated on
ID-test (unseen contexts of the 4 ID diseases) and on hepatoblastoma (OOD disease).

Feature blocks per candidate (all standardized on train rows):
  text  gene-identity / text-only: train-pool gene prior (times the gene was the positive / a negative, overall and
        in the same disease; for train rows computed leave-own-context-out, so train and test rows see the same
        kind of feature), lexical features of the symbol (non-coding / pseudogene / ribosomal / mito patterns),
        and, when present, the base LLM's text-only candidate log-probability (`llm_text_logp.parquet`).
  bio   TranscriptFormer CGE: in-store / zero-row flags, norms, cos(disease, normal), and PCA scores (fit on train
        rows) of the disease-state, normal-state and disease-minus-normal vectors.
  joint text + bio.

    PYTHONPATH=src python -m dnaharness.bm.families.medea_probe --out results/bm/medea
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from dnaharness.bm.families import medea as M

LEX = [
    ("antisense", r"-AS\d*$"), ("linc", r"^LINC\d+"), ("orf", r"^C\d+orf\d+"), ("pseudo", r"\d+P\d*$"),
    ("mir", r"^MIR\d+"), ("snor", r"^SNOR[AD]\d+"), ("dash", r"-"), ("ribo", r"^RP[LS]\d+"),
    ("mito", r"^MT-"), ("ndufx", r"^NDUF"), ("hla", r"^HLA-"), ("krtap", r"^KRTAP"), ("znf", r"^ZNF\d+"),
    ("olfr", r"^OR\d+[A-Z]+\d+"), ("loc", r"^LOC\d+"), ("ens", r"^ENSG"), ("dot", r"\."),
]


def candidate_table(items: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for i, it in enumerate(items.itertuples()):
        for j, (g, er) in enumerate(zip(it.candidates, it.emb_rows)):
            rows.append(dict(item=i, item_id=it.item_id, j=j, gene=g, y=int(j == it.gold_idx), split=it.split,
                             disease_key=it.disease_key, context=it.context, emb_row=int(er)))
    return pd.DataFrame(rows)


def gene_prior(C: pd.DataFrame) -> pd.DataFrame:
    """Train-pool counts. Train rows: leave-own-context-out. Others: full train pool."""
    tr = C[C.split == "id_train"]
    out = np.zeros((len(C), 4))
    by_ctx = {c: g for c, g in tr.groupby("context")}

    def counts(pool: pd.DataFrame):
        pos = pool[pool.y == 1].groupby("gene").size()
        neg = pool[pool.y == 0].groupby("gene").size()
        pos_d = pool[pool.y == 1].groupby(["disease_key", "gene"]).size()
        neg_d = pool[pool.y == 0].groupby(["disease_key", "gene"]).size()
        return pos, neg, pos_d, neg_d

    full = counts(tr)
    for ctx_name, ctx_rows in C.groupby("context"):
        if ctx_name in by_ctx:
            pos, neg, pos_d, neg_d = counts(tr[tr.context != ctx_name])
        else:
            pos, neg, pos_d, neg_d = full
        for k, r in zip(ctx_rows.index, ctx_rows.itertuples()):
            out[C.index.get_loc(k)] = [pos.get(r.gene, 0), neg.get(r.gene, 0),
                                       pos_d.get((r.disease_key, r.gene), 0), neg_d.get((r.disease_key, r.gene), 0)]
    f = pd.DataFrame(out, columns=["npos", "nneg", "npos_dis", "nneg_dis"], index=C.index)
    f["lpos"] = np.log1p(f.npos)
    f["lneg"] = np.log1p(f.nneg)
    f["lpos_dis"] = np.log1p(f.npos_dis)
    f["lneg_dis"] = np.log1p(f.nneg_dis)
    f["ever_pos"] = (f.npos > 0).astype(float)
    f["ever_pos_dis"] = (f.npos_dis > 0).astype(float)
    f["rate"] = (f.npos + 0.5) / (f.npos + f.nneg + 2.5)
    return f


def lexical(C: pd.DataFrame) -> pd.DataFrame:
    f = {name: C.gene.str.contains(pat, regex=True).astype(float) for name, pat in LEX}
    f["len"] = C.gene.str.len().astype(float)
    f["has_digit_end"] = C.gene.str.contains(r"\d$", regex=True).astype(float)
    return pd.DataFrame(f, index=C.index)


def bio_features(C: pd.DataFrame, emb: dict, n_pc: int = 32, blocks=("d", "n", "diff")) -> pd.DataFrame:
    from sklearn.decomposition import PCA
    XD = emb["X_disease"][C.emb_row.values].astype(np.float32)
    XN = emb["X_normal"][C.emb_row.values].astype(np.float32)
    zd, zn = ~XD.any(1), ~XN.any(1)
    nd, nn = np.linalg.norm(XD, axis=1), np.linalg.norm(XN, axis=1)
    diff = XD - XN
    cos = (XD * XN).sum(1) / np.maximum(nd * nn, 1e-6)
    f = {"in_store": emb["in_store"][C.emb_row.values].astype(float), "zero_d": zd.astype(float),
         "zero_n": zn.astype(float), "norm_d": nd, "norm_n": nn, "norm_diff": np.linalg.norm(diff, axis=1),
         "cos_dn": np.where(zd | zn, 0.0, cos), "only_d": (~zd & zn).astype(float),
         "only_n": (zd & ~zn).astype(float)}
    tr = (C.split == "id_train").values
    mats = {"d": XD, "n": XN, "diff": diff}
    for b in blocks:
        X = mats[b]
        p = PCA(n_components=n_pc, random_state=0).fit(X[tr])
        Z = p.transform(X)
        for k in range(n_pc):
            f[f"pc_{b}_{k}"] = Z[:, k]
    return pd.DataFrame(f, index=C.index)


def knn_features(C: pd.DataFrame, emb: dict, k: int = 5) -> pd.DataFrame:
    """Embedding-only 'have I seen a target like this' features: cosine similarity of a candidate's CGE to the
    CGEs of ID-train positives vs negatives (other contexts only), per state. Uses no gene names."""
    out = {}
    tr = (C.split == "id_train").values
    ctx = pd.factorize(C.context)[0]
    for st, arr in (("d", "X_disease"), ("n", "X_normal")):
        X = emb[arr][C.emb_row.values].astype(np.float32)
        nz = X.any(1)
        X = X - X[tr & nz].mean(0)          # CGEs share one dominant direction (cos ~0.95 to the mean): centre
        Xn = X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-6)
        ref = np.where(tr & nz)[0]
        R = Xn[ref]
        ry, rc = C.y.values[ref], ctx[ref]
        f = np.zeros((len(C), 4))
        for a in range(0, len(C), 2000):
            S = Xn[a:a + 2000] @ R.T
            same = ctx[a:a + 2000, None] == rc[None, :]
            S[same] = -np.inf
            for lab, col in ((1, 0), (0, 2)):
                Sl = S[:, ry == lab]
                top = -np.sort(-Sl, axis=1)[:, :k]
                f[a:a + 2000, col] = top[:, 0]
                f[a:a + 2000, col + 1] = top.mean(1)
        f[~nz] = 0.0
        out.update({f"knn_{st}_pos_max": f[:, 0], f"knn_{st}_pos_top{k}": f[:, 1], f"knn_{st}_neg_max": f[:, 2],
                    f"knn_{st}_neg_top{k}": f[:, 3], f"knn_{st}_margin": f[:, 1] - f[:, 3]})
    return pd.DataFrame(out, index=C.index)


# --------------------------------------------------------------------------------------- conditional logit
class CLogit:
    """softmax over the 5 candidates of an item; L2-penalised; features standardized on the fit rows."""

    def __init__(self, lam: float = 1.0):
        self.lam = lam

    def fit(self, X: np.ndarray, y: np.ndarray, item: np.ndarray):
        from scipy.optimize import minimize
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-6
        Z = (X - self.mu) / self.sd
        _, inv = np.unique(item, return_inverse=True)
        n_it = inv.max() + 1
        pos = np.zeros(n_it, int)
        pos[inv[y == 1]] = np.where(y == 1)[0]

        def f(w):
            s = Z @ w
            m = np.full(n_it, -np.inf)
            np.maximum.at(m, inv, s)
            e = np.exp(s - m[inv])
            den = np.bincount(inv, weights=e, minlength=n_it)
            ll = (s[pos] - m - np.log(den)).sum()
            p = e / den[inv]
            g_s = -p
            g_s[pos] += 1.0
            grad = -(Z.T @ g_s) + 2 * self.lam * w
            return -ll + self.lam * (w @ w), grad

        r = minimize(f, np.zeros(Z.shape[1]), jac=True, method="L-BFGS-B", options={"maxiter": 2000})
        self.w = r.x
        return self

    def scores(self, X: np.ndarray) -> np.ndarray:
        return ((X - self.mu) / self.sd) @ self.w


def item_correct(scores: np.ndarray, y: np.ndarray, item: np.ndarray, rng=None) -> pd.Series:
    """Per item: 1 if the gold candidate has the top score (ties split evenly)."""
    df = pd.DataFrame({"s": scores, "y": y, "item": item})
    out = {}
    for it, g in df.groupby("item", sort=False):
        top = g.s.values == g.s.values.max()
        out[it] = float(g.y.values[top].sum() / top.sum())
    return pd.Series(out)


def fit_select(X, y, item, groups, lams=(0.01, 0.1, 1.0, 10.0, 100.0, 1e3, 1e4, 1e5), folds: int = 5, seed: int = 0):
    """Choose lam by context-grouped CV accuracy (ties -> larger lam); return fitted model and CV table."""
    from sklearn.model_selection import GroupKFold
    ug = np.unique(groups)
    k = min(folds, len(ug))
    cv = {}
    for lam in lams:
        accs = []
        for tr, te in GroupKFold(k).split(X, y, groups):
            m = CLogit(lam).fit(X[tr], y[tr], item[tr])
            accs.append(item_correct(m.scores(X[te]), y[te], item[te]).mean())
        cv[lam] = float(np.mean(accs))
    best = max(cv, key=lambda l: (round(cv[l], 4), l))
    return CLogit(best).fit(X, y, item), cv, best


def run_probes(C: pd.DataFrame, feats: Dict[str, pd.DataFrame]) -> Dict[str, dict]:
    tr = (C.split == "id_train").values
    res = {}
    for name, F in feats.items():
        X = F.values.astype(float)
        m, cv, lam = fit_select(X[tr], C.y.values[tr], C.item.values[tr], C.context.values[tr])
        s = m.scores(X)
        res[name] = {"scores": s, "cv": cv, "lam": lam, "n_feat": X.shape[1]}
    return res


def item_relative(F: pd.DataFrame, item: np.ndarray) -> pd.DataFrame:
    g = F.groupby(item)
    return pd.concat([F, (F - g.transform("mean")).add_suffix("_rel"), g.rank(ascending=False).add_suffix("_rk")],
                     axis=1)


def gbm_scores(C: pd.DataFrame, F: pd.DataFrame, seed: int = 0):
    """Nonlinear per-candidate probe: gradient-boosted trees on features + within-item relative features;
    within-item argmax. Returns test scores and the context-grouped CV accuracy on ID-train."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.model_selection import GroupKFold
    X = item_relative(F, C.item.values).values.astype(float)
    y, it, grp = C.y.values, C.item.values, C.context.values
    tr = (C.split == "id_train").values
    mk = lambda: HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=15,
                                                l2_regularization=1.0, min_samples_leaf=40, random_state=seed)
    accs = []
    Xt, yt, itt, gt = X[tr], y[tr], it[tr], grp[tr]
    for a, b in GroupKFold(5).split(Xt, yt, gt):
        m = mk().fit(Xt[a], yt[a])
        accs.append(item_correct(m.predict_proba(Xt[b])[:, 1], yt[b], itt[b]).mean())
    m = mk().fit(Xt, yt)
    return m.predict_proba(X)[:, 1], float(np.mean(accs))


def cge_de_r2(C: pd.DataFrame, emb: dict, DE: pd.DataFrame, n_pc: int = 128) -> dict:
    """How much of the atlas DE statistics a linear map can read from the CGE the model receives:
    ridge (PCA-n_pc of [disease, normal] CGE) -> DE target, fit on ID-train rows with non-zero CGE, R^2 on
    ID-test / OOD rows. Also the share of candidate rows whose CGE is zero in both states."""
    from sklearn.decomposition import PCA
    from sklearn.linear_model import RidgeCV
    XD = emb["X_disease"][C.emb_row.values].astype(np.float32)
    XN = emb["X_normal"][C.emb_row.values].astype(np.float32)
    nz = XD.any(1) & XN.any(1)
    X = np.hstack([XD, XN])
    tr = (C.split == "id_train").values & nz
    Z = PCA(n_pc, random_state=0).fit(X[tr]).transform(X)
    out = {"frac_rows_zero_both": float((~XD.any(1) & ~XN.any(1)).mean())}
    for tgt in ("t_ova_dis", "lfc_ova_dis", "lfc_dn", "f_c_dis"):
        y = DE[tgt].astype(float).fillna(0).values
        m = RidgeCV(alphas=np.logspace(-2, 4, 13)).fit(Z[tr], y[tr])
        for split in ("id_test", "ood"):
            te = (C.split == split).values & nz
            pr = m.predict(Z[te])
            r = y[te] - pr
            out[f"r2_{tgt}_{split}"] = float(1 - (r ** 2).sum() / ((y[te] - y[te].mean()) ** 2).sum())
            ctx = C.context.values[te]
            rho = [pd.Series(pr[ctx == c]).corr(pd.Series(y[te][ctx == c]), method="spearman")
                   for c in np.unique(ctx)]
            out[f"within_ctx_spearman_{tgt}_{split}"] = float(np.nanmean(rho))
    return out


def boot_mean(x, n=4000, seed=0):
    x = np.asarray(x, float)
    r = np.random.default_rng(seed)
    b = x[r.integers(0, len(x), (n, len(x)))].mean(1)
    return float(x.mean()), float(np.quantile(b, 0.025)), float(np.quantile(b, 0.975))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/bm/medea")
    ap.add_argument("--n-pc", type=int, default=32)
    ap.add_argument("--llm-logp", default=str(M.BM / "llm_text_logp.parquet"))
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    items = M.load_manifest()
    emb = M.load_emb()
    C = candidate_table(items)
    T = pd.concat([gene_prior(C), lexical(C)], axis=1)
    if Path(a.llm_logp).exists():
        L = pd.read_parquet(a.llm_logp)
        C2 = C.merge(L[["item_id", "j", "logp"]], on=["item_id", "j"], how="left")
        T["llm_logp"] = C2.logp.fillna(C2.logp.min()).values
        T["llm_logp_rel"] = T.llm_logp - T.groupby(C.item).llm_logp.transform("max")
    Bf = pd.concat([bio_features(C, emb, n_pc=a.n_pc), knn_features(C, emb)], axis=1)
    feats = {"text_prior": T[[c for c in T.columns if not c.startswith("llm")]],
             "text": T, "bio": Bf, "bio_scalar": Bf[[c for c in Bf.columns if not c.startswith(("pc_", "knn_"))]],
             "bio_knn": Bf[[c for c in Bf.columns if c.startswith("knn_")]],
             "joint": pd.concat([T, Bf], axis=1)}
    if M.EMB_RECOMP.exists():     # recomputed, correctly labelled TF-Sapiens CGE (medea_tfcge)
        z = np.load(M.EMB_RECOMP)
        embr = {k: z[k] for k in z.files}
        Br = pd.concat([bio_features(C, embr, n_pc=a.n_pc), knn_features(C, embr)], axis=1)
        feats["bio_recomp"] = Br
        feats["bio_recomp_knn"] = Br[[c for c in Br.columns if c.startswith("knn_")]]
        feats["joint_recomp"] = pd.concat([T, Br], axis=1)
    de_path = M.BM / "atlas_de.parquet"
    if de_path.exists():          # atlas DE statistics: NOT a model input; upper-bound reference
        DE = C[["context", "gene"]].merge(pd.read_parquet(de_path), on=["context", "gene"], how="left")
        cols = ["m_c_dis", "m_o_dis", "f_c_dis", "f_o_dis", "t_ova_dis", "m_c_nor", "f_c_nor", "t_dn", "m_o_nor",
                "t_ova_nor", "lfc_ova_dis", "lfc_dn", "df_ova_dis"]
        Df = DE[cols].astype(float).fillna(0.0)
        Df["atlas_found"] = DE.atlas_found.fillna(False).astype(float).values
        Df.index = C.index
        feats["atlas_de"] = Df
        feats["joint_de"] = pd.concat([T, Df], axis=1)
        feats["joint_all"] = pd.concat([T, Bf, Df], axis=1)
        (out / "cge_de_r2.json").write_text(json.dumps(cge_de_r2(C, emb, DE), indent=1))
    res = run_probes(C, feats)
    for name in [n for n in ("bio", "joint", "text", "atlas_de", "joint_de", "bio_recomp", "joint_recomp")
                 if n in feats]:
        s, cv = gbm_scores(C, feats[name])
        res[f"{name}_gbm"] = {"scores": s, "cv": {"gbm": cv}, "lam": None, "n_feat": feats[name].shape[1]}
    per_item = pd.DataFrame({"item_id": items.item_id, "split": items.split, "context": items.context})
    for name, r in res.items():
        ic = item_correct(r["scores"], C.y.values, C.item.values)
        per_item[f"probe_{name}"] = ic.reindex(range(len(items))).values
    # rule: argmax train positive count (same disease first)
    rule = (T.npos_dis * 1000 + T.npos).values
    per_item["rule_gene_prior"] = item_correct(rule, C.y.values, C.item.values).reindex(range(len(items))).values
    per_item.to_csv(out / "probe_per_item.csv", index=False)
    summ = []
    for split in ("id_test", "ood"):
        sub = per_item[per_item.split == split]
        for col in [c for c in per_item.columns if c.startswith(("probe_", "rule_"))]:
            m, lo, hi = boot_mean(sub[col].values)
            summ.append(dict(split=split, predictor=col, n=len(sub), acc=m, lo=lo, hi=hi))
    S = pd.DataFrame(summ)
    S.to_csv(out / "probe_summary.csv", index=False)
    meta = {k: {"cv": r["cv"], "lam": r["lam"], "n_feat": r["n_feat"]} for k, r in res.items()}
    # pre-registered selection: per block, the variant with the best context-grouped CV accuracy on ID-train
    fams = {"text": ["text", "text_gbm"], "bio": ["bio", "bio_knn", "bio_scalar", "bio_gbm"],
            "joint": ["joint", "joint_gbm"], "atlas_de": ["atlas_de", "atlas_de_gbm"],
            "joint_de": ["joint_de", "joint_de_gbm"],
            "bio_recomp": ["bio_recomp", "bio_recomp_knn", "bio_recomp_gbm"],
            "joint_recomp": ["joint_recomp", "joint_recomp_gbm"]}
    sel = {}
    for fam, names in fams.items():
        names = [n for n in names if n in meta]
        if names:
            sel[fam] = "probe_" + max(names, key=lambda n: max(meta[n]["cv"].values()))
    meta["_selected"] = sel
    (out / "probe_meta.json").write_text(json.dumps(meta, indent=1))
    print(S.to_string(index=False))
    print(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
