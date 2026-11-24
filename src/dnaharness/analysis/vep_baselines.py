"""Host-side signal measurement for the VEP family, and pre-registered Gate G1.

Per source (indel | brca1), predictors fit on train_pool and evaluated ONCE on eval:
  shallow   geometry / consequence features + chromosome (the only text field with any signal on eval;
            gene priors are 0 there by construction): logistic regression and gradient boosting
  evo2_llr_full     window log-likelihood ratio LL(var) - LL(ref)  (Evo2 notebook protocol, 2,048-bp)
  evo2_llr_aligned  indel-aware: LL over [site, site + edit + K) of var minus the same span of ref
                    (shifted by the edit; upstream is identical under a causal model), K = 100
  probe_*   logistic regression on pooled blocks.20.mlp.l3 features (site / down32 / mean; var-ref
            differences), raw and through BioReason's projection (a near-random linear map, see STATUS)
  stacked   shallow features + the Evo2 predictor's out-of-fold score
Model choice: nested CV inside train_pool, folds grouped by gene (indel) or SGE exon (BRCA1); the Evo2
predictor with the best CV AUROC is the ONE evaluated for G1.
G1 (per source): chosen Evo2 predictor - best shallow model >= +0.03 AUROC AND >= +0.05 balanced accuracy,
with the cluster-bootstrap 95% CI of both differences above 0 (clusters: gene / 100-bp position block).
Also: stratified AUROC (indel frameshift vs in-frame; BRCA1 missense / splice region).

    python -m dnaharness.analysis.vep_baselines --out results/vep_baselines        # serve env, CPU
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from dnaharness import config
from dnaharness.analysis import metrics as M
from dnaharness.data.vep import build as B

SITE = 1024
K = 100
G1_AUROC, G1_BALACC = 0.03, 0.05
SEED = 20261122


# ------------------------------------------------------------------------------------------ inputs

def load_evo2(feat_dir: Path) -> dict:
    """sha -> row index into stacked arrays (logprobs, site, down32, up, mean)."""
    shards = sorted(feat_dir.glob("shard-*of*.npz"))
    if not shards:
        raise SystemExit(f"no Evo2 feature shards in {feat_dir}: run slurm/evo2_vep.sbatch")
    parts = [np.load(p) for p in shards]
    out = {k: np.concatenate([p[k] for p in parts]) for k in ("shas", "logprobs", "site", "down32", "up", "mean")}
    out["index"] = {s: i for i, s in enumerate(out["shas"])}
    return out


def evo2_scores(man: pd.DataFrame, E: dict) -> pd.DataFrame:
    ri = man.ref_sha.map(E["index"])
    vi = man.var_sha.map(E["index"])
    if ri.isna().any() or vi.isna().any():
        raise SystemExit(f"{int(ri.isna().sum() + vi.isna().sum())} windows missing from the Evo2 features")
    ri, vi = ri.to_numpy(int), vi.to_numpy(int)
    lp = E["logprobs"].astype(np.float32)
    full = np.nansum(lp[vi], 1) - np.nansum(lp[ri], 1)
    a = man.g_del_len.clip(lower=1).to_numpy(int)
    b = man.g_ins_len.clip(lower=1).to_numpy(int)
    aligned = np.empty(len(man))
    for j in range(len(man)):          # base t is scored by lp[t-1]; the site is base 1024
        aligned[j] = (lp[vi[j], SITE - 1:SITE - 1 + b[j] + K].sum() - lp[ri[j], SITE - 1:SITE - 1 + a[j] + K].sum())
    return pd.DataFrame({"evo2_llr_full": full, "evo2_llr_aligned": aligned}, index=man.index), ri, vi


def feature_sets(man: pd.DataFrame, E: dict, ri, vi, W: np.ndarray) -> dict:
    f = {k: E[k].astype(np.float32) for k in ("site", "down32", "up", "mean")}
    site_d = f["site"][vi] - f["site"][ri]
    down_d = f["down32"][vi] - f["down32"][ri]
    mean_d = f["mean"][vi] - f["mean"][ri]
    local = np.hstack([site_d, down_d])
    return {
        "probe_local": local,                                            # change at / just after the site
        "probe_local_proj": np.hstack([site_d @ W.T, down_d @ W.T]),     # through BioReason's projection
        "probe_all": np.hstack([f["site"][vi], site_d, down_d, mean_d]),
        "probe_locus_only": f["up"][ri],                                 # no variant information at all
    }


def shallow_matrix(man: pd.DataFrame) -> np.ndarray:
    cols = [man.g_dlen.to_numpy(float), man.g_dlen.abs().to_numpy(float), man.g_del_len.to_numpy(float),
            man.g_ins_len.to_numpy(float), man.g_frameshift.astype(float).to_numpy()]
    oh = pd.get_dummies(man[["geom_class", "chrom"]].astype(str)).to_numpy(float)
    pos = man.pos.to_numpy(float)
    if man.source.iloc[0] == "brca1":           # position within the gene (domain proxy), binned
        oh = np.hstack([oh, pd.get_dummies((pos // 500).astype(int).astype(str)).to_numpy(float)])
    return np.column_stack(cols + [oh])


# ------------------------------------------------------------------------------------------ models

def _lr(Xtr, ytr, C=1.0):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, C=C, class_weight="balanced")).fit(Xtr, ytr)


def _gbm(Xtr, ytr):
    from sklearn.ensemble import HistGradientBoostingClassifier
    return HistGradientBoostingClassifier(class_weight="balanced", random_state=SEED).fit(Xtr, ytr)


def _oof(fit, X, y, groups, k=5):
    """Out-of-fold P(pathogenic) with folds grouped by cluster."""
    from sklearn.model_selection import GroupKFold
    oof = np.zeros(len(y))
    for tr, te in GroupKFold(k).split(X, y, groups):
        oof[te] = fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
    return oof


def _auc(y, s):
    return M._auc(np.asarray(s, float), np.asarray(y, bool), np.ones(len(y)))


def _frame(rows: pd.DataFrame, score: np.ndarray, thr: float) -> pd.DataFrame:
    pred = np.where(score >= thr, "pathogenic", "benign")
    return pd.DataFrame({"row_id": rows.row_id.to_numpy(), "gold_label": rows.label.to_numpy(),
                         "predicted_label": pred, "correct": pred == rows.label.to_numpy(),
                         "score": score, "text_group_id": rows.cluster.to_numpy()})


def evaluate_source(man: pd.DataFrame, E: dict, W: np.ndarray, n_boot: int) -> dict:
    tr_m, ev_m = man[man.role == "train_pool"].reset_index(drop=True), man[man.role == "eval"].reset_index(drop=True)
    groups = (tr_m.experiment if tr_m.source.iloc[0] == "brca1" else tr_m.gene).astype(str).to_numpy()
    ytr = (tr_m.label == "pathogenic").to_numpy(int)
    yev = (ev_m.label == "pathogenic").to_numpy(int)
    sc_tr, ri_tr, vi_tr = evo2_scores(tr_m, E)
    sc_ev, ri_ev, vi_ev = evo2_scores(ev_m, E)
    F_tr, F_ev = feature_sets(tr_m, E, ri_tr, vi_tr, W), feature_sets(ev_m, E, ri_ev, vi_ev, W)
    both = pd.concat([tr_m, ev_m], ignore_index=True)
    S_all = shallow_matrix(both)
    S_tr, S_ev = S_all[:len(tr_m)], S_all[len(tr_m):]

    scores_ev, cv = {}, {}
    # shallow
    for name, fit in (("shallow_lr", _lr), ("shallow_gbm", _gbm)):
        cv[name] = _auc(ytr, _oof(fit, S_tr, ytr, groups))
        scores_ev[name] = fit(S_tr, ytr).predict_proba(S_ev)[:, 1]
    # zero-shot Evo2 LLRs (lower LL under the variant -> more damaging; score = -LLR)
    for name in ("evo2_llr_full", "evo2_llr_aligned"):
        cv[name] = _auc(ytr, -sc_tr[name].to_numpy())
        scores_ev[name] = -sc_ev[name].to_numpy()
    # probes
    for name in F_tr:
        cv[name] = _auc(ytr, _oof(_lr, F_tr[name], ytr, groups))
        scores_ev[name] = _lr(F_tr[name], ytr).predict_proba(F_ev[name])[:, 1]
    # stacked: shallow + each LLR (its raw value is a feature)
    for name in ("evo2_llr_full", "evo2_llr_aligned"):
        X_tr = np.column_stack([S_tr, sc_tr[name].to_numpy()])
        X_ev = np.column_stack([S_ev, sc_ev[name].to_numpy()])
        cv[f"stacked_{name}"] = _auc(ytr, _oof(_gbm, X_tr, ytr, groups))
        scores_ev[f"stacked_{name}"] = _gbm(X_tr, ytr).predict_proba(X_ev)[:, 1]
    best_shallow = max(("shallow_lr", "shallow_gbm"), key=lambda k: cv[k])
    evo2_names = [k for k in cv if k.startswith(("evo2_", "probe_", "stacked_")) and k != "probe_locus_only"]
    chosen = max(evo2_names, key=lambda k: cv[k])

    # thresholds: probability models at 0.5 (balanced class weights); LLR scores at the train-pool value that
    # maximises balanced accuracy
    thr = {}
    for k in scores_ev:
        if k.startswith("evo2_llr"):
            s = -sc_tr[k].to_numpy()
            cand = np.quantile(s, np.linspace(0.02, 0.98, 97))
            ba = [np.mean([np.mean((s >= c)[ytr == 1]), np.mean((s < c)[ytr == 0])]) for c in cand]
            thr[k] = float(cand[int(np.argmax(ba))])
        else:
            thr[k] = 0.5
    rows = []
    frames = {k: _frame(ev_m, scores_ev[k], thr[k]) for k in scores_ev}
    for k, d in frames.items():
        ba = M.binary_bootstrap(d, "balanced_accuracy", n=n_boot)
        au = M.binary_bootstrap(d, "auroc", score_col="score", n=n_boot)
        rows.append({"predictor": k, "cv_auroc": round(cv[k], 4), "eval_auroc": au[0], "auroc_lo": au[1],
                     "auroc_hi": au[2], "eval_bal_acc": ba[0], "bal_acc_lo": ba[1], "bal_acc_hi": ba[2]})
    table = pd.DataFrame(rows).sort_values("cv_auroc", ascending=False)
    d_au = M.binary_bootstrap(frames[chosen], "auroc", score_col="score", db=frames[best_shallow], n=n_boot)
    d_ba = M.binary_bootstrap(frames[chosen], "balanced_accuracy", db=frames[best_shallow], n=n_boot)
    g1 = {"chosen_evo2_predictor": chosen, "best_shallow": best_shallow,
          "delta_auroc": d_au, "delta_bal_acc": d_ba,
          "passed": bool(d_au[0] >= G1_AUROC and d_ba[0] >= G1_BALACC and d_au[1] > 0 and d_ba[1] > 0)}
    strata = {}
    strat_col = np.where(ev_m.source == "brca1", ev_m.geom_class,
                         np.where(ev_m.g_frameshift, "frameshift", "in_frame_or_sub"))
    for s in sorted(set(strat_col)):
        m = strat_col == s
        if m.sum() >= 30 and 0 < yev[m].mean() < 1:
            strata[s] = {"n": int(m.sum()), "rate_pathogenic": round(float(yev[m].mean()), 3),
                         **{k: round(_auc(yev[m], scores_ev[k][m]), 4) for k in (best_shallow, chosen, "evo2_llr_aligned")}}
    return {"n_train": int(len(tr_m)), "n_eval": int(len(ev_m)), "table": table, "g1": g1, "strata": strata,
            "eval_scores": pd.DataFrame({"row_id": ev_m.row_id, **{k: v for k, v in scores_ev.items()}})}


def run(out: Path, feat_dir: Path, n_boot: int) -> dict:
    import torch
    man = B.load_manifest()
    E = load_evo2(feat_dir)
    st = torch.load(config.path("ckpts") / "bioreason-1.7b" / "dna_projection.pt", map_location="cpu")
    W = st["weight"].float().numpy()
    out.mkdir(parents=True, exist_ok=True)
    res, md = {}, ["# VEP host-side baselines and Gate G1\n"]
    for src in ("indel", "brca1"):
        r = evaluate_source(man[man.source == src].reset_index(drop=True), E, W, n_boot)
        r["table"].to_csv(out / f"table_{src}.csv", index=False)
        r["eval_scores"].to_parquet(out / f"eval_scores_{src}.parquet", index=False)
        res[src] = {k: v for k, v in r.items() if k not in ("table", "eval_scores")}
        md += [f"## {src} (train_pool {r['n_train']}, eval {r['n_eval']})\n", r["table"].round(3).to_markdown(index=False),
               f"\nG1: `{json.dumps(r['g1'])}`\n", f"Strata AUROC: `{json.dumps(r['strata'])}`\n"]
        print(src, json.dumps(res[src]["g1"]), flush=True)
    (out / "g1.json").write_text(json.dumps(res, indent=1, default=float))
    (out / "report.md").write_text("\n".join(md))
    print(f"-> {out / 'report.md'}")
    return res


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="results/vep_baselines")
    ap.add_argument("--features", default=None, help="default: <root>/evo2_vep")
    ap.add_argument("--n-boot", type=int, default=2000)
    a = ap.parse_args(argv)
    run(Path(a.out), Path(a.features) if a.features else config.path("root") / "evo2_vep", a.n_boot)


if __name__ == "__main__":
    main()
