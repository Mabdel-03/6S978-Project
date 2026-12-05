"""Probe study for bm-prot2text (bm.probe protocol): text / bio / joint probes fit on a seeded sample of the
Prot2Text-Data TRAIN split and evaluated on the eval proteins (test split, <= 1,021 aa, n = 3,917), next to
Prot2Text-V2's own descriptions parsed with the same target rules (targets.py).

Targets: `category` (12-way primary functional category; accuracy) and 16 binary classes (balanced accuracy;
AUROC for probes). Gold = the class the UniProt reference function text asserts.

Predictors (all fit on the train pool only; C chosen on a grouped 80/20 holdout of the pool, grouped by
protein name; then refit on the whole pool):
  name_rule    the target rules applied to the protein NAME (no learning)
  text         L2 logistic on sparse TF-IDF of the protein name (word 1-2-grams + char 3-5-grams) + taxon one-hot
               + name-rule indicators            <- "best text" unless text_full beats it
  text_full    same features, fit on the FULL 248k train split (stronger text reference; no bio counterpart)
  text_dense   300-d SVD of the TF-IDF + taxon one-hot (top 100) + name-rule indicators (dense; used in joint)
  bio          L2 logistic on the mean-pooled ESM2-3B output of Prot2Text-V2's own encoder (2,560-d)
  bio_adapter  same on the mean-pooled adapter output (4,096-d; what is spliced into the Llama prompt)
  joint        L2 logistic on [bio, text_dense]  (protocol concatenation)
  joint_stack  logistic stacker on [text logits, bio logits], stacker fit on the 20% holdout
  model_<cond> Prot2Text-V2's generated description in condition <cond>, parsed with targets.py
Also bio_shuf: the bio probe applied to embeddings of the seed-0 shuffled sequences.

    python -m dnaharness.bm.families.prot2text.probes fit      # CPU heavy (sbatch): writes R/bm/prot2text/probe_preds.parquet
    python -m dnaharness.bm.families.prot2text.probes report   # metrics + bootstrap CIs -> results/bm/prot2text/*.csv
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

from dnaharness.bm.families.prot2text import BM, RESULTS, RUNS
from dnaharness.bm.families.prot2text import targets as T

BIN = list(T.BINARY)
TARGETS = ["category"] + BIN
CS = (0.003, 0.03, 0.3, 3.0)
CS_WIDE = (0.0001, 0.0003, 0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 3.0, 30.0)
MODEL_CONDS = ["wt", "no_name_taxon", "shuf_seq", "no_name_taxon+shuf_seq", "shuf_seq.s1", "shuf_seq.s2",
               "no_name_taxon+shuf_seq.s1", "no_name_taxon+shuf_seq.s2"]


# --------------------------------------------------------------------------------------------- data
def load_manifest():
    man = pd.read_parquet(BM / "manifest.parquet")
    man["name_str"] = man.full_name.fillna("unknown").astype(str)
    man["taxon_str"] = man.taxon.fillna("unknown").astype(str)
    return man


def load_emb(name: str, ids) -> np.ndarray:
    z = np.load(Path(os.environ.get("P2T_EMB_DIR", BM / "emb")) / f"{name}.npz", allow_pickle=False)
    pos = {k: i for i, k in enumerate(z["ids"].astype(str))}
    return z["X"][[pos[i] for i in ids]].astype(np.float32)


def name_rule_feats(names) -> np.ndarray:
    rows = []
    for n in names:
        b = T.binary_labels(n)
        c = T.category(n)
        rows.append([b[k] for k in BIN] + [int(c == k) for k in T.CATEGORIES])
    return np.asarray(rows, np.float32)


def text_features(names_tr, tax_tr, names_te_list, tax_te_list, svd_dim=300, seed=0):
    """Sparse + dense text features; vectorisers fit on the train rows only."""
    import scipy.sparse as sp
    from sklearn.decomposition import TruncatedSVD
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.preprocessing import OneHotEncoder
    vw = TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=2, token_pattern=r"(?u)\b\w+\b",
                         sublinear_tf=True, lowercase=True)
    vc = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3, max_features=200000,
                         sublinear_tf=True, lowercase=True)
    oh = OneHotEncoder(handle_unknown="ignore", min_frequency=5)
    top = pd.Series(tax_tr).value_counts().index[:100]
    oh_top = OneHotEncoder(handle_unknown="ignore", categories=[list(top)])
    Wtr, Ctr = vw.fit_transform(names_tr), vc.fit_transform(names_tr)
    Otr = oh.fit_transform(np.asarray(tax_tr).reshape(-1, 1))
    Rtr = name_rule_feats(names_tr)
    svd = TruncatedSVD(svd_dim, random_state=seed).fit(sp.hstack([Wtr, Ctr]).tocsr())

    def build(names, tax):
        W, Cc = vw.transform(names), vc.transform(names)
        O = oh.transform(np.asarray(tax).reshape(-1, 1))
        Rr = name_rule_feats(names)
        Xs = sp.hstack([W, Cc, O, sp.csr_matrix(Rr)]).tocsr()
        Xd = np.hstack([svd.transform(sp.hstack([W, Cc]).tocsr()),
                        oh_top.fit(np.asarray(tax_tr).reshape(-1, 1)).transform(np.asarray(tax).reshape(-1, 1)).toarray(),
                        Rr]).astype(np.float32)
        return Xs, Xd
    out = [build(names_tr, tax_tr)] + [build(n, t) for n, t in zip(names_te_list, tax_te_list)]
    return out


# --------------------------------------------------------------------------------------------- fitting
def _lr(C, binary, sparse):
    from sklearn.linear_model import LogisticRegression
    return LogisticRegression(C=C, max_iter=1000 if sparse else 400, class_weight="balanced" if binary else None,
                              solver="lbfgs", tol=1e-3)


def _score(y, P, classes, binary):
    from sklearn.metrics import balanced_accuracy_score, log_loss
    if binary:
        return balanced_accuracy_score(y, classes[P.argmax(1)])
    return -log_loss(y, P, labels=classes)


def holdout_mask(names) -> np.ndarray:
    """Fixed grouped 20% holdout: crc32(lower(name)) % 5 == 0. The same proteins/names are held out in every
    feature set and in both train pools (60k sample and the full 248k split), so holdout predictions of
    different probes can be stacked."""
    import zlib
    return np.array([zlib.crc32(str(n).lower().encode()) % 5 == 0 for n in names])


def fit_select(Xtr, ytr, Xtes: List, binary: bool, hold, sparse=False, Cs=CS, Xhold_extra=None):
    """C chosen on the fixed holdout `hold` (bool mask over train rows); the model at the chosen C, fit on the
    non-holdout rows, also predicts `Xhold_extra` (holdout rows of another pool, for stacking). Then refit on all
    train rows. Returns (holdout proba, extra-holdout proba, [test proba...], classes, C)."""
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    a, b = np.where(~hold)[0], np.where(hold)[0]
    mk = (lambda C: _lr(C, binary, True)) if sparse else (lambda C: make_pipeline(StandardScaler(), _lr(C, binary, False)))
    best = (-np.inf, None, None, None)
    for C in Cs:
        m = mk(C).fit(Xtr[a], ytr[a])
        P = m.predict_proba(Xtr[b])
        sc = _score(ytr[b], P, m.classes_, binary)
        if sc > best[0]:
            best = (sc, C, P, m.predict_proba(Xhold_extra) if Xhold_extra is not None else None)
    _, C, Pho, Pex = best
    m = mk(C).fit(Xtr, ytr)
    return Pho, Pex, [m.predict_proba(X) for X in Xtes], m.classes_, C


def _logit(P):
    P = np.clip(P, 1e-6, 1 - 1e-6)
    return np.log(P)


def _stack(Zh, yh, Ze, binary):
    from sklearn.linear_model import LogisticRegression
    st = LogisticRegression(C=1.0, max_iter=3000, class_weight="balanced" if binary else None)
    st.fit(Zh, yh)
    return st.predict_proba(Ze), st.classes_


def _align(P, cl, classes):
    """Columns of P (classes cl) re-ordered to `classes` (missing -> 1e-6)."""
    out = np.full((len(P), len(classes)), 1e-6)
    for j, c in enumerate(cl):
        out[:, list(classes).index(c)] = P[:, j]
    return out


def fit(args):
    from joblib import Parallel, delayed
    def grid(x):   # "a,b,c" or "a:b:c" (colons survive sbatch --export)
        return tuple(float(c) for c in x.replace(":", ",").split(","))
    Cs = grid(args.cs) if args.cs else (CS_WIDE if args.wide else CS)
    Cs_sp = grid(args.cs_sparse) if args.cs_sparse else Cs
    Cs_de = grid(args.cs_dense) if args.cs_dense else Cs
    # per-target checkpoint (preemptable partitions): R/bm/prot2text/probe_cache/<out>/<target>.pkl
    import pickle
    cache = Path(os.environ.get("P2T_EMB_DIR", BM)) / "probe_cache" / (args.out or "default")
    cache.mkdir(parents=True, exist_ok=True)
    t00 = time.time()
    man = load_manifest()
    tr = man[man.split == "train"].reset_index(drop=True)
    emb_tr = ""                      # suffix of the train-side embedding files
    if args.pool == "full":
        # the whole 248k train split as the probe pool (needs embed.py --train-full); "text" is then the
        # full-split text probe, so the separate text_full stage is skipped
        full = pd.read_parquet(Path(os.environ["INPUT_USE_RESULTS_DIR"]) / "protein" / "prot2text_v2" / "data"
                               / "train.parquet")
        tg = pd.DataFrame([T.all_targets(f) for f in full.function])
        tr = pd.DataFrame({"item_id": full.accession.values, "name_str": full["Full Name"].fillna("unknown").astype(str),
                           "taxon_str": full.taxon.fillna("unknown").astype(str),
                           **{f"y_{c}": tg[c].values for c in tg.columns}})
        emb_tr = "_trainfull"
        args.no_text_full = True
    if args.n_train:
        tr = tr.iloc[:args.n_train]
    ev = man[(man.split == "eval") & man.within_1021].reset_index(drop=True)
    hold = holdout_mask(tr.name_str)
    (Xs_tr, Xd_tr), (Xs_ev, Xd_ev) = text_features(tr.name_str.values, tr.taxon_str.values,
                                                   [ev.name_str.values], [ev.taxon_str.values])
    print(f"text feats: sparse {Xs_tr.shape}, dense {Xd_tr.shape}; holdout {hold.mean():.3f} ({time.time() - t00:.0f}s)",
          flush=True)
    B = {"bio": (load_emb("p2t_esm_mean" + emb_tr, tr.item_id), load_emb("p2t_esm_mean", ev.item_id),
                 load_emb("p2t_esm_mean_shuf0", ev.item_id))}
    if not args.no_adapter:
        B["bio_adapter"] = (load_emb("p2t_adapter_mean" + emb_tr, tr.item_id), load_emb("p2t_adapter_mean", ev.item_id),
                            load_emb("p2t_adapter_mean_shuf0", ev.item_id))
    print(f"emb loaded ({time.time() - t00:.0f}s)", flush=True)

    # stage 1: text_full = TF-IDF text probe on the whole 248k train split; also predicts the 60k pool's
    # holdout rows (out of sample: the same names are held out of the full split) for stacking.
    full_res = {}
    if not args.no_text_full:
        full = pd.read_parquet(Path(os.environ["INPUT_USE_RESULTS_DIR"]) / "protein" / "prot2text_v2" / "data" / "train.parquet")
        if args.full_limit:
            full = full.iloc[:args.full_limit].reset_index(drop=True)
        full["name_str"] = full["Full Name"].fillna("unknown").astype(str)
        full["taxon_str"] = full.taxon.fillna("unknown").astype(str)
        tg = pd.DataFrame([T.all_targets(f) for f in full.function])
        fhold = holdout_mask(full.name_str)
        (Fs_tr, _), (Fs_ev, _), (Fs_ph, _) = text_features(
            full.name_str.values, full.taxon_str.values, [ev.name_str.values, tr.name_str.values[hold]],
            [ev.taxon_str.values, tr.taxon_str.values[hold]], svd_dim=8)
        print(f"text_full feats {Fs_tr.shape} ({time.time() - t00:.0f}s)", flush=True)

        def onefull(target):
            t0 = time.time()
            binary = target != "category"
            _, Pph, (P,), cl, C = fit_select(Fs_tr, tg[target].values, [Fs_ev], binary, fhold, sparse=True, Cs=Cs_sp,
                                             Xhold_extra=Fs_ph)
            print(f"  text_full {target}: {time.time() - t0:.0f}s C={C}", flush=True)
            return target, (P, Pph, cl, C)
        full_res = dict(Parallel(n_jobs=args.jobs, backend="loky")(delayed(onefull)(t) for t in TARGETS))

    def one(target):
        cf = cache / f"{target}.pkl"
        if cf.exists():
            return target, pickle.load(open(cf, "rb"))
        res = _one(target)
        tmp = cf.with_suffix(".tmp")
        pickle.dump(res, open(tmp, "wb"))
        os.replace(tmp, cf)
        return target, res

    def _one(target):
        t0 = time.time()
        ytr = tr[f"y_{target}"].values
        yh = ytr[hold]
        binary = target != "category"
        out = {}
        Ph_t, _, (Pe_t,), cl_t, Ct = fit_select(Xs_tr, ytr, [Xs_ev], binary, hold, sparse=True, Cs=Cs_sp)
        out["text"] = (Pe_t, cl_t, Ct)
        if not args.no_concat:
            _, _, (Pe_td,), cl_td, Ctd = fit_select(Xd_tr, ytr, [Xd_ev], binary, hold, Cs=Cs_de)
            out["text_dense"] = (Pe_td, cl_td, Ctd)
        classes = np.unique(ytr)
        for bname, (Btr, Bev, Bsh) in B.items():
            Ph_b, _, (Pe_b, Pe_bs), cl_b, Cb = fit_select(Btr, ytr, [Bev, Bsh], binary, hold, Cs=Cs_de)
            out[bname] = (Pe_b, cl_b, Cb)
            out[f"{bname}_shuf"] = (Pe_bs, cl_b, Cb)
            sfx = "" if bname == "bio" else "_adapter"
            if bname == "bio" and not args.no_concat:
                J_tr, J_ev = np.hstack([Btr, Xd_tr]), np.hstack([Bev, Xd_ev])
                _, _, (Pe_j,), cl_j, Cj = fit_select(J_tr, ytr, [J_ev], binary, hold, Cs=Cs_de)
                out["joint"] = (Pe_j, cl_j, Cj)
            # stacks on holdout log-probabilities: [text(60k pool), bio] and [text_full(248k), bio]
            P, cl = _stack(np.hstack([_logit(_align(Ph_t, cl_t, classes)), _logit(_align(Ph_b, cl_b, classes))]), yh,
                           np.hstack([_logit(_align(Pe_t, cl_t, classes)), _logit(_align(Pe_b, cl_b, classes))]), binary)
            out[f"joint_stack{sfx}"] = (P, cl, 1.0)
            if target in full_res:
                Pf, Pph, cl_f, _ = full_res[target]
                P, cl = _stack(np.hstack([_logit(_align(Pph, cl_f, classes)), _logit(_align(Ph_b, cl_b, classes))]), yh,
                               np.hstack([_logit(_align(Pf, cl_f, classes)), _logit(_align(Pe_b, cl_b, classes))]),
                               binary)
                out[f"joint_full{sfx}"] = (P, cl, 1.0)
                # control: the same stacker with the bio logits replaced by the shuffled-sequence bio logits on
                # the eval side is not meaningful (train side intact); instead report text_full re-calibrated
                # by the stacker alone, so joint_full - text_full_stacked isolates the bio contribution.
                if bname == "bio":
                    P, cl = _stack(_logit(_align(Pph, cl_f, classes)), yh, _logit(_align(Pf, cl_f, classes)), binary)
                    out["text_full_stacked"] = (P, cl, 1.0)
        print(f"  {target}: {time.time() - t0:.0f}s " + " ".join(f"{k}:C={v[2]}" for k, v in out.items()), flush=True)
        return out

    res = Parallel(n_jobs=args.jobs, backend="loky")(delayed(one)(t) for t in TARGETS)
    rows = {"item_id": ev.item_id.values}
    chosen = {}
    for target, out in res:
        if target in full_res:
            Pf, _, cl_f, Cf = full_res[target]
            out["text_full"] = (Pf, cl_f, Cf)
        for pred, (P, cl, C) in out.items():
            chosen[f"{pred}|{target}"] = C
            rows[f"{pred}|{target}"] = cl[P.argmax(1)]
            if len(cl) == 2:
                rows[f"{pred}|{target}|p1"] = P[:, 1]
    df = pd.DataFrame(rows)
    nr = pd.DataFrame([T.all_targets(n) for n in ev.name_str])
    for t in TARGETS:
        df[f"name_rule|{t}"] = nr[t].values
    out = Path(os.environ.get("P2T_EMB_DIR", BM)) / (args.out or ("probe_preds.parquet" if not args.n_train
                                                                 else f"probe_preds.n{args.n_train}.parquet"))
    with open(str(out) + ".C.json", "w") as fh:
        json.dump(chosen, fh, indent=1)
    df.to_parquet(out, index=False)
    print(f"wrote {out} ({time.time() - t00:.0f}s)", flush=True)


# --------------------------------------------------------------------------------------------- report
def model_preds(conds=MODEL_CONDS) -> Dict[str, pd.DataFrame]:
    """Parsed targets of Prot2Text-V2 generations per condition, indexed by protein item_id."""
    idx = {}
    for line in open(Path(os.environ.get("DNAH_ROOT", "/orcd/data/lhtsai/001/mabdel03/6S978")) / "datasets"
                     / "bm-prot2text" / "_meta" / "index.jsonl"):
        d = json.loads(line)
        idx[d["task_name"]] = d
    out = {}
    for c in conds + ["conf_seqA_nameB"]:
        rows = []
        files = sorted((RUNS / c).glob("answers*.jsonl")) if (RUNS / c).exists() else []
        for line in (l for p in files for l in open(p)):
            if not line.strip():
                continue
            a = json.loads(line)
            ix = idx[a["task_name"]]
            r = {"item_id": ix["item_id"], **T.all_targets(a["answer"] or "")}
            if "name_source" in ix:
                r["name_source"] = ix["name_source"]
            rows.append(r)
        if rows:
            out[c] = pd.DataFrame(rows).drop_duplicates("item_id").set_index("item_id")
    return out


def _boot_idx(n, B=2000, seed=0):
    return np.random.default_rng(seed).integers(0, n, (B, n))


def bal_acc_vec(y, p, I):
    """balanced accuracy for each bootstrap row of index matrix I (B x n); y, p boolean arrays."""
    yy, pp = y[I], p[I]
    pos = yy.sum(1)
    neg = (~yy).sum(1)
    tpr = (yy & pp).sum(1) / np.maximum(pos, 1)
    tnr = (~yy & ~pp).sum(1) / np.maximum(neg, 1)
    return 0.5 * (tpr + tnr)


def metric_point(y, p, binary):
    if binary:
        y, p = y.astype(bool), p.astype(bool)
        return 0.5 * ((y & p).sum() / max(y.sum(), 1) + (~y & ~p).sum() / max((~y).sum(), 1))
    return float((y == p).mean())


def report(args):
    from sklearn.metrics import f1_score, roc_auc_score
    man = load_manifest()
    ev = man[(man.split == "eval") & man.within_1021].set_index("item_id")
    pp = pd.read_parquet(BM / args.preds).set_index("item_id")
    if args.extra:
        ex_ = pd.read_parquet(BM / args.extra).set_index("item_id").reindex(pp.index)
        ex_.columns = [c.split("|")[0] + "_fp|" + "|".join(c.split("|")[1:]) for c in ex_.columns]
        pp = pd.concat([pp, ex_[[c for c in ex_.columns if not c.startswith("name_rule")]]], axis=1)
    # retrieval baselines (retrieval.py): the copied train function text, parsed with the same rules
    rp = BM / "retrieval.parquet"
    if rp.exists():
        rt = pd.read_parquet(rp).set_index("item_id").reindex(pp.index)
        add = {}
        for k in ("text_full", "text", "bio", "joint"):
            tg = pd.DataFrame([T.all_targets(x) for x in rt[f"ret_{k}"]], index=rt.index)
            for t in TARGETS:
                add[f"ret_{k}|{t}"] = tg[t].values
        pp = pd.concat([pp, pd.DataFrame(add, index=pp.index)], axis=1)
    mp = model_preds()
    ids = list(pp.index)
    for c, d in mp.items():
        if c.startswith("conf"):
            continue
        ids = [i for i in ids if i in d.index]
    if len(ids) < len(pp):
        print(f"restricting to {len(ids)} items with every model condition", flush=True)
    preds = sorted({c.split("|")[0] for c in pp.columns})
    conds = [c for c in mp if not c.startswith("conf")]
    subsets = {"all": np.ones(len(ids), bool),
               "name_unseen_in_train": ~ev.loc[ids, "full_name"].fillna("").str.lower().isin(
                   set(pd.read_parquet(Path(os.environ["INPUT_USE_RESULTS_DIR"]) / "protein" / "prot2text_v2" / "data"
                                       / "train.parquet")["Full Name"].dropna().str.lower())).values,
               "uninformative_name": ev.loc[ids, "uninformative_name"].values.astype(bool)}
    rows, deltas, matched = [], [], []
    for sname, mask in subsets.items():
        sid = [i for i, m in zip(ids, mask) if m]
        n = len(sid)
        if n < 20:
            continue
        I = _boot_idx(n)
        P = {}
        for t in TARGETS:
            binary = t != "category"
            y = ev.loc[sid, f"y_{t}"].values
            cand = {p: pp.loc[sid, f"{p}|{t}"].values for p in preds if f"{p}|{t}" in pp.columns}
            cand.update({f"model_{c}": mp[c].loc[sid, t].values for c in conds})
            for name, pr in cand.items():
                if binary:
                    yb, pb = y.astype(bool), pr.astype(bool)
                    bs = bal_acc_vec(yb, pb, I)
                    extra = {"f1": f1_score(yb, pb, zero_division=0), "pred_rate": pb.mean()}
                    if f"{name}|{t}|p1" in pp.columns:
                        try:
                            extra["auroc"] = roc_auc_score(yb, pp.loc[sid, f"{name}|{t}|p1"].values)
                        except ValueError:
                            extra["auroc"] = np.nan
                else:
                    corr = (y == pr).astype(float)
                    bs = corr[I].mean(1)
                    extra = {}
                P[(t, name)] = bs
                rows.append({"subset": sname, "target": t, "predictor": name, "n": n,
                             "metric": "bal_acc" if binary else "acc", "value": metric_point(y, pr, binary),
                             "ci_lo": np.quantile(bs, .025), "ci_hi": np.quantile(bs, .975),
                             "prevalence": float(np.mean(y.astype(bool))) if binary else np.nan, **extra})
            if binary and "model_wt" in cand:
                # operating-point-free comparison: probe TPR at the model's own FPR (ROC interpolation)
                from sklearn.metrics import roc_curve
                yb, mb = y.astype(bool), cand["model_wt"].astype(bool)
                m_tpr, m_fpr = (yb & mb).sum() / max(yb.sum(), 1), (~yb & mb).sum() / max((~yb).sum(), 1)
                for name in ("text", "text_full", "text_full_stacked", "bio", "bio_adapter", "joint", "joint_stack",
                             "joint_full", "joint_full_adapter", "text_fp", "bio_fp", "bio_adapter_fp", "joint_fp",
                             "joint_stack_fp", "joint_stack_adapter_fp"):
                    if f"{name}|{t}|p1" not in pp.columns:
                        continue
                    if yb.all() or (~yb).all():
                        continue
                    fpr, tpr, _ = roc_curve(yb, pp.loc[sid, f"{name}|{t}|p1"].values)
                    matched.append({"subset": sname, "target": t, "predictor": name, "model_wt_fpr": m_fpr,
                                    "model_wt_tpr": m_tpr, "probe_tpr_at_model_fpr": float(np.interp(m_fpr, fpr, tpr))})
        # macro over binary targets
        names = sorted({k[1] for k in P})
        for name in names:
            if all((t, name) in P for t in BIN):
                P[("macro_bin", name)] = np.mean([P[(t, name)] for t in BIN], 0)
                pt = np.mean([r["value"] for r in rows if r["subset"] == sname and r["predictor"] == name
                              and r["target"] in BIN])
                rows.append({"subset": sname, "target": "macro_bin", "predictor": name, "n": n, "metric": "bal_acc",
                             "value": pt, "ci_lo": np.quantile(P[("macro_bin", name)], .025),
                             "ci_hi": np.quantile(P[("macro_bin", name)], .975)})
        # paired contrasts (same bootstrap rows -> paired)
        best_text = {}
        for t in TARGETS + ["macro_bin"]:
            tv = {k: [r["value"] for r in rows if r["subset"] == sname and r["target"] == t and r["predictor"] == k]
                  for k in ("text", "text_full", "text_full_stacked", "text_dense", "name_rule", "ret_text_full",
                            "ret_text", "text_fp")}
            best_text[t] = max((v[0], k) for k, v in tv.items() if v)[1]
        contrasts = [("joint", "text"), ("joint_stack", "text"), ("joint_full", "text_full"),
                     ("joint_full", "text_full_stacked"), ("joint_full_adapter", "text_full"),
                     ("joint_full", "BEST_TEXT"), ("joint_stack", "BEST_TEXT"), ("bio", "text"), ("bio", "text_full"),
                     ("joint_full", "model_wt"), ("joint_stack", "model_wt"), ("BEST_TEXT", "model_wt"),
                     ("bio", "model_wt"), ("model_wt", "model_shuf_seq"),
                     ("model_no_name_taxon", "model_no_name_taxon+shuf_seq"), ("model_wt", "model_no_name_taxon"),
                     ("bio", "model_no_name_taxon"), ("bio_adapter", "model_no_name_taxon"), ("bio", "bio_shuf"),
                     ("bio_adapter", "bio"), ("model_shuf_seq", "bio_shuf"), ("ret_joint", "ret_text"),
                     ("ret_text_full", "model_wt"), ("ret_bio", "model_no_name_taxon"),
                     # full 248k train pool (embed.py --train-full; probes fit --pool full; report --extra)
                     ("joint_fp", "text_fp"), ("joint_stack_fp", "text_fp"), ("joint_stack_adapter_fp", "text_fp"),
                     ("joint_stack_fp", "BEST_TEXT"), ("joint_stack_adapter_fp", "BEST_TEXT"),
                     ("joint_fp", "BEST_TEXT"), ("joint_stack_fp", "model_wt"), ("joint_stack_adapter_fp", "model_wt"),
                     ("bio_fp", "model_no_name_taxon"), ("bio_adapter_fp", "model_no_name_taxon"),
                     ("bio_fp", "bio"), ("model_wt", "BEST_TEXT"), ("joint_full_adapter", "model_wt"),
                     ("joint_full_adapter", "BEST_TEXT"), ("joint_stack_adapter_fp", "text_full"),
                     ("joint_stack_fp", "text_full")]
        for t in TARGETS + ["macro_bin"]:
            for a_, b_ in contrasts:
                a2 = best_text[t] if a_ == "BEST_TEXT" else a_
                b2 = best_text[t] if b_ == "BEST_TEXT" else b_
                if (t, a2) not in P or (t, b2) not in P:
                    continue
                d = P[(t, a2)] - P[(t, b2)]
                va = [r["value"] for r in rows if r["subset"] == sname and r["target"] == t and r["predictor"] == a2][0]
                vb = [r["value"] for r in rows if r["subset"] == sname and r["target"] == t and r["predictor"] == b2][0]
                deltas.append({"subset": sname, "target": t, "a": a2, "b": b2, "label": f"{a_} - {b_}",
                               "delta": va - vb, "ci_lo": np.quantile(d, .025), "ci_hi": np.quantile(d, .975), "n": n})
    RESULTS.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(RESULTS / "probe_metrics.csv", index=False)
    pd.DataFrame(deltas).to_csv(RESULTS / "probe_contrasts.csv", index=False)
    pd.DataFrame(matched).to_csv(RESULTS / "probe_matched_fpr.csv", index=False)
    # conflict: does the conflict description's category follow the sequence (A) or the name (B)?
    if "conf_seqA_nameB" in mp:
        cf = mp["conf_seqA_nameB"]
        allm = man.set_index("item_id")
        rec = []
        for t in ["category"] + BIN:
            a_ = allm.loc[cf.index, f"y_{t}"].values
            b_ = allm.loc[cf.name_source, f"y_{t}"].values
            p_ = cf[t].values
            diff = a_ != b_
            rec.append({"target": t, "n_conf": len(cf), "n_discordant_gold": int(diff.sum()),
                        "follow_seq_A": float((p_[diff] == a_[diff]).mean()) if diff.any() else np.nan,
                        "follow_name_B": float((p_[diff] == b_[diff]).mean()) if diff.any() else np.nan})
        pd.DataFrame(rec).to_csv(RESULTS / "conflict_targets.csv", index=False)
    print(pd.DataFrame(rows).query("subset == 'all' and target in ['category', 'macro_bin']")
          [["target", "predictor", "value", "ci_lo", "ci_hi"]].to_string(index=False))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["fit", "report"])
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--n-train", type=int, default=0)
    ap.add_argument("--no-adapter", action="store_true")
    ap.add_argument("--no-text-full", action="store_true")
    ap.add_argument("--wide", action="store_true", help="wider C grid (CS_WIDE)")
    ap.add_argument("--full-limit", type=int, default=0, help="(debug) first N rows of the full train split")
    ap.add_argument("--pool", default="sample", choices=["sample", "full"],
                    help="probe train pool: the 60k manifest sample, or the full 248k train split")
    ap.add_argument("--cs", default="", help="comma-separated C grid (overrides --wide)")
    ap.add_argument("--cs-sparse", default="", help="C grid for the sparse text probe (default: --cs/--wide)")
    ap.add_argument("--cs-dense", default="", help="C grid for dense (bio, text_dense, joint) probes")
    ap.add_argument("--no-concat", action="store_true", help="skip text_dense and the concatenated joint")
    ap.add_argument("--extra", default="", help="(report) another probe_preds file; its columns are added with "
                                                 "predictor suffix _fp")
    ap.add_argument("--out", default="", help="output parquet name under R/bm/prot2text")
    ap.add_argument("--preds", default="probe_preds.parquet", help="(report) which probe_preds file to read")
    a = ap.parse_args(argv)
    fit(a) if a.what == "fit" else report(a)


if __name__ == "__main__":
    main()
