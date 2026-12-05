"""bm-goprot probes: how much GO / property signal ESM3 carries beyond the text BioReason-Pro also gets.

(a) `family`  BioMirage B.3.2 within-family probes, exactly their protocol (StandardScaler + L2 logistic
    regression at the library default C=1, 5 folds grouped by InterPro family, AUROC within each family,
    families averaged with equal weight, family-bootstrap CIs), on
      bio:   ESM3 layer-37 mean over all L+2 positions (raw_all_mean), the RL projection (rl_all_mean),
             and BioMirage's protein_family_probe feature (residue mean || max)
      text:  InterPro2GO rule (an InterPro entry of the protein maps to the readout term or a descendant),
             GO-GPT rule (GO-GPT's speculations contain the readout term or a descendant), and a text
             probe on InterPro multi-hot + GO-GPT (propagated) multi-hot + both rules
      joint: bio + text-probe features
    next to BioReason-Pro's own property calls on the same proteins (wt, shuf_esm3, no_text, ...).
    resid = joint - best text, per family, family bootstrap.
(b) `go`  per-term probes for ~300 GO terms (100 per aspect, 40+ train positives, prevalence <= 25%) trained
    on the reviewed human proteome minus every eval protein (GOA curated labels, propagated), scored on
    the 1,500 proteome eval proteins and the temporal holdout: text (InterPro + InterPro2GO + GO-GPT
    multi-hot), bio (ESM3), joint; per-term AUROC and protein-centric IA-weighted F_max restricted to
    those terms, with BioReason-Pro's and GO-GPT's binary predictions on the same scale.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from dnaharness.bm.families.goprot import common as G  # noqa: E402

G.use_bio_mirage()

from dnaharness.bm.families.goprot import analysis as AN  # noqa: E402


# ----------------------------------------------------------------------------------------- loaders
def load_emb(feats=("raw_all_mean", "rl_all_mean", "raw_body_mean", "raw_body_max")):
    ids, X = [], defaultdict(list)
    for p in sorted(G.EMB.glob("esm3_*.part*.npz")):
        z = np.load(p)
        ids += z["ids"].tolist()
        for f in feats:
            X[f].append(z[f])
    X = {f: np.concatenate(v) for f, v in X.items()}
    pos = {}
    for i, k in enumerate(ids):
        pos.setdefault(k, i)
    return pos, X


def load_gogpt_terms():
    out = {}
    for p in sorted((G.FAM / "gogpt").glob("gogpt_*.jsonl")):
        for l in open(p):
            if l.strip():
                d = json.loads(l)
                out[d["key"]] = sorted({t for v in (d.get("terms") or {}).values() for t in v})
    return out


def load_interpro2go():
    m = defaultdict(set)
    for l in open(G.RAW / "interpro2go"):
        if l.startswith("InterPro:"):
            ipr = l.split()[0].split(":")[1]
            m[ipr].add(l.rstrip().rsplit(" ; ", 1)[1])
    return m


def interpro_ids(acc, ip_cache, fallback=None):
    if acc in ip_cache:
        return sorted({e["interpro_id"] for e in ip_cache[acc]})
    return sorted(fallback or [])


def multihot(lists, vocab):
    ix = {t: i for i, t in enumerate(vocab)}
    X = np.zeros((len(lists), len(vocab)), np.float32)
    for r, l in enumerate(lists):
        for t in l:
            j = ix.get(t)
            if j is not None:
                X[r, j] = 1
    return X


def vocab_of(lists, min_count):
    c = defaultdict(int)
    for l in lists:
        for t in set(l):
            c[t] += 1
    return sorted(t for t, n in c.items() if n >= min_count)


# ----------------------------------------------------------------------------------------- (a) family
def probe_scores(X, y, g, C=1.0, folds=5):
    """BioMirage protein_family_table.probe_scores (same folds, scaler, solver settings)."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold
    from sklearn.preprocessing import StandardScaler
    s = np.full(len(y), np.nan)
    for tr, te in GroupKFold(n_splits=min(folds, len(set(g)))).split(X, y, g):
        sc = StandardScaler().fit(X[tr])
        clf = LogisticRegression(max_iter=5000, C=C).fit(sc.transform(X[tr]), y[tr])
        s[te] = clf.predict_proba(sc.transform(X[te]))[:, 1]
    return s


def probe_scores_cv(X, y, g, folds=5, Cs=(0.001, 0.01, 0.1, 1.0)):
    """Same folds, C chosen by inner grouped CV on each training fold (bm.probe.fit_predict)."""
    from sklearn.model_selection import GroupKFold
    from dnaharness.bm.probe import fit_predict
    s = np.full(len(y), np.nan)
    for tr, te in GroupKFold(n_splits=min(folds, len(set(g)))).split(X, y, g):
        P, cl, _ = fit_predict(X[tr], y[tr], X[te], Cs=Cs, groups_tr=g[tr])
        s[te] = P[:, list(cl).index(1)]
    return s


def mlp_scores(X, y, g, folds=5):
    """Small MLP (sklearn, 1 hidden layer of 256, L2 1e-2, early stopping) with the same grouped folds."""
    from sklearn.model_selection import GroupKFold
    from sklearn.neural_network import MLPClassifier
    from sklearn.preprocessing import StandardScaler
    out = np.full(len(y), np.nan)
    for tr, te in GroupKFold(n_splits=min(folds, len(set(g)))).split(X, y, g):
        sc = StandardScaler().fit(X[tr])
        m = MLPClassifier(hidden_layer_sizes=(256,), alpha=1e-2, early_stopping=True, max_iter=500,
                          random_state=0).fit(sc.transform(X[tr]), y[tr])
        out[te] = m.predict_proba(sc.transform(X[te]))[:, 1]
    return out


def cmd_family(a):
    dag = AN._dag()
    man = pd.read_parquet(G.MANIFEST)
    man = man[man.subsets.map(lambda s: "family" in list(s))]
    ip_cache = json.load(open(G.INTERPRO_CACHE))
    i2g = load_interpro2go()
    gg = load_gogpt_terms()
    pos, E = load_emb()
    rows = []
    for r in man.itertuples():
        specs, fam, lab = json.loads(r.specs), json.loads(r.family), json.loads(r.label)
        for cat, y in lab.items():
            rows.append({"cat": cat, "acc": r.accession, "y": int(y), "fam": fam[cat], "spec": specs[cat],
                         "seq": r.sequence, "organism": r.organism})
    df = pd.DataFrame(rows)
    df["ip"] = [interpro_ids(x, ip_cache) for x in df.acc]
    df["gg"] = [gg.get(G.seq_key(s, o), []) for s, o in zip(df.seq, df.organism)]
    df["gg_prop"] = [sorted(dag.propagate(set(x))) for x in df.gg]
    df["i2g_prop"] = [sorted(dag.propagate({t for i in ip for t in i2g.get(i, ())})) for ip in df.ip]

    def readout(spec):
        return spec.get("require") or spec.get("forbid")

    df["rule_i2g"] = [float(any(dag.any_under(set(t), x) for x in readout(s))) for t, s in zip(df.i2g_prop, df.spec)]
    df["rule_gg"] = [float(any(dag.any_under(set(t), x) for x in readout(s))) for t, s in zip(df.gg_prop, df.spec)]
    missing = [k for k in df.seq if G.emb_key(k) not in pos]
    if missing:
        raise SystemExit(f"{len(missing)} family proteins lack ESM3 features")
    for f in ("raw_all_mean", "rl_all_mean"):
        df[f] = list(E[f][[pos[G.emb_key(s)] for s in df.seq]])
    df["raw_body_meanmax"] = [np.concatenate([E["raw_body_mean"][pos[G.emb_key(s)]],
                                              E["raw_body_max"][pos[G.emb_key(s)]]]) for s in df.seq]
    # model calls (asserted property) from the scored native runs
    model_cols = []
    for m in a.models:
        pr = G.RESULTS / f"{m}.property_rows.csv"
        if not pr.exists():
            print(f"[family] no {pr}; run analysis score first")
            continue
        p = pd.read_csv(pr)
        cols = [c for c in AN.PROTEIN_CONDS if c in p.columns]
        p = p.rename(columns={c: f"{m}:{c}" for c in cols})
        df = df.merge(p[["cat", "acc"] + [f"{m}:{c}" for c in cols]], on=["cat", "acc"], how="left")
        model_cols += [f"{m}:{c}" for c in cols]

    res, per_family = [], []
    for cat in G.PROPERTY_CATS:
        s = df[df.cat == cat].reset_index(drop=True)
        y, g = s.y.values, s.fam.values
        ipv, ggv = vocab_of(s.ip, 2), vocab_of(s.gg_prop, 3)
        T = np.hstack([multihot(s.ip, ipv), multihot(s.gg_prop, ggv), s[["rule_i2g", "rule_gg"]].values])
        bio = {f: np.stack(s[f].values) for f in ("raw_all_mean", "rl_all_mean", "raw_body_meanmax")}
        orgs = sorted(set(s.organism))
        TI = np.hstack([multihot(s.ip, ipv), s[["rule_i2g"]].values,
                        multihot([[o] for o in s.organism], orgs)])   # InterPro-only text (+ organism)
        scores = {"text: InterPro2GO rule": s.rule_i2g.values, "text: GO-GPT rule": s.rule_gg.values}
        for tag, fn in (("", probe_scores), (" [inner-CV C]", probe_scores_cv)):
            scores[f"text probe{tag}"] = fn(T, y, g)
            scores[f"text_ip probe{tag}"] = fn(TI, y, g)
            for f, X in bio.items():
                scores[f"bio {f}{tag}"] = fn(X, y, g)
                scores[f"joint {f}{tag}"] = fn(np.hstack([X, T]), y, g)
                scores[f"joint_ip {f}{tag}"] = fn(np.hstack([X, TI]), y, g)
        scores["mlp joint_ip raw_body_meanmax"] = mlp_scores(np.hstack([bio["raw_body_meanmax"], TI]), y, g)
        scores["mlp bio raw_body_meanmax"] = mlp_scores(bio["raw_body_meanmax"], y, g)
        for c in model_cols:
            if s[c].notna().mean() >= 0.95:      # a few unfinished items are dropped from that arm only
                scores[c] = s[c].values
        fam_auc = {k: AN.within_family_auroc(v, y, g) for k, v in scores.items()}
        for k, d in fam_auc.items():
            for f, v in d.items():
                per_family.append({"cat": cat, "arm": k, "family": f, "auroc": v})
        print(f"[family] {cat}: {len(s)} proteins, {len(set(g))} families, text dims {T.shape[1]}", flush=True)
    pf = pd.DataFrame(per_family)
    pf.to_csv(G.RESULTS / "probe_family_perfamily.csv", index=False)
    # per property and pooled (families of the three properties together, as BioMirage's pooled number)
    for cat in G.PROPERTY_CATS + ["ALL"]:
        sub = pf if cat == "ALL" else pf[pf.cat == cat]
        for arm, g in sub.groupby("arm"):
            lo, hi = AN.family_ci(g.auroc.values)
            res.append({"property": cat, "arm": arm, "n_families": len(g), "within_family_auroc": g.auroc.mean(),
                        "ci_lo": lo, "ci_hi": hi})
    rt = pd.DataFrame(res)
    # residuals: joint - best text arm (chosen on the same data: favours text), paired over families
    pairs = []
    text_arms = ["text: InterPro2GO rule", "text: GO-GPT rule", "text probe"]
    ip_arms = ["text: InterPro2GO rule", "text_ip probe", "text_ip probe [inner-CV C]"]
    for cat in G.PROPERTY_CATS + ["ALL"]:
        sub = pf if cat == "ALL" else pf[pf.cat == cat]
        wide = sub.pivot_table(index=["cat", "family"], columns="arm", values="auroc")
        best_text = max(text_arms, key=lambda t: wide[t].mean())
        for other in ["joint raw_all_mean", "joint rl_all_mean", "joint raw_body_meanmax", "bio raw_all_mean",
                      "bio rl_all_mean", "joint raw_all_mean [inner-CV C]", "joint raw_body_meanmax [inner-CV C]",
                      "joint rl_all_mean [inner-CV C]", "bio raw_body_meanmax [inner-CV C]"] + \
                [c for c in model_cols if c in wide.columns]:
            if other not in wide.columns:
                continue
            d = (wide[other] - wide[best_text]).dropna().values
            lo, hi = AN.family_ci(d)
            pairs.append({"property": cat, "arm": other, "minus": best_text, "delta": d.mean(), "ci_lo": lo,
                          "ci_hi": hi, "n_families": len(d)})
        for m in model_cols:
            if m not in wide.columns:
                continue
            for j in ("joint raw_all_mean", "bio raw_all_mean", "bio raw_body_meanmax [inner-CV C]",
                      "joint raw_body_meanmax [inner-CV C]"):
                d = (wide[j] - wide[m]).dropna().values
                lo, hi = AN.family_ci(d)
                pairs.append({"property": cat, "arm": j, "minus": m, "delta": d.mean(), "ci_lo": lo, "ci_hi": hi,
                              "n_families": len(d)})
        # InterPro-only framing (BioReason-Pro without GO-GPT): residual over the best InterPro-only arm
        best_ip = max([t for t in ip_arms if t in wide.columns], key=lambda t: wide[t].mean())
        for other in ["joint_ip raw_all_mean", "joint_ip rl_all_mean", "joint_ip raw_body_meanmax",
                      "joint_ip raw_all_mean [inner-CV C]", "joint_ip raw_body_meanmax [inner-CV C]",
                      "bio raw_all_mean", "bio raw_body_meanmax [inner-CV C]", "mlp joint_ip raw_body_meanmax",
                      "mlp bio raw_body_meanmax"] + [c for c in model_cols if c.endswith(":no_gogpt") or
                                                     c.endswith(":no_gogpt_shuf_esm3")]:
            if other not in wide.columns:
                continue
            d = (wide[other] - wide[best_ip]).dropna().values
            lo, hi = AN.family_ci(d)
            pairs.append({"property": cat, "arm": other, "minus": best_ip, "delta": d.mean(), "ci_lo": lo,
                          "ci_hi": hi, "n_families": len(d)})
        for m in [c for c in model_cols if c.endswith(":no_gogpt")]:
            for j in ("joint_ip raw_all_mean", "joint_ip raw_body_meanmax [inner-CV C]", "mlp joint_ip raw_body_meanmax"):
                if j in wide.columns:
                    d = (wide[j] - wide[m]).dropna().values
                    lo, hi = AN.family_ci(d)
                    pairs.append({"property": cat, "arm": j, "minus": m, "delta": d.mean(), "ci_lo": lo,
                                  "ci_hi": hi, "n_families": len(d)})
        for m in sorted({c.split(":")[0] for c in model_cols}):
            for x, y in (("wt", "shuf_esm3"), ("no_text", "no_text_shuf_esm3"), ("wt", "no_text"),
                         ("no_gogpt", "no_gogpt_shuf_esm3"), ("wt", "no_gogpt")):
                cx, cy = f"{m}:{x}", f"{m}:{y}"
                if cx in wide.columns and cy in wide.columns:
                    d = (wide[cx] - wide[cy]).dropna().values
                    lo, hi = AN.family_ci(d)
                    pairs.append({"property": cat, "arm": cx, "minus": cy, "delta": d.mean(), "ci_lo": lo,
                                  "ci_hi": hi, "n_families": len(d)})
    dt = pd.DataFrame(pairs)
    rt.to_csv(G.RESULTS / "probe_family.csv", index=False)
    dt.to_csv(G.RESULTS / "probe_family_deltas.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_rows", 500):
        print(rt.round(3).to_string(index=False))
        print(dt.round(3).to_string(index=False))


# ----------------------------------------------------------------------------------------- (b) GO
def fit_multilabel(Xtr, Ytr, Xte, lam, device, iters=300, col_scale=None):
    """Independent L2 logistic regressions for all terms at once (one weight column per term), full-batch
    L-BFGS. Features are standardized with train statistics; `col_scale` then rescales columns (a block-wise
    penalty: a column scaled by s is penalized as lam / s^2)."""
    import torch
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    if col_scale is not None:
        sd = sd / col_scale
    xt = torch.tensor((Xtr - mu) / sd, device=device)
    yt = torch.tensor(Ytr, device=device)
    W = torch.zeros(Xtr.shape[1], Ytr.shape[1], device=device, requires_grad=True)
    p0 = Ytr.mean(0).clip(1e-4, 1 - 1e-4)
    b = torch.tensor(np.log(p0 / (1 - p0)), device=device, dtype=torch.float32).requires_grad_(True)
    opt = torch.optim.LBFGS([W, b], lr=1, max_iter=iters, history_size=20, line_search_fn="strong_wolfe")
    n = xt.shape[0]

    def closure():
        opt.zero_grad()
        z = xt @ W + b
        loss = torch.nn.functional.binary_cross_entropy_with_logits(z, yt, reduction="sum") / n
        loss = loss + 0.5 * lam * (W * W).sum()
        loss.backward()
        return loss
    opt.step(closure)
    with torch.no_grad():
        xe = torch.tensor((Xte - mu) / sd, device=device)
        return torch.sigmoid(xe @ W + b).cpu().numpy()


def fit_mlp(Xtr, Ytr, Xte, device, hidden=512, wd=1e-2, lr=1e-3, max_epochs=300, patience=15, seed=0):
    """One-hidden-layer MLP (ReLU, dropout 0.3) for all terms at once, AdamW, early stopping on a 10%
    validation split of the training set. Upper reference for the linear probes."""
    import torch
    g = torch.Generator().manual_seed(seed)
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    X = torch.tensor((Xtr - mu) / sd, dtype=torch.float32)
    Y = torch.tensor(Ytr, dtype=torch.float32)
    n = len(X)
    perm = torch.randperm(n, generator=g)
    nv = max(1, n // 10)
    vi, ti = perm[:nv], perm[nv:]
    torch.manual_seed(seed)
    net = torch.nn.Sequential(torch.nn.Linear(X.shape[1], hidden), torch.nn.ReLU(), torch.nn.Dropout(0.3),
                              torch.nn.Linear(hidden, Y.shape[1])).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=wd)
    Xd, Yd = X.to(device), Y.to(device)
    best, best_state, bad = float("inf"), None, 0
    for ep in range(max_epochs):
        net.train()
        for b in torch.split(ti[torch.randperm(len(ti), generator=g)], 128):
            opt.zero_grad()
            loss = torch.nn.functional.binary_cross_entropy_with_logits(net(Xd[b]), Yd[b])
            loss.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            vl = torch.nn.functional.binary_cross_entropy_with_logits(net(Xd[vi]), Yd[vi]).item()
        if vl < best - 1e-5:
            best, bad = vl, 0
            best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    net.load_state_dict(best_state)
    net.eval()
    with torch.no_grad():
        return torch.sigmoid(net(torch.tensor((Xte - mu) / sd, dtype=torch.float32, device=device))).cpu().numpy()


def macro_auroc(P, Y):
    from sklearn.metrics import roc_auc_score
    out = np.full(Y.shape[1], np.nan)
    for j in range(Y.shape[1]):
        if 0 < Y[:, j].sum() < len(Y):
            out[j] = roc_auc_score(Y[:, j], P[:, j])
    return out


def fmax_restricted(S, Y, w, aspect_of_col, thresholds=None, idx=None):
    """CAFA protein-centric IA-weighted F_max over the probed terms: per aspect, precision averaged over
    proteins with >=1 prediction at the threshold, recall over proteins with >=1 true term; best
    threshold per aspect; mean over aspects."""
    if idx is not None:
        S, Y = S[idx], Y[idx]
    thresholds = np.linspace(0.01, 0.99, 50) if thresholds is None else thresholds
    fs = []
    for a in ("MF", "BP", "CC"):
        cols = np.where(aspect_of_col == a)[0]
        y, s, ww = Y[:, cols], S[:, cols], w[cols]
        has = (y * ww).sum(1) > 0
        y, s = y[has], s[has]
        if not len(y):
            continue
        gw = (y * ww).sum(1)
        best = 0.0
        for t in thresholds:
            p = (s >= t).astype(np.float32)
            pw = (p * ww).sum(1)
            tp = (p * y * ww).sum(1)
            m = pw > 0
            if not m.any():
                continue
            prec = (tp[m] / pw[m]).mean()
            rec = (tp / gw).mean()
            if prec + rec > 0:
                best = max(best, 2 * prec * rec / (prec + rec))
        fs.append(best)
    return float(np.mean(fs)) if fs else float("nan")


def cmd_go(a):
    import torch
    from input_use.metrics.cafa import load_ia
    dag = AN._dag()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    pool = [json.loads(l) for l in open(G.FAM / "proteome_all.jsonl")]
    hold = [json.loads(l) for l in open(G.FAM / "holdout_eval.jsonl")]
    peval = {json.loads(l)["accession"] for l in open(G.FAM / "proteome_eval.jsonl")}
    man = pd.read_parquet(G.MANIFEST)
    excl = set(man.accession) | peval
    ip_cache = json.load(open(G.INTERPRO_CACHE))
    i2g = load_interpro2go()
    gg = load_gogpt_terms()
    pos, E = load_emb(("raw_all_mean",))
    ia = load_ia(str(G.IA))

    def prep(rows):
        out = []
        for r in rows:
            k = G.emb_key(r["sequence"])
            gk = G.seq_key(r["sequence"], r["organism"])
            if k not in pos or gk not in gg:
                continue
            ip = interpro_ids(r["accession"], ip_cache, r.get("uniprot_interpro"))
            out.append({"acc": r["accession"], "x": pos[k], "ip": ip,
                        "i2g": sorted(dag.propagate({t for i in ip for t in i2g.get(i, ())})),
                        "gg": sorted(dag.propagate(set(gg[gk]))),
                        "y": dag.propagate(set(r["go_terms"])), "n_ip": len(ip), "n_gg": len(gg[gk])})
        return out
    pool_tr = prep([r for r in pool if r["accession"] not in excl])   # human proteome, no eval protein
    te_p = prep([r for r in pool if r["accession"] in peval])
    te_h = prep(hold)
    # Cross-fitting: GO-GPT (10 s/protein) was run on a seeded subset of the pool only, so the proteome
    # eval proteins are predicted out-of-fold (5 folds grouped by their first InterPro entry), each fold's
    # probe trained on the pool proteins + the other 4 eval folds. The holdout is predicted by probes
    # trained on pool + all 1,500 eval proteins. No protein is ever scored by a probe that saw its label.
    full = pool_tr + te_p
    print(f"[go] pool train {len(pool_tr)}, proteome eval {len(te_p)}, holdout {len(te_h)}", flush=True)
    cnt = defaultdict(int)
    for r in full:
        for t in r["y"]:
            cnt[t] += 1
    terms = []
    for asp in ("MF", "BP", "CC"):
        cand = [t for t, n in cnt.items() if dag.aspect_of.get(t) == asp and n >= 40 and n <= 0.25 * len(full)]
        cand.sort(key=lambda t: -cnt[t])
        terms += cand[:a.per_aspect]
    asp_col = np.array([dag.aspect_of[t] for t in terms])
    w = np.array([ia.get(t, 0.0) for t in terms], np.float32)
    Yof = lambda rs: multihot([r["y"] for r in rs], terms)
    ipv, i2gv, ggv = (vocab_of([r["ip"] for r in full], 5), vocab_of([r["i2g"] for r in full], 5),
                      vocab_of([r["gg"] for r in full], 5))

    def T_of(rs):
        return np.hstack([multihot([r["ip"] for r in rs], ipv), multihot([r["i2g"] for r in rs], i2gv),
                          multihot([r["gg"] for r in rs], ggv)])

    def B_of(rs):
        return E["raw_all_mean"][[r["x"] for r in rs]].astype(np.float32)
    print(f"[go] {len(terms)} terms; text dims ip {len(ipv)} + i2g {len(i2gv)} + gogpt {len(ggv)}", flush=True)
    def TI_of(rs):   # InterPro-only text (what BioReason-Pro gets in no_gogpt): entries + InterPro2GO terms
        return np.hstack([multihot([r["ip"] for r in rs], ipv), multihot([r["i2g"] for r in rs], i2gv)])
    feats = {"text": T_of, "bio": B_of, "joint": lambda rs: np.hstack([B_of(rs), T_of(rs)]),
             "text_ip": TI_of, "joint_ip": lambda rs: np.hstack([B_of(rs), TI_of(rs)])}
    from sklearn.model_selection import GroupKFold
    eg = np.array([(r["ip"][0] if r["ip"] else r["acc"]) for r in te_p])
    folds = list(GroupKFold(5).split(np.zeros(len(te_p)), groups=eg))
    # lambda: grouped 80/20 split of the first fold's training set
    rng = np.random.default_rng(0)
    tr0 = pool_tr + [te_p[i] for i in folds[0][0]]
    grp = np.array([(r["ip"][0] if r["ip"] else r["acc"]) for r in tr0])
    ug = np.unique(grp)
    val_g = set(rng.choice(ug, size=len(ug) // 5, replace=False))
    vm = np.array([g in val_g for g in grp])
    preds, chosen = {}, {}
    sets = {"proteome": te_p, "holdout": te_h}
    nb = E["raw_all_mean"].shape[1]
    for name, fn in feats.items():
        X0, Y0 = fn(tr0), Yof(tr0)
        # joint: the bio block gets its own effective penalty (scale alpha), chosen with lambda. The least
        # regularized setting within 0.001 val AUROC of the best is kept (very large lambdas shrink the
        # probabilities towards the prior and make the cross-fitted scores unstable).
        alphas = a.alphas if name.startswith("joint") else [1.0]
        cands = []
        for alpha in alphas:
            cs = np.concatenate([np.full(nb, alpha), np.ones(X0.shape[1] - nb)]).astype(np.float32) \
                if name.startswith("joint") else None
            for lam in a.lams:
                P = fit_multilabel(X0[~vm], Y0[~vm], X0[vm], lam, device, col_scale=cs)
                sc = np.nanmean(macro_auroc(P, Y0[vm]))
                print(f"[go] {name} lam={lam:g} alpha={alpha:g}: val macro AUROC {sc:.4f}", flush=True)
                cands.append((sc, lam, alpha, cs))
        top = max(c[0] for c in cands)
        best, bl, _alpha, bs = min((c for c in cands if c[0] >= top - 0.001), key=lambda c: (c[1], -c[2]))
        chosen[name] = {"lambda": bl, "alpha": (float(bs[0]) if bs is not None else 1.0), "val_auroc": best}
        Pp = np.zeros((len(te_p), len(terms)), np.float32)
        for trf, tef in folds:
            rs_tr = pool_tr + [te_p[i] for i in trf]
            Pp[tef] = fit_multilabel(fn(rs_tr), Yof(rs_tr), fn([te_p[i] for i in tef]), bl, device, col_scale=bs)
        preds[(name, "proteome")] = Pp
        preds[(name, "holdout")] = fit_multilabel(fn(full), Yof(full), fn(te_h), bl, device, col_scale=bs)
        print(f"[go] {name}: fitted {chosen[name]}", flush=True)
    # small-MLP upper reference on ESM3 + InterPro (and on ESM3 alone), same cross-fitting
    for name, fn in (("mlp joint_ip", feats["joint_ip"]), ("mlp bio", feats["bio"])):
        Pp = np.zeros((len(te_p), len(terms)), np.float32)
        for trf, tef in folds:
            rs_tr = pool_tr + [te_p[i] for i in trf]
            Pp[tef] = fit_mlp(fn(rs_tr), Yof(rs_tr), fn([te_p[i] for i in tef]), device)
        preds[(name, "proteome")] = Pp
        preds[(name, "holdout")] = fit_mlp(fn(full), Yof(full), fn(te_h), device)
        print(f"[go] {name}: fitted", flush=True)
    tr = full
    # binary predictors on the same terms: GO-GPT itself, InterPro2GO, BioReason-Pro conditions
    for sn, rs in sets.items():
        preds[("GO-GPT (binary)", sn)] = multihot([r["gg"] for r in rs], terms)
        preds[("InterPro2GO (binary)", sn)] = multihot([r["i2g"] for r in rs], terms)
    coverage = {}
    for m in a.models:
        try:
            df = AN.load(m)
        except Exception as e:
            print(f"[go] no runs for {m}: {e}")
            continue
        for c in (a.model_conds or AN.PROTEIN_CONDS):
            sub = df[df.condition == c].set_index("item_id").pred
            for sn, rs in sets.items():
                cov = np.array([r["acc"] in sub.index for r in rs])
                if not cov.any():
                    continue
                coverage.setdefault(sn, np.ones(len(rs), bool))
                coverage[sn] &= cov
                preds[(f"{m}:{c}", sn)] = multihot([sorted(dag.propagate(set(sub[r["acc"]]))) if r["acc"] in sub.index
                                                   else [] for r in rs], terms)
    # every arm is scored on the proteins that every model condition covers (paired comparisons)
    for sn in list(sets):
        if sn in coverage and coverage[sn].mean() < 0.9:
            print(f"[go] {sn}: model conditions cover only {coverage[sn].sum()}/{len(sets[sn])} proteins; "
                  f"model arms dropped for this set", flush=True)
            for key in [k for k in preds if k[1] == sn and ":" in k[0]]:
                del preds[key]
            continue
        if sn in coverage and not coverage[sn].all():
            keep = np.where(coverage[sn])[0]
            print(f"[go] {sn}: scoring on the {len(keep)}/{len(sets[sn])} proteins covered by every model condition",
                  flush=True)
            sets[sn] = [sets[sn][i] for i in keep]
            for key in [k for k in preds if k[1] == sn]:
                preds[key] = preds[key][keep]
    # save the raw predictions so the scoring below can be re-run / extended without refitting
    np.savez_compressed(G.FAM / "probe_go_preds.npz", terms=np.array(terms),
                        **{f"{n}||{sn}": P.astype(np.float16) for (n, sn), P in preds.items()},
                        **{f"Y||{sn}": Yof(rs) for sn, rs in sets.items()},
                        **{f"acc||{sn}": np.array([r["acc"] for r in rs]) for sn, rs in sets.items()})
    # protein subsets: where the text is thin
    def subsets(rs):
        n_ip = np.array([r["n_ip"] for r in rs])
        i2g_hit = np.array([bool(set(r["i2g"]) & tset) for r in rs])
        gg_hit = np.array([bool(set(r["gg"]) & tset) for r in rs])
        return {"all": np.ones(len(rs), bool), "few InterPro (<=2 entries)": n_ip <= 2,
                "InterPro2GO hits none of the probed terms": ~i2g_hit,
                "GO-GPT predicts none of the probed terms": ~gg_hit,
                "many InterPro (>=6 entries)": n_ip >= 6}
    tset = set(terms)
    rows, per_term = [], []
    contrasts = [("joint", "text"), ("bio", "text"), ("joint", "bio"), ("joint_ip", "text_ip"), ("bio", "text_ip"),
                 ("mlp joint_ip", "text_ip"), ("mlp joint_ip", "joint_ip"), ("mlp bio", "bio"), ("text", "text_ip")]
    for m in a.models:
        contrasts += [(f"{m}:wt", f"{m}:shuf_esm3"), (f"{m}:no_text", f"{m}:no_text_shuf_esm3"),
                      (f"{m}:no_gogpt", f"{m}:no_gogpt_shuf_esm3"),
                      ("joint", f"{m}:wt"), ("text", f"{m}:wt"), ("bio", f"{m}:no_text"), ("bio", f"{m}:wt"),
                      ("mlp bio", f"{m}:no_text"), ("joint_ip", f"{m}:no_gogpt"), ("text_ip", f"{m}:no_gogpt"),
                      ("mlp joint_ip", f"{m}:no_gogpt"), (f"{m}:no_gogpt", "text_ip")]
    for sn, rs in sets.items():
        Yall = Yof(rs)
        for subn, mask in subsets(rs).items():
            idx_all = np.where(mask)[0]
            if len(idx_all) < 30:
                continue
            Y = Yall[idx_all]
            n = len(idx_all)
            r0 = np.random.default_rng(1)
            boots = [r0.integers(0, n, n) for _ in range(a.n_boot)]
            point, draws = {}, {}
            for (name, s2), P in preds.items():
                if s2 != sn:
                    continue
                P = P[idx_all]
                th = np.array([0.5]) if ("binary" in name or ":" in name) else None
                auc = macro_auroc(P, Y)
                fm = fmax_restricted(P, Y, w, asp_col, thresholds=th)
                point[name] = (auc, fm)
                draws[name] = np.array([fmax_restricted(P, Y, w, asp_col, idx=b, thresholds=th) for b in boots])
                if subn == "all":
                    for j, t in enumerate(terms):
                        per_term.append({"set": sn, "arm": name, "term": t, "aspect": asp_col[j],
                                         "name": dag.name.get(t, ""), "n_pos": int(Y[:, j].sum()), "auroc": auc[j]})
                rec = {"set": sn, "subset": subn, "arm": name, "n": n, "fmax_w": fm,
                       "fmax_lo": np.percentile(draws[name], 2.5), "fmax_hi": np.percentile(draws[name], 97.5),
                       "macro_auroc": np.nanmean(auc)}
                for asp in ("MF", "BP", "CC"):
                    rec[f"auroc_{asp}"] = np.nanmean(auc[asp_col == asp])
                    rec[f"fmax_{asp}"] = fmax_restricted(P, Y, w, np.where(asp_col == asp, asp, "x"), thresholds=th)
                rows.append(rec)
            for x, yv in contrasts:
                if x not in draws or yv not in draws:
                    continue
                d = draws[x] - draws[yv]
                da = point[x][0] - point[yv][0]
                # term-bootstrap CI for the macro-AUROC difference
                rr = np.random.default_rng(2)
                ok = ~np.isnan(da)
                bs = [np.nanmean(da[ok][rr.integers(0, ok.sum(), ok.sum())]) for _ in range(1000)]
                rec = {"set": sn, "subset": subn, "arm": f"{x} - {yv}", "n": n,
                       "fmax_w": point[x][1] - point[yv][1], "fmax_lo": np.percentile(d, 2.5),
                       "fmax_hi": np.percentile(d, 97.5), "macro_auroc": np.nanmean(da),
                       "auroc_lo": np.percentile(bs, 2.5), "auroc_hi": np.percentile(bs, 97.5)}
                for asp in ("MF", "BP", "CC"):
                    rec[f"auroc_{asp}"] = np.nanmean(da[asp_col == asp])
                rows.append(rec)
    tab = pd.DataFrame(rows)
    pt = pd.DataFrame(per_term)
    tab.to_csv(G.RESULTS / "probe_go.csv", index=False)
    pt.to_csv(G.RESULTS / "probe_go_perterm.csv", index=False)
    json.dump({"terms": terms, "lambda": chosen, "n_train": len(tr),
               "text_dims": {"interpro": len(ipv), "interpro2go": len(i2gv), "gogpt": len(ggv)}},
              open(G.RESULTS / "probe_go_meta.json", "w"), indent=1)
    with pd.option_context("display.width", 250, "display.max_rows", 1000, "display.max_columns", 30):
        print(tab[tab.subset == "all"].round(4).to_string(index=False))
        print(tab[(tab.subset != "all") & tab.arm.isin(["text", "bio", "joint", "joint - text"] +
                                                       [f"{m}:wt" for m in a.models])].round(4).to_string(index=False))
    wide = pt.pivot_table(index=["set", "term", "aspect", "name", "n_pos"], columns="arm", values="auroc").reset_index()
    wide["joint_minus_text"] = wide["joint"] - wide["text"]
    wide.sort_values("joint_minus_text", ascending=False).to_csv(G.RESULTS / "probe_go_residual_terms.csv",
                                                                 index=False)


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("family")
    s.add_argument("--models", nargs="*", default=["bioreason-pro-rl", "bioreason-pro-sft"])
    s = sub.add_parser("go")
    s.add_argument("--models", nargs="*", default=["bioreason-pro-rl", "bioreason-pro-sft"])
    s.add_argument("--per_aspect", type=int, default=100)
    s.add_argument("--model_conds", nargs="*", default=None)
    s.add_argument("--lams", type=float, nargs="+", default=[0.03, 0.1, 0.3, 1.0, 3.0, 10.0])
    s.add_argument("--alphas", type=float, nargs="+", default=[0.3, 1.0])
    s.add_argument("--n_boot", type=int, default=500)
    a = ap.parse_args(argv)
    {"family": cmd_family, "go": cmd_go}[a.cmd](a)


if __name__ == "__main__":
    main()
