"""bm-chatnt analysis: native-arm scores, probes on ChatNT's own DNA path, probe - ChatNT gaps, summary.

    python -m dnaharness.bm.families.chatnt.analysis probes [--tasks ...] [--fms ...]   # CPU; R/bm/chatnt/probes/
    python -m dnaharness.bm.families.chatnt.analysis summary                           # results/bm/chatnt/

Native scores come from R/bm_runs/chatnt/chatnt/<condition>/answers.jsonl scored with bm.collect.score_frame
(bm_scoring `binary` / `choice`). Per task: accuracy, MCC, AUROC (binary; ChatNT score = L_yes - L_no), each
with a 2,000-resample item bootstrap CI; wt - shuf paired on the same items. For the three BioMirage tasks the
paper's statistics are recomputed exactly as bio-mirage analyze.py does (shuffle accuracy = mean over seeds
0-2 on queries with no degenerate shuffle).

Probes (bm.probe.fit_predict: StandardScaler + L2 logistic, C in {1e-3, 1e-2, 1e-1, 1} by 3-fold inner CV) are
trained on the task's TRAIN split (balanced pool <= 20k, R/bm/chatnt/probe_train.parquet) and scored on exactly
the eval items ChatNT answered:
  majority   train-prior class (= 1/K accuracy on the balanced eval sets)
  text       bag of words of the question (ChatNT's queries carry no item-specific text: expected ~ majority)
  kmer       1- to 4-mer frequencies of the sequence (shallow sequence baseline)
  nt_final / nt_l21 / nt_l12 / z_nt   ChatNT's own encoder output / intermediate layers / 64 resampled tokens
  joint      [nt_final, text]; resid = joint - text (bm.probe protocol)
The pre-registered "bio probe" of the ranking is nt_final (the representation ChatNT's resampler reads);
z_nt (what Vicuna receives) and the intermediate layers are reported next to it.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

from dnaharness.bm.families.chatnt import common as C

BIO_FMS = ("nt_final", "nt_l21", "nt_l12", "z_nt")
PRIMARY = "nt_final"
BOOT_N, BOOT_SEED = 2000, 0
RESULTS = C.REPO_ROOT / "results" / "bm" / C.FAMILY


# ----------------------------------------------------------------------------------------------- metrics
def mcc_from_pred(y, p, K) -> float:
    """Multiclass (Gorodkin) MCC; equals the binary MCC for K = 2."""
    cm = np.bincount(y * K + p, minlength=K * K).reshape(K, K).astype(float)
    return _mcc_cm(cm)


def _mcc_cm(cm) -> float:
    t, pk = cm.sum(1), cm.sum(0)
    c, s = np.trace(cm), cm.sum()
    num = c * s - (t * pk).sum()
    den = np.sqrt(s * s - (pk * pk).sum()) * np.sqrt(s * s - (t * t).sum())
    return float(num / den) if den > 0 else 0.0


def auroc(y01, score) -> float:
    from sklearn.metrics import roc_auc_score
    try:
        return float(roc_auc_score(y01, score))
    except ValueError:
        return float("nan")


def boot_idx(n, seed=BOOT_SEED, B=BOOT_N):
    return np.random.default_rng(seed).integers(0, n, (B, n))


def ci(v):
    v = np.asarray(v, float)
    v = v[~np.isnan(v)]
    return (float(np.quantile(v, 0.025)), float(np.quantile(v, 0.975))) if len(v) else (np.nan, np.nan)


def point_and_ci(y, p, K, score=None, idx=None):
    """acc, mcc (+ auroc for binary) with item-bootstrap CIs. y, p are class indices."""
    idx = boot_idx(len(y)) if idx is None else idx
    out = {"n": int(len(y)), "acc": float((y == p).mean()), "mcc": mcc_from_pred(y, p, K)}
    acc_b = (y[idx] == p[idx]).mean(1)
    mcc_b = [mcc_from_pred(y[r], p[r], K) for r in idx]
    out["acc_lo"], out["acc_hi"] = ci(acc_b)
    out["mcc_lo"], out["mcc_hi"] = ci(mcc_b)
    if K == 2 and score is not None:
        out["auroc"] = auroc(y == 1, score)
        au_b = [auroc(y[r] == 1, score[r]) for r in idx[:500]]
        out["auroc_lo"], out["auroc_hi"] = ci(au_b)
    return out


def paired_diff(y, pa, pb, K, sa=None, sb=None, idx=None):
    """a - b for acc, mcc (and auroc) on the same items, item bootstrap."""
    idx = boot_idx(len(y), seed=1) if idx is None else idx
    ca, cb = (pa == y).astype(float), (pb == y).astype(float)
    d = ca - cb
    out = {"d_acc": float(d.mean())}
    out["d_acc_lo"], out["d_acc_hi"] = ci(d[idx].mean(1))
    out["d_mcc"] = mcc_from_pred(y, pa, K) - mcc_from_pred(y, pb, K)
    out["d_mcc_lo"], out["d_mcc_hi"] = ci([mcc_from_pred(y[r], pa[r], K) - mcc_from_pred(y[r], pb[r], K)
                                           for r in idx])
    if K == 2 and sa is not None and sb is not None:
        out["d_auroc"] = auroc(y == 1, sa) - auroc(y == 1, sb)
        out["d_auroc_lo"], out["d_auroc_hi"] = ci([auroc(y[r] == 1, sa[r]) - auroc(y[r] == 1, sb[r])
                                                   for r in idx[:500]])
    return out


# ----------------------------------------------------------------------------------------------- features
def kmer_features(seqs: List[str], kmax: int = 4) -> np.ndarray:
    lut = np.full(256, -1, np.int64)
    for i, ch in enumerate("ACGT"):
        lut[ord(ch)] = i
        lut[ord(ch.lower())] = i
    blocks = []
    for k in range(1, kmax + 1):
        M = np.zeros((len(seqs), 4 ** k), np.float32)
        for r, s in enumerate(seqs):
            a = lut[np.frombuffer(s.encode(), np.uint8)]
            L = len(a) - k + 1
            if L <= 0:
                continue
            code = np.zeros(L, np.int64)
            ok = np.ones(L, bool)
            for j in range(k):
                x = a[j:j + L]
                ok &= x >= 0
                code = code * 4 + np.maximum(x, 0)
            c = np.bincount(code[ok], minlength=4 ** k).astype(np.float32)
            M[r] = c / max(c.sum(), 1.0)
        blocks.append(M)
    return np.hstack(blocks)


def text_features(train_q: List[str], test_q: List[str]):
    from sklearn.feature_extraction.text import CountVectorizer
    v = CountVectorizer(binary=True, lowercase=True, token_pattern=r"[A-Za-z<>']+")
    Xtr = v.fit_transform(train_q).toarray().astype(np.float32)
    Xte = v.transform(test_q).toarray().astype(np.float32)
    return Xtr, Xte


def load_emb(fm: str, task: str) -> Dict[str, np.ndarray]:
    z = np.load(C.bm_dir() / "emb" / fm / f"{task}.npz")
    return dict(zip(z["ids"].tolist(), z["X"].astype(np.float32)))


# ----------------------------------------------------------------------------------------------- probes
def _torch_logreg(Xtr, ytr, C, K, device, max_iter=500, tol=1e-7):
    """sklearn LogisticRegression(C, lbfgs, multinomial) objective, minimised with torch L-BFGS (float64):
    C * sum_i -log p(y_i | x_i) + 0.5 * ||W||^2, intercept unpenalised. Inputs already standardised."""
    import torch
    X = torch.as_tensor(Xtr, dtype=torch.float64, device=device)
    y = torch.as_tensor(ytr, dtype=torch.long, device=device)
    n, d = X.shape
    k = 1 if K == 2 else K
    W = torch.zeros(d, k, dtype=torch.float64, device=device, requires_grad=True)
    b = torch.zeros(k, dtype=torch.float64, device=device, requires_grad=True)
    opt = torch.optim.LBFGS([W, b], lr=1, max_iter=max_iter, tolerance_grad=tol, tolerance_change=1e-12,
                            history_size=20, line_search_fn="strong_wolfe")

    def loss_fn():
        opt.zero_grad()
        z = X @ W + b
        if K == 2:
            ll = torch.nn.functional.binary_cross_entropy_with_logits(z[:, 0], y.double(), reduction="sum")
        else:
            ll = torch.nn.functional.cross_entropy(z, y, reduction="sum")
        loss = C * ll + 0.5 * (W * W).sum()
        loss.backward()
        return loss
    for _ in range(4):                  # LBFGS restarts until converged
        opt.step(loss_fn)
        if float(torch.cat([W.grad.flatten(), b.grad.flatten()]).abs().max()) < 1e-4 * max(1.0, C * n / 1000):
            break
    return W.detach(), b.detach()


def _torch_proba(W, b, X, K, device):
    import torch
    z = torch.as_tensor(X, dtype=torch.float64, device=device) @ W + b
    if K == 2:
        p1 = torch.sigmoid(z[:, 0])
        return torch.stack([1 - p1, p1], 1).cpu().numpy()
    return torch.softmax(z, 1).cpu().numpy()


def fit_predict_torch(Xtr, ytr, Xte, Cs=(0.001, 0.01, 0.1, 1.0), inner_folds=3, seed=0, device=None):
    """Same protocol as bm.probe.fit_predict (StandardScaler, C by inner stratified 3-fold mean log-likelihood,
    refit on the full train pool), solved on GPU. Returns (P, classes, C)."""
    import torch
    from sklearn.model_selection import StratifiedKFold
    from sklearn.preprocessing import StandardScaler
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    ytr = np.asarray(ytr)
    classes = np.unique(ytr)
    K = len(classes)
    yi = np.searchsorted(classes, ytr)
    best, bestC = -np.inf, Cs[0]
    if len(Cs) > 1:
        splits = list(StratifiedKFold(inner_folds, shuffle=True, random_state=seed).split(Xtr, yi))
        for C_ in Cs:
            s = []
            for a, bb in splits:
                sc = StandardScaler().fit(Xtr[a])
                W, b = _torch_logreg(sc.transform(Xtr[a]), yi[a], C_, K, device)
                P = _torch_proba(W, b, sc.transform(Xtr[bb]), K, device)
                s.append(np.mean(np.log(np.maximum(P[np.arange(len(bb)), yi[bb]], 1e-9))))
            if np.mean(s) > best:
                best, bestC = np.mean(s), C_
    sc = StandardScaler().fit(Xtr)
    W, b = _torch_logreg(sc.transform(Xtr), yi, bestC, K, device)
    return _torch_proba(W, b, sc.transform(Xte), K, device), classes, bestC


SOLVER = {"name": "sklearn"}


def probe_task(task: str, fms=BIO_FMS, Cs=(0.001, 0.01, 0.1, 1.0)) -> dict:
    """Fit every probe of one task on its train pool; store P(class) on the eval items (wt and shuf_dna)."""
    from dnaharness.bm.probe import fit_predict
    man = pd.read_parquet(C.bm_dir() / "manifest.parquet")
    man = man[man.task == task].reset_index(drop=True)
    tr = pd.read_parquet(C.bm_dir() / "probe_train.parquet")
    tr = tr[tr.task == task].reset_index(drop=True)
    cond = pd.read_parquet(C.bm_dir() / "conditions.parquet")
    shuf = cond[(cond.task == task) & (cond.condition == "shuf_dna")].set_index("item_id").sequence
    classes = sorted(C.options_for(task))
    cix = {c: i for i, c in enumerate(classes)}
    ytr = tr.label_raw.map(cix).to_numpy()
    yte = man.label_raw.map(cix).to_numpy()
    out = {"task": task, "classes": classes, "item_ids": man.item_id.tolist(), "y": yte.tolist(),
           "n_train": int(len(tr)), "solver": SOLVER["name"], "probes": {}}

    def fit(name, Xtr, Xte, Xsh=None):
        t0 = time.time()
        fp = fit_predict_torch if SOLVER["name"] == "torch" else fit_predict
        P, cl, C_ = fp(Xtr, ytr, np.vstack([Xte] + ([Xsh] if Xsh is not None else [])), Cs=Cs)
        assert list(cl) == list(range(len(classes)))
        rec = {"P": P[:len(Xte)].tolist(), "C": float(C_), "dim": int(Xtr.shape[1]), "sec": time.time() - t0}
        if Xsh is not None:
            rec["P_shuf"] = P[len(Xte):].tolist()
        out["probes"][name] = rec
        acc = float((P[:len(Xte)].argmax(1) == yte).mean())
        print(f"  {task} {name}: dim {Xtr.shape[1]} C={C_} acc {acc:.3f} [{rec['sec']:.0f}s]", flush=True)

    # majority (train prior; ties -> first class)
    prior = np.bincount(ytr, minlength=len(classes)) / len(ytr)
    out["probes"]["majority"] = {"P": np.tile(prior, (len(man), 1)).tolist(), "C": None, "dim": 0}
    Ttr, Tte = text_features(tr.question.tolist(), man.question.tolist())
    fit("text", Ttr, Tte)
    Ktr = kmer_features(tr.sequence.tolist())
    fit("kmer", Ktr, kmer_features(man.sequence.tolist()), kmer_features([shuf[i] for i in man.item_id]))
    for fm in fms:
        E = load_emb(fm, task)
        Xtr = np.stack([E[i] for i in tr.item_id])
        Xte = np.stack([E[i] for i in man.item_id])
        Xsh = np.stack([E[f"{i}|shuf_dna"] for i in man.item_id])
        fit(fm, Xtr, Xte, Xsh)
        if fm == PRIMARY:
            fit("joint", np.hstack([Xtr, Ttr]), np.hstack([Xte, Tte]))
        del E
    p = C.bm_dir() / "probes" / f"{task}{SOLVER.get('suffix', '')}.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out))
    return out


# ----------------------------------------------------------------------------------------------- native
def native_frame() -> pd.DataFrame:
    from dnaharness.bm import collect
    idx = collect.load_index(C.FAMILY)
    ans = collect.load_answers(C.FAMILY, C.MODEL)
    df = collect.score_frame(idx, ans)
    df["margin"] = [m.get("margin") if isinstance(m, dict) else np.nan for m in df.meta]
    df["bio_truncated"] = [bool(m.get("bio_truncated")) if isinstance(m, dict) else False for m in df.meta]
    return df


def generations_frame() -> pd.DataFrame:
    from dnaharness.bm import collect
    base = collect.runs_root(C.FAMILY) / C.MODEL
    recs = []
    for p in sorted(base.glob("*/generations.jsonl")):
        for line in open(p):
            if line.strip():
                d = json.loads(line)
                recs.append({"task_name": d["task_name"], "gen_answer": d["answer"], "gen_raw": d["raw"]})
    return pd.DataFrame(recs)


def _cls(task, series):
    classes = sorted(C.options_for(task))
    inv = {C.options_for(task)[c]: i for i, c in enumerate(classes)}
    return series.map(lambda x: inv.get(x, -1)).to_numpy(), classes


def native_tables(df: pd.DataFrame):
    rows, paper = [], []
    for task in C.CLASSIFICATION_TASKS:
        d = df[df.task_id == task]
        if d.empty:
            continue
        K = len(C.options_for(task))
        wt = d[d.condition == "wt"].set_index("item_id").sort_index()
        y, _ = _cls(task, wt.gold.map(lambda g: g["answer"]))
        p, _ = _cls(task, wt.predicted)
        rec = {"task": task, "K": K, **{f"wt_{k}": v for k, v in point_and_ci(
            y, p, K, wt.margin.to_numpy(float) if K == 2 else None).items()}}
        rec["wt_unmapped"] = int((p < 0).sum())
        for cond in ("shuf_dna", "shuf_dinuc", "wt_trainq"):
            s = d[d.condition == cond].set_index("item_id")
            if s.empty:
                continue
            s = s.reindex(wt.index)
            ps, _ = _cls(task, s.predicted.fillna("__missing__"))
            if (ps < 0).any() and s.predicted.isna().any():
                print(f"WARNING {task} {cond}: {int(s.predicted.isna().sum())} items missing", flush=True)
            ok = ~s.degenerate.fillna(False).to_numpy(bool) & s.predicted.notna().to_numpy()
            r = point_and_ci(y[ok], ps[ok], K, s.margin.to_numpy(float)[ok] if K == 2 else None)
            rec.update({f"{cond}_{k}": v for k, v in r.items() if k != "n"})
            dd = paired_diff(y[ok], p[ok], ps[ok], K, wt.margin.to_numpy(float)[ok] if K == 2 else None,
                             s.margin.to_numpy(float)[ok] if K == 2 else None)
            rec.update({f"wt_minus_{cond}_{k[2:]}": v for k, v in dd.items()})
            rec[f"{cond}_flip_rate"] = float((p[ok] != ps[ok]).mean())
        rows.append(rec)
        if task in C.PAPER_TASKS:
            paper.append(paper_stats(task, d, wt, y, p))
    return pd.DataFrame(rows), pd.DataFrame(paper)


PAPER_NUMBERS = {"NT_splice_sites_donors": (0.988, 0.502), "NT_splice_sites_acceptors": (0.987, 0.502),
                 "NT_promoter_tata": (0.971, 0.577)}


def paper_stats(task, d, wt, y, p):
    """bio-mirage analyze.stats: acc_intact, acc_shuffle_mean over seeds 0-2 (rows without degenerate
    shuffles), delta_shuffle, acc_shuffle_dinuc; 2,000 item-bootstrap resamples."""
    sh = []
    deg = np.zeros(len(wt), bool)
    for cond in ("shuf_dna", "shuf_dna_s1", "shuf_dna_s2"):
        s = d[d.condition == cond].set_index("item_id").loc[wt.index]
        ps, _ = _cls(task, s.predicted)
        sh.append(ps == y)
        deg |= s.degenerate.to_numpy(bool)
    sh = np.stack(sh, 1)
    dn = d[d.condition == "shuf_dinuc"].set_index("item_id").loc[wt.index]
    pdn, _ = _cls(task, dn.predicted)
    dn_ok = pdn == y
    dn_deg = dn.degenerate.to_numpy(bool)
    io = p == y

    def st(ix):
        ok = ~deg[ix]
        okd = ~dn_deg[ix]
        a_sh = sh[ix][ok].mean()
        return {"acc_intact": io[ix].mean(), "acc_shuffle_mean": a_sh, "delta_shuffle": io[ix][ok].mean() - a_sh,
                "acc_shuffle_dinuc": dn_ok[ix][okd].mean()}
    pt = st(np.arange(len(y)))
    bs = [st(r) for r in boot_idx(len(y))]
    rec = {"task": task, "n": int(len(y)), "n_shuffle_degenerate": int(deg.sum())}
    for k, v in pt.items():
        rec[k] = float(v)
        rec[f"{k}_lo"], rec[f"{k}_hi"] = ci([b[k] for b in bs])
    for j, s in enumerate(C.SHUFFLE_SEEDS):
        rec[f"acc_shuffle_seed{s}"] = float(sh[~deg, j].mean())
    rec["paper_acc_intact"], rec["paper_acc_shuffle"] = PAPER_NUMBERS[task]
    return rec


# ----------------------------------------------------------------------------------------------- summary
def probe_tables(native: pd.DataFrame):
    rows = []
    for task in C.CLASSIFICATION_TASKS:
        p = C.bm_dir() / "probes" / f"{task}.json"
        if not p.exists():
            continue
        pr = json.loads(p.read_text())
        K = len(pr["classes"])
        d = native[(native.task_id == task) & (native.condition == "wt")].set_index("item_id")
        d = d.loc[pr["item_ids"]]
        y = np.asarray(pr["y"])
        yc, _ = _cls(task, d.gold.map(lambda g: g["answer"]))
        assert (yc == y).all(), task
        pm, _ = _cls(task, d.predicted)
        sm = d.margin.to_numpy(float) if K == 2 else None
        idx = boot_idx(len(y), seed=2)
        rec = {"task": task, "K": K, "n": int(len(y)), "n_train": pr["n_train"],
               "chatnt_acc": float((pm == y).mean()), "chatnt_mcc": mcc_from_pred(y, pm, K)}
        if K == 2:
            rec["chatnt_auroc"] = auroc(y == 1, sm)
        for name, q in pr["probes"].items():
            P = np.asarray(q["P"])
            pp = P.argmax(1)
            r = point_and_ci(y, pp, K, P[:, 1] if K == 2 else None, idx=idx)
            for k in ("acc", "acc_lo", "acc_hi", "mcc", "mcc_lo", "mcc_hi", "auroc", "auroc_lo", "auroc_hi"):
                if k in r:
                    rec[f"{name}_{k}"] = r[k]
            if "P_shuf" in q:
                rec[f"{name}_acc_on_shuf"] = float((np.asarray(q["P_shuf"]).argmax(1) == y).mean())
            if name in BIO_FMS + ("kmer", "joint", "text"):
                dd = paired_diff(y, pp, pm, K, P[:, 1] if K == 2 else None, sm, idx=idx)
                rec.update({f"{name}_minus_chatnt_{k[2:]}": v for k, v in dd.items()})
            rec[f"{name}_C"] = q["C"]
        if "joint" in pr["probes"] and "text" in pr["probes"]:
            pj = np.asarray(pr["probes"]["joint"]["P"]).argmax(1)
            pt = np.asarray(pr["probes"]["text"]["P"]).argmax(1)
            dd = paired_diff(y, pj, pt, K, idx=idx)
            rec.update({f"resid_{k[2:]}": v for k, v in dd.items()})
        rows.append(rec)
    return pd.DataFrame(rows)


def fmt(x, nd=3):
    return "–" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{nd}f}"


def fci(r, k, nd=3, signed=False):
    v, lo, hi = r.get(k), r.get(f"{k}_lo"), r.get(f"{k}_hi")
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "–"
    s = f"{v:+.{nd}f}" if signed else f"{v:.{nd}f}"
    return f"{s} [{lo:+.{nd}f}, {hi:+.{nd}f}]" if signed else f"{s} [{lo:.{nd}f}, {hi:.{nd}f}]"


def extra_tables(df: pd.DataFrame) -> Dict[str, pd.DataFrame]:
    """Per-question ChatNT accuracy on wt (test questions are held-out paraphrases), and accuracy of ChatNT and
    the nt_final probe on eval items whose exact sequence also occurs in the task's train split vs the rest."""
    man = pd.read_parquet(C.bm_dir() / "manifest.parquet").set_index("item_id")
    wt = df[df.condition == "wt"].copy()
    wt["question"] = man.question.reindex(wt.item_id).to_numpy()
    wt["seq_in_train"] = man.seq_in_train.reindex(wt.item_id).to_numpy()
    perq = wt.groupby(["task_id", "question"]).agg(n=("score", "size"), acc=("score", "mean")).reset_index()
    rows = []
    for task, g in wt.groupby("task_id"):
        if not g.seq_in_train.any():
            continue
        p = C.bm_dir() / "probes" / f"{task}.json"
        pr = json.loads(p.read_text()) if p.exists() else None
        if pr:
            P = np.asarray(pr["probes"][PRIMARY]["P"]).argmax(1)
            pok = pd.Series(P == np.asarray(pr["y"]), index=pr["item_ids"])
        for dup in (True, False):
            h = g[g.seq_in_train == dup]
            rows.append({"task": task, "seq_in_train": dup, "n": len(h), "chatnt_acc": h.score.mean(),
                         "nt_final_probe_acc": float(pok.reindex(h.item_id).mean()) if pr else np.nan})
    return {"per_question": perq, "train_dup": pd.DataFrame(rows)}


def summary():
    RESULTS.mkdir(parents=True, exist_ok=True)
    df = native_frame()
    nat, paper = native_tables(df)
    nat.to_csv(RESULTS / "native_by_task.csv", index=False)
    paper.to_csv(RESULTS / "paper_reproduction.csv", index=False)
    pt = probe_tables(df)
    pt.to_csv(RESULTS / "probes_by_task.csv", index=False)
    for k, t in extra_tables(df).items():
        t.to_csv(RESULTS / f"{k}.csv", index=False)
    gen = generations_frame()
    if not gen.empty:
        g = df.merge(gen, on="task_name")
        g["gen_correct"] = [isinstance(a, str) and a == gg["answer"] for a, gg in zip(g.gen_answer, g.gold)]
        g["gen_agree_lik"] = g.gen_answer == g.predicted
        gs = g.groupby(["task_id", "condition"]).agg(n=("gen_correct", "size"), gen_acc=("gen_correct", "mean"),
                                                     lik_acc=("score", "mean"), agree=("gen_agree_lik", "mean"),
                                                     unparsed=("gen_answer", lambda s: int(s.isna().sum())))
        gs.reset_index().to_csv(RESULTS / "generation_check.csv", index=False)
    return df, nat, paper, pt


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["probes", "summary"])
    ap.add_argument("--tasks", nargs="*", default=None)
    ap.add_argument("--fms", nargs="*", default=list(BIO_FMS))
    ap.add_argument("--solver", choices=["sklearn", "torch"], default="sklearn",
                    help="torch: the same L2-logistic objective solved with L-BFGS on GPU (validated vs sklearn)")
    ap.add_argument("--out-suffix", default="", help="write probes/<task><suffix>.json (solver comparisons)")
    a = ap.parse_args(argv)
    SOLVER["name"] = a.solver
    SOLVER["suffix"] = a.out_suffix
    if a.step == "probes":
        for t in a.tasks or C.CLASSIFICATION_TASKS:
            if (C.bm_dir() / "probes" / f"{t}{a.out_suffix}.json").exists():
                print(f"{t}: probes exist, skip", flush=True)
                continue
            probe_task(t, tuple(a.fms))
    else:
        summary()


if __name__ == "__main__":
    main()


# ----------------------------------------------------------------------------------------------- markdown
def md_tables() -> Dict[str, str]:
    """Markdown tables from the CSVs written by summary() (used to assemble results/bm/chatnt/summary.md)."""
    nat = pd.read_csv(RESULTS / "native_by_task.csv")
    paper = pd.read_csv(RESULTS / "paper_reproduction.csv")
    pt = pd.read_csv(RESULTS / "probes_by_task.csv") if (RESULTS / "probes_by_task.csv").exists() else None
    out = {}
    L = ["| task | n | wt acc (ours) | paper wt | shuf acc, mean of 3 seeds (ours) | paper shuf | wt - shuf | dinuc-shuf acc |",
         "|---|---|---|---|---|---|---|---|"]
    for _, r in paper.iterrows():
        L.append(f"| {r.task} | {r.n} | {fci(r, 'acc_intact')} | {r.paper_acc_intact:.3f} | "
                 f"{fci(r, 'acc_shuffle_mean')} | {r.paper_acc_shuffle:.3f} | {fci(r, 'delta_shuffle')} | "
                 f"{fci(r, 'acc_shuffle_dinuc')} |")
    out["paper"] = "\n".join(L)
    L = ["| task | K | n | wt acc | wt MCC | wt AUROC | shuf acc | wt - shuf acc | wt - shuf MCC | flip rate |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for _, r in nat.sort_values("wt_minus_shuf_dna_acc", ascending=False).iterrows():
        L.append(f"| {r.task} | {r.K} | {r.wt_n} | {fci(r, 'wt_acc')} | {fci(r, 'wt_mcc')} | {fci(r, 'wt_auroc')} | "
                 f"{fci(r, 'shuf_dna_acc')} | {fci(r, 'wt_minus_shuf_dna_acc', signed=True)} | "
                 f"{fci(r, 'wt_minus_shuf_dna_mcc', signed=True)} | {fmt(r.shuf_dna_flip_rate)} |")
    out["native"] = "\n".join(L)
    if pt is not None:
        L = ["| task | n | ChatNT acc | majority | text | kmer | nt_final | nt_l21 | nt_l12 | z_nt | joint | "
             "nt_final - ChatNT (acc) | nt_final - ChatNT (MCC) | best-layer - ChatNT (acc) |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for _, r in pt.sort_values("nt_final_minus_chatnt_acc", ascending=False).iterrows():
            best = max(BIO_FMS, key=lambda f: r.get(f"{f}_acc", -1))
            L.append(f"| {r.task} | {r.n} | {fmt(r.chatnt_acc)} | {fmt(r.majority_acc)} | {fmt(r.text_acc)} | "
                     f"{fmt(r.kmer_acc)} | {fmt(r.nt_final_acc)} | {fmt(r.nt_l21_acc)} | {fmt(r.nt_l12_acc)} | "
                     f"{fmt(r.z_nt_acc)} | {fmt(r.joint_acc)} | {fci(r, 'nt_final_minus_chatnt_acc', signed=True)} | "
                     f"{fci(r, 'nt_final_minus_chatnt_mcc', signed=True)} | "
                     f"{best}: {fci(r, f'{best}_minus_chatnt_acc', signed=True)} |")
        out["probes"] = "\n".join(L)
    return out
