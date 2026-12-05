"""Probes: how much cell-type signal is in the very input each model receives (c2s + cellwhisperer families).

    python -m dnaharness.bm.families.c2s.probes --features bog bog_rank hvg [cw_zcw cw_gf ...] [--atlas ...]

Features per cell (eval cells and the disjoint train pool, R/bm/c2s/items/):
  bog       bag of genes of the cell sentence C2S receives (top-1,000 genes, binary), vocabulary = genes in >= 5
            train sentences of the atlas (pooled: of any atlas), capped at the 10,000 most frequent
  bog_rank  the same with rank weights (1000 - rank) / 1000
  hvg       log1p expression of the atlas's 2,000 highly variable genes (scanpy 'seurat' flavour, atlas cells)
  cw_zcw    CellWhisperer Z_CW (2,048-d, L2-normalised CLIP projection; what the chat model receives)
  cw_gf     CellWhisperer's Geneformer output before the projection (512-d, mean-pooled)
Protocol (bm.probe): L2 multinomial logistic regression on standardised features; C chosen by inner GroupKFold
(by donor) on the train pool over (0.001, 0.01, 0.1, 1); fit on the train pool, predict the eval cells:
  cell-disjoint   fit on the whole train pool
  donor-disjoint  eval donors split into <= 5 groups; each group predicted by a fit on train cells of the OTHER
                  donors (same C), so no eval cell's donor is seen in training
Per atlas and pooled (pooled: one probe over the five atlases, label space = union, the atlas one-hot appended
so the probe knows the atlas, like the option list tells the model). The text-only reference is the option list
alone: per atlas the best it can do on the balanced eval set is the majority class share; pooled, the atlas
one-hot probe. Writes R/bm/c2s/probes/pred_<feature>.parquet (one row per eval cell) and a summary json.
"""
from __future__ import annotations

import argparse
import json
import time
from collections import Counter

import numpy as np
import pandas as pd
import scipy.sparse as sp

from dnaharness.bm import probe as P
from dnaharness.bm.families.c2s import common as C

CS = (0.001, 0.01, 0.1, 1.0, 10.0)


def load_items(atlases):
    man = pd.read_parquet(C.bm_dir() / "manifest.parquet")
    cond = pd.read_parquet(C.bm_dir() / "conditions.parquet")
    wt = cond[cond.condition == "wt"].drop_duplicates("item_id").set_index("item_id")
    man = man[man.atlas.isin(atlases)].reset_index(drop=True)
    man["sentence"] = wt.loc[man.item_id, "sentence"].to_numpy()
    return man


def bog_matrix(sentences, vocab, rank_weighted=False):
    col = {g: j for j, g in enumerate(vocab)}
    rows, cols, vals = [], [], []
    for i, s in enumerate(sentences):
        genes = s.split(" ")
        n = len(genes)
        for r, g in enumerate(genes):
            j = col.get(g)
            if j is not None:
                rows.append(i)
                cols.append(j)
                vals.append((C.N_GENES - r) / C.N_GENES if rank_weighted else 1.0)
    return sp.csr_matrix((np.asarray(vals, np.float32), (rows, cols)), shape=(len(sentences), len(vocab)))


def bog_vocab(sentences, min_count=5, cap=10000):
    cnt = Counter(g for s in sentences for g in set(s.split(" ")))
    v = [g for g, c in cnt.most_common() if c >= min_count][:cap]
    return v


def features(man: pd.DataFrame, name: str, per_atlas: bool):
    """Feature matrix aligned with man rows (dense float32). 'a+b' = the two feature sets side by side."""
    if "+" in name:
        return np.hstack([features(man, n, per_atlas) for n in name.split("+")])
    if name in ("bog", "bog_rank"):
        out = np.zeros((len(man), 0), np.float32)
        tr = man.split == "train"
        vocab = bog_vocab(man.sentence[tr])
        return bog_matrix(man.sentence, vocab, rank_weighted=(name == "bog_rank")).toarray()
    if name == "hvg":
        assert per_atlas, "hvg is per atlas (atlas-specific gene sets)"
        at = man.atlas.iat[0]
        H = sp.load_npz(C.bm_dir() / "items" / f"hvg_{at}.npz").toarray()
        ids = json.loads((C.bm_dir() / "items" / f"hvg_{at}.json").read_text())["item_ids"]
        pos = {k: i for i, k in enumerate(ids)}
        return H[[pos[k] for k in man.item_id]]
    if name.startswith("cw_"):
        key = {"cw_zcw": "zcw_intact", "cw_gf": "gf_intact"}[name]
        out = []
        for at, g in man.groupby("atlas", sort=False):
            mats, pos = [], {}
            for part in ("eval", "train"):
                z = np.load(C.R / "bm" / "cellwhisperer" / "emb" / f"{at}_{part}.npz")
                off = sum(len(x) for x in mats)
                pos.update({int(r): off + i for i, r in enumerate(z["ids"].astype(int))})
                mats.append(z[key])
            M = np.concatenate(mats)
            out.append(pd.DataFrame(M[[pos[int(r)] for r in g.row]], index=g.index))
        return pd.concat(out).loc[man.index].to_numpy(np.float32)
    raise KeyError(name)


def donor_groups(donors: np.ndarray, k: int = 5, seed: int = 0):
    u = sorted(set(donors))
    rng = np.random.RandomState(seed)
    rng.shuffle(u)
    k = min(k, len(u))
    return {d: i % k for i, d in enumerate(u)}, k


def run_probe(man: pd.DataFrame, X: np.ndarray, tag: str, Cs=None):
    """Fit on train, predict eval: cell-disjoint (whole pool) and donor-disjoint (donor-group folds)."""
    tr = (man.split == "train").to_numpy()
    ev = ~tr
    y = man.gold.to_numpy().astype(str)
    don = man.cluster.to_numpy().astype(str)
    t0 = time.time()
    Pe, cl, Cbest = P.fit_predict(X[tr], y[tr], X[ev], Cs=Cs or CS, groups_tr=don[tr])
    pred_cell = cl[Pe.argmax(1)]
    gmap, k = donor_groups(don[ev])
    pred_don = np.array([None] * ev.sum(), dtype=object)
    gi = np.array([gmap[d] for d in don[ev]])
    ev_idx = np.where(ev)[0]
    for g in range(k):
        held = set(d for d, v in gmap.items() if v == g)
        trm = tr & ~np.isin(don, list(held))
        if len(set(y[trm])) < 2:
            continue
        p, c2, _ = P.fit_predict(X[trm], y[trm], X[ev_idx[gi == g]], Cs=(Cbest,))
        pred_don[gi == g] = c2[p.argmax(1)]
    print(f"[probe] {tag}: C={Cbest} cell-disjoint acc {np.mean(pred_cell == y[ev]):.3f} donor-disjoint acc "
          f"{np.mean(pred_don == y[ev]):.3f} ({time.time() - t0:.0f}s; train {tr.sum()}, eval {ev.sum()}, "
          f"donor groups {k})", flush=True)
    return pd.DataFrame({"item_id": man.item_id[ev].to_numpy(), "atlas": man.atlas[ev].to_numpy(),
                         "gold": y[ev], "pred_cell": pred_cell, "pred_donor": pred_don,
                         "correct_cell": (pred_cell == y[ev]).astype(float),
                         "correct_donor": (pred_don == y[ev]).astype(float), "C": Cbest,
                         "n_train": int(tr.sum())})


def transfer(atlases, conds=("wt", "shuf_order", "resample", "deg_strong_f1.0", "nondeg_matched_f1.0",
                              "deg_strong_f0.5", "nondeg_matched_f0.5")):
    """The per-atlas bag-of-genes probe (fit on the train pool's intact sentences, C from pred_bog) applied to the
    eval cells' sentence under each C2S condition: how much cell-type signal survives each perturbation, next to
    the model's accuracy on the same perturbed inputs. Writes probes/transfer_bog.parquet."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    man_all = load_items(atlases)
    cond = pd.read_parquet(C.bm_dir() / "conditions.parquet")
    cond = cond[(cond.split == "eval") & cond.condition.isin(conds)]
    Cs = pd.read_parquet(C.bm_dir() / "probes" / "pred_bog.parquet")
    rows = []
    for at in atlases:
        m = man_all[man_all.atlas == at].reset_index(drop=True)
        tr = m[m.split == "train"]
        vocab = bog_vocab(tr.sentence)
        Cbest = float(Cs[(Cs.atlas == at) & (Cs.scope == "per_atlas")].C.iat[0])
        clf = make_pipeline(StandardScaler(), LogisticRegression(C=Cbest, max_iter=2000))
        clf.fit(bog_matrix(tr.sentence, vocab).toarray(), tr.gold.to_numpy())
        ev = m[m.split == "eval"].set_index("item_id")
        for c in conds:
            g = cond[(cond.condition == c) & cond.item_id.isin(ev.index)]
            pred = clf.predict(bog_matrix(g.sentence, vocab).toarray())
            rows.append(pd.DataFrame({"item_id": g.item_id.to_numpy(), "atlas": at, "condition": c,
                                      "pred": pred, "correct": (pred == ev.loc[g.item_id, "gold"].to_numpy()).astype(float)}))
            print(f"[transfer] {at} {c}: probe acc {rows[-1].correct.mean():.3f}", flush=True)
    pd.concat(rows).to_parquet(C.bm_dir() / "probes" / "transfer_bog.parquet", index=False)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", nargs="+", default=["bog", "bog_rank", "hvg"])
    ap.add_argument("--atlas", nargs="+", default=C.ATLAS_ORDER)
    ap.add_argument("--pooled", action="store_true", help="also fit one pooled probe (non-hvg features)")
    ap.add_argument("--tag", default="")
    ap.add_argument("--transfer", action="store_true", help="only run transfer() (bog probe on perturbed inputs)")
    ap.add_argument("--Cs", nargs="*", type=float, default=None, help="override the C grid")
    a = ap.parse_args(argv)
    if a.transfer:
        transfer(a.atlas)
        return
    man_all = load_items(a.atlas)
    out = C.bm_dir() / "probes"
    out.mkdir(parents=True, exist_ok=True)
    for f in a.features:
        res = []
        for at in a.atlas:
            m = man_all[man_all.atlas == at].reset_index(drop=True)
            X = features(m, f, per_atlas=True)
            res.append(run_probe(m, X, f"{f}/{at}", Cs=tuple(a.Cs) if a.Cs else None))
        df = pd.concat(res, ignore_index=True)
        df["scope"] = "per_atlas"
        if a.pooled and "hvg" not in f:
            m = man_all.reset_index(drop=True)
            X = features(m, f, per_atlas=False)
            onehot = pd.get_dummies(m.atlas).to_numpy(np.float32)
            pooled = run_probe(m, np.hstack([X, onehot]), f"{f}/pooled", Cs=tuple(a.Cs) if a.Cs else None)
            pooled["scope"] = "pooled"
            df = pd.concat([df, pooled], ignore_index=True)
        df.to_parquet(out / f"pred_{f.replace('+', '_plus_')}{a.tag}.parquet", index=False)
    # text-only references
    rows = []
    for at in a.atlas:
        m = man_all[man_all.atlas == at]
        ev = m[m.split == "eval"]
        rows.append({"atlas": at, "n_eval": len(ev), "n_types": ev.gold.nunique(),
                     "majority_share": float(ev.gold.value_counts(normalize=True).iloc[0]),
                     "uniform_chance": float(np.mean([1 / len(json.loads(o)) for o in ev.options]))})
    pd.DataFrame(rows).to_csv(out / "text_reference.csv", index=False)


if __name__ == "__main__":
    main()
