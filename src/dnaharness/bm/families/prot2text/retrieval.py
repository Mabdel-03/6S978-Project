"""Retrieval baselines on the generation metric itself (BioBERT BERTScore F1), so the BERTScore row of the
survey table has text / bio / joint references next to Prot2Text-V2.

For each eval protein (3,917, <= 1,021 aa) copy the UniProt function text of the most similar TRAIN protein:
  text_full   name TF-IDF cosine (word 1-2 + char 3-5) over the full 248k train split, + 0.05 if same taxon
  text        same over the 60k train pool (the pool that has embeddings)
  bio         cosine of standardised mean-pooled ESM2 (Prot2Text-V2's encoder) over the 60k pool
  joint       text + w * bio cosine over the 60k pool; w tuned on the pool's name-hash holdout (category agreement
              of the retrieved function, retrieving from non-holdout rows)
  oracle_cat  (diagnostic only) not computed
Scored with BioMirage's Scorers (BioBERT-large layer 24, 495-token retokenisation). GPU (torch matmul + BERTScore).

    python -m dnaharness.bm.families.prot2text.retrieval     # -> R/bm/prot2text/retrieval.parquet, results/.../bertscore_retrieval.csv
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

from dnaharness.bm.families.prot2text import BIOMIRAGE, BM, RESULTS
from dnaharness.bm.families.prot2text import targets as T
from dnaharness.bm.families.prot2text.probes import holdout_mask, load_emb, load_manifest


def tfidf_fit(names):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.pipeline import FeatureUnion
    fu = FeatureUnion([("w", TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=1, token_pattern=r"(?u)\b\w+\b",
                                             sublinear_tf=True)),
                       ("c", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2, sublinear_tf=True))])
    return fu.fit(names)


def l2n(X):
    from sklearn.preprocessing import normalize
    return normalize(X)


def argmax_sim(Q, D, tax_q, tax_d, bonus=0.05, block=512):
    """argmax_j cos(q, d_j) + bonus*[taxon equal]; Q, D sparse L2-normalised."""
    out = np.zeros(Q.shape[0], int)
    td = pd.Series(tax_d).astype("category")
    codes_d = td.cat.codes.values
    cat = {c: i for i, c in enumerate(td.cat.categories)}
    codes_q = np.array([cat.get(t, -1) for t in tax_q])
    for s in range(0, Q.shape[0], block):
        S = (Q[s:s + block] @ D.T).toarray()
        S += bonus * (codes_q[s:s + block, None] == codes_d[None, :])
        out[s:s + block] = S.argmax(1)
    return out


def main():
    import torch
    man = load_manifest()
    tr = man[man.split == "train"].reset_index(drop=True)
    ev = man[(man.split == "eval") & man.within_1021].reset_index(drop=True)
    full = pd.read_parquet(BIOMIRAGE / "data" / "train.parquet")
    full["name_str"] = full["Full Name"].fillna("unknown").astype(str)
    full["taxon_str"] = full.taxon.fillna("unknown").astype(str)
    picks = {}
    # text_full
    v = tfidf_fit(full.name_str.values)
    Df, Qf = l2n(v.transform(full.name_str.values)), l2n(v.transform(ev.name_str.values))
    j = argmax_sim(Qf, Df, ev.taxon_str.values, full.taxon_str.values)
    picks["text_full"] = full.function.values[j]
    # pool text
    v = tfidf_fit(tr.name_str.values)
    Dp, Qp = l2n(v.transform(tr.name_str.values)), l2n(v.transform(ev.name_str.values))
    j = argmax_sim(Qp, Dp, ev.taxon_str.values, tr.taxon_str.values)
    picks["text"] = tr.function_text.values[j]
    # bio (GPU cosine)
    Xt, Xe = load_emb("p2t_esm_mean", tr.item_id), load_emb("p2t_esm_mean", ev.item_id)
    mu, sd = Xt.mean(0), Xt.std(0) + 1e-6
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    A = torch.nn.functional.normalize(torch.tensor((Xt - mu) / sd, device=dev), dim=1)
    Bq = torch.nn.functional.normalize(torch.tensor((Xe - mu) / sd, device=dev), dim=1)
    Sb = (Bq @ A.T)
    picks["bio"] = tr.function_text.values[Sb.argmax(1).cpu().numpy()]
    # joint: tune w on the pool holdout (retrieve from non-holdout rows), category agreement
    hold = holdout_mask(tr.name_str)
    codes = {t: i for i, t in enumerate(sorted(set(tr.taxon_str) | set(ev.taxon_str)))}
    ctr = torch.tensor([codes[t] for t in tr.taxon_str], device=dev)
    cev = torch.tensor([codes[t] for t in ev.taxon_str], device=dev)
    hi, ni = np.where(hold)[0], np.where(~hold)[0]
    St_h = torch.tensor((Dp[hi] @ Dp[ni].T).toarray().astype(np.float32), device=dev)
    St_h += 0.05 * (ctr[hi][:, None] == ctr[ni][None, :]).float()
    Sb_h = A[hi] @ A[ni].T
    ycat = tr.y_category.values
    best = (-1, None)
    for w in (0.0, 0.25, 0.5, 1.0, 2.0, 4.0, 1e3):
        jj = (St_h + w * Sb_h).argmax(1).cpu().numpy()
        acc = float((ycat[ni][jj] == ycat[hi]).mean())
        print(f"joint w={w}: holdout category agreement {acc:.4f}", flush=True)
        if acc > best[0]:
            best = (acc, w)
    w = best[1]
    del St_h, Sb_h
    St = np.zeros((len(ev), len(tr)), np.float32)
    for s in range(0, len(ev), 512):
        St[s:s + 512] = (Qp[s:s + 512] @ Dp.T).toarray()
    St = torch.tensor(St, device=dev)
    St += 0.05 * (cev[:, None] == ctr[None, :]).float()
    picks["joint"] = tr.function_text.values[(St + w * Sb).argmax(1).cpu().numpy()]
    df = pd.DataFrame({"item_id": ev.item_id, "reference": ev.function_text, **{f"ret_{k}": v for k, v in picks.items()}})
    df["joint_w"] = w
    # BERTScore (BioMirage Scorers)
    sys.path.insert(0, os.environ["BM_DRIVER"])
    from scoring import Scorers
    sc = Scorers(device=dev, which=("biobert",))
    for k in picks:
        _, _, F = sc.bertscore("biobert", df[f"ret_{k}"].tolist(), df.reference.tolist())
        df[f"biobert_{k}"] = F
        df[f"cat_{k}"] = [T.category(x) for x in df[f"ret_{k}"]]
        print(k, float(F.mean()), flush=True)
    df.to_parquet(BM / "retrieval.parquet", index=False)
    rows = []
    rng = np.random.default_rng(0)
    I = rng.integers(0, len(df), (2000, len(df)))
    for k in picks:
        x = df[f"biobert_{k}"].values
        m = x[I].mean(1)
        rows.append({"predictor": f"retrieval_{k}", "n": len(df), "biobert_f1": x.mean(),
                     "ci_lo": np.quantile(m, .025), "ci_hi": np.quantile(m, .975),
                     "category_acc": float((df[f"cat_{k}"] == ev.y_category.values).mean())})
    RESULTS.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(RESULTS / "bertscore_retrieval.csv", index=False)
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
