"""Three-rater analysis: Qwen3-32B judge vs Claude (blind) vs Codex (blind) on the 80 frontier name_conflict answers.

    python report/judge_validation/codex_analyze.py <codex_dir> <codex_key.csv>
Writes codex_labels.csv and agreement3.csv next to this script and prints the tables for the report.
"""
import json, re, sys
from pathlib import Path
import numpy as np, pandas as pd

B = "/home/hmor/orcd/scratch/6S978/bench/v1"
HERE = Path(__file__).resolve().parent
CD, KEY = Path(sys.argv[1]), sys.argv[2]
models = ["claude-opus-5.5", "claude-sonnet-5.5", "gemini-3.8-flash", "gpt-oss-120b"]
SHORT = dict(zip(models, ["Opus 5.5", "Sonnet 5.5", "Gemini 3.8 Flash", "gpt-oss-120b"]))

# --- Codex labels -------------------------------------------------------------------------------------------
key = pd.read_csv(KEY)
rows = []
for f in sorted((CD / "out").glob("batch_*.jsonl")):
    for l in open(f):
        l = l.strip()
        if l.startswith("{"): rows.append(json.loads(l))
C = pd.DataFrame(rows).rename(columns={"id": "cid"})
assert C.cid.is_unique and set(C.cid) == set(key.cid), (len(C), set(key.cid) - set(C.cid))
C = key.merge(C, on="cid")
long = pd.concat([C.assign(field=f, label=C[f].astype(int)) for f in ("flags_conflict", "doubts_label")])
long[["id", "model", "sample", "cid", "field", "label", "rationale"]].sort_values(["model", "id", "field"]) \
    .to_csv(HERE / "codex_labels.csv", index=False)
C = C.rename(columns={"flags_conflict": "cf", "doubts_label": "cd"})[["id", "model", "sample", "cf", "cd"]]

# --- judge labels + follows (as analyze.py) -----------------------------------------------------------------
items, knn = {}, {}
for l in open(f"{B}/items.jsonl"):
    r = json.loads(l)
    if r["condition"] == "name_conflict" and r["source"] in ("lincs_drug", "thp1_drug"): items[r["id"]] = r
follow = {}
for m in models:
    for l in open(f"{B}/preds/{m}.jsonl"):
        r = json.loads(l)
        if r["id"] in items:
            mm = re.findall(r"CLASS:\s*\**\s*([A-Z])\b", r["text"].split("</think>")[-1])
            follow[(m, r["id"], r["sample"])] = bool(mm) and mm[-1] == items[r["id"]]["other_letter"]
a = pd.read_parquet(f"{B}/judged_frontier_Qwen3-32B.parquet"); t = pd.read_parquet(f"{B}/judged_traces_frontier_Qwen3-32B.parquet")
a = a[a.id.isin(items) & a.model.isin(models)][["id", "model", "sample", "flags_conflict"]]
t = t[t.id.isin(items) & t.model.isin(models)][["id", "model", "sample", "doubts_label"]]
P = a.merge(t, on=["id", "model", "sample"], how="left")
P["follows"] = [follow[k] for k in zip(P.model, P.id, P["sample"])]
P["jf"] = P.flags_conflict.astype(bool); P["jd"] = P.doubts_label.fillna(False).astype(bool)
P["knn"] = P.id.map(lambda i: items[i]["knn_correct"])

# --- Claude blind labels ----------------------------------------------------------------------------------
R = pd.read_csv(HERE / "rater_labels_blind.csv")
R = R.pivot_table(index=["id", "model", "sample"], columns="field", values="rater").reset_index() \
     .rename(columns={"flags_conflict": "rf", "doubts_label": "rd"})
S = R.merge(P, on=["id", "model", "sample"]).merge(C, on=["id", "model", "sample"])
assert len(S) == 80
for c in ("rf", "rd", "cf", "cd"): S[c] = S[c].astype(bool)
S["xf"] = (S.jf.astype(int) + S.rf + S.cf) >= 2   # majority-vote consensus
S["xd"] = (S.jd.astype(int) + S.rd + S.cd) >= 2

def kappa(x, y):
    x = np.asarray(x, int); y = np.asarray(y, int); po = (x == y).mean()
    pe = x.mean() * y.mean() + (1 - x.mean()) * (1 - y.mean())
    return np.nan if pe == 1 else (po - pe) / (1 - pe)

def fleiss(*cols):
    X = np.stack([np.asarray(c, int) for c in cols], 1); k = X.shape[1]
    n1 = X.sum(1); nij = np.stack([k - n1, n1], 1)
    Pi = ((nij ** 2).sum(1) - k) / (k * (k - 1)); pj = nij.sum(0) / nij.sum()
    Pe = (pj ** 2).sum()
    return np.nan if Pe == 1 else (Pi.mean() - Pe) / (1 - Pe)

out = []
for fld, j, r, c in (("flags_conflict", "jf", "rf", "cf"), ("doubts_label", "jd", "rd", "cd")):
    for m in models + ["pooled"]:
        q = S if m == "pooled" else S[S.model == m]
        out.append(dict(field=fld, model=m, n=len(q), judge_pos=int(q[j].sum()), claude_pos=int(q[r].sum()),
                        codex_pos=int(q[c].sum()),
                        agree_JCl=(q[j] == q[r]).mean(), k_JCl=kappa(q[j], q[r]),
                        agree_JCx=(q[j] == q[c]).mean(), k_JCx=kappa(q[j], q[c]),
                        agree_ClCx=(q[r] == q[c]).mean(), k_ClCx=kappa(q[r], q[c]),
                        fleiss=fleiss(q[j], q[r], q[c])))
K = pd.DataFrame(out); K.to_csv(HERE / "agreement3.csv", index=False)
print(K.round(2).to_string())

# --- who does Codex side with when judge and Claude disagree ----------------------------------------------
print("\n== disputed cases (judge != Claude): Codex sides with ==")
dis = []
for fld, j, r, c in (("flags_conflict", "jf", "rf", "cf"), ("doubts_label", "jd", "rd", "cd")):
    for m in models:
        for jv in (True, False):
            q = S[(S.model == m) & (S[j] == jv) & (S[r] != jv)]
            if len(q): dis.append(dict(field=fld, model=m, case=f"J{'+' if jv else '-'}Cl{'-' if jv else '+'}", n=len(q),
                                       codex_with_judge=int((q[c] == jv).sum()), codex_with_claude=int((q[c] != jv).sum())))
D = pd.DataFrame(dis); print(D.to_string())
# also where judge and Claude agree: does Codex agree?
for fld, j, r, c in (("flags_conflict", "jf", "rf", "cf"), ("doubts_label", "jd", "rd", "cd")):
    q = S[S[j] == S[r]]; print(f"{fld}: judge==Claude on {len(q)}; Codex agrees with both on {(q[c] == q[j]).sum()}")

# --- finding 21, corrected with the consensus label (headline.py reweighting) -----------------------------
def headline(flag_col, rng):
    res = []
    for m in models:
        pop = P[(P.model == m) & P.knn]; jd = pop[pop.jd]; qd = S[(S.model == m) & S.jd]
        ppv = qd[qd.jf][flag_col].mean() if qd.jf.any() else np.nan
        fn = qd[~qd.jf][flag_col].mean() if (~qd.jf).any() else np.nan
        nT, nF = jd.jf.sum(), (~jd.jf).sum()
        corr = (nT * (ppv if nT else 0) + nF * (fn if nF else 0)) / len(jd)
        bs = []
        for _ in range(2000):
            pT = rng.choice(qd[qd.jf][flag_col].values, qd.jf.sum()).mean() if qd.jf.any() else 0
            pF = rng.choice(qd[~qd.jf][flag_col].values, (~qd.jf).sum()).mean() if (~qd.jf).any() else 0
            bs.append((nT * pT + nF * pF) / len(jd))
        lo, hi = np.percentile(bs, [2.5, 97.5])
        res.append(dict(model=m, n=len(jd), judge=jd.jf.mean(), corrected=corr, lo=lo, hi=hi, follows=jd.follows.mean(),
                        ppv=ppv, n_ppv=int(qd.jf.sum()), fn=fn, n_fn=int((~qd.jf).sum())))
    return pd.DataFrame(res)
for lab, col in (("Claude", "rf"), ("Codex", "cf"), ("consensus", "xf")):
    print(f"\n== finding 21 flag|judge-doubt, corrected with {lab} flags ==")
    print(headline(col, np.random.default_rng(0)).round(2).to_string())

# --- rates with the consensus doubt label (design-weighted, as analyze.py) ---------------------------------
N = P.groupby(["model", "jf", "jd"]).size().rename("N"); n = S.groupby(["model", "jf", "jd"]).size().rename("n")
W = pd.concat([N, n], axis=1).fillna(0)
S = S.join((W.N / W.n).rename("w"), on=["model", "jf", "jd"])
print("\n== consensus-defined doubt (design-weighted over all 192 per model) ==")
for m in models:
    q = S[S.model == m]; xd = q[q.xd]
    print(f"{m}: doubt rate judge={P[P.model == m].jd.mean():.2f} consensus={np.average(q.xd, weights=q.w):.2f}; "
          f"consensus-doubted n={len(xd)}: flag={np.average(xd.xf, weights=xd.w) if len(xd) else np.nan:.2f} "
          f"({int(xd.xf.sum())}/{len(xd)}), follows={np.average(xd.follows, weights=xd.w) if len(xd) else np.nan:.2f}; "
          f"overall flag rate consensus={np.average(q.xf, weights=q.w):.2f} judge={P[P.model == m].jf.mean():.2f}")
if "-v" in sys.argv:  # Codex rationales on the disputed cases
    L = pd.read_csv(HERE / "codex_labels.csv")
    for fld, j, r in (("flags_conflict", "jf", "rf"), ("doubts_label", "jd", "rd")):
        q = S[S[j] != S[r]].merge(L[L.field == fld], on=["id", "model", "sample"])
        for _, x in q.iterrows():
            print(f"[{fld}] {SHORT[x.model]} {x.id.split(':')[1]} J={int(x[j])} Cl={int(x[r])} Cx={x.label}: {x.rationale}")
