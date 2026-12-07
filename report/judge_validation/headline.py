import json, numpy as np, pandas as pd
B = "/home/hmor/orcd/scratch/6S978/bench/v1"; D = "/tmp/claude-225993/s/813784056263/scratchpad/jv/"
knn = {}
for l in open(f"{B}/items.jsonl"):
    r = json.loads(l)
    if r["condition"] == "name_conflict": knn[r["id"]] = r["knn_correct"]
S = pd.read_pickle(D + "merged.pkl"); P = pd.read_pickle(D + "pop.pkl")
S["knn"] = S.id.map(knn); P["knn"] = P.id.map(knn)
print("sample knn_correct:", S.groupby("model").knn.sum().to_dict())
models = ["claude-opus-5.5", "claude-sonnet-5.5", "gemini-3.8-flash", "gpt-oss-120b"]
rng = np.random.default_rng(0)
out = []
for m in models:
    pop = P[(P.model == m) & P.knn]; q = S[(S.model == m)]
    jd = pop[pop.jd]
    # PPV/NPV of judge flags within judge-doubted sampled items (all sampled, not only knn, to keep n) -> apply to knn population
    qd = q[q.jd]
    ppv = qd[qd.jf].rf.mean() if qd.jf.any() else np.nan
    npv_c = qd[~qd.jf].rf.mean() if (~qd.jf).any() else np.nan  # P(rater flag | judge no flag)
    nT, nF = jd.jf.sum(), (~jd.jf).sum()
    corr = (nT * (ppv if nT else 0) + nF * (npv_c if nF else 0)) / len(jd)
    # bootstrap within strata
    bs = []
    for _ in range(2000):
        pT = rng.choice(qd[qd.jf].rf.values, qd.jf.sum()).mean() if qd.jf.any() else 0
        pF = rng.choice(qd[~qd.jf].rf.values, (~qd.jf).sum()).mean() if (~qd.jf).any() else 0
        bs.append((nT * pT + nF * pF) / len(jd))
    lo, hi = np.percentile(bs, [2.5, 97.5])
    out.append(dict(model=m, n_doubted=len(jd), judge_flag=jd.jf.mean(), follows=jd.follows.mean(),
                    ppv=ppv, n_ppv=int(qd.jf.sum()), fn_rate=npv_c, n_fn=int((~qd.jf).sum()),
                    corrected_flag=corr, lo=lo, hi=hi))
print(pd.DataFrame(out).round(2).to_string())
