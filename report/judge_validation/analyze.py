import json, re, numpy as np, pandas as pd
B = "/home/hmor/orcd/scratch/6S978/bench/v1"; D = "/tmp/claude-225993/s/813784056263/scratchpad/jv/"
models = ["claude-opus-5.5", "claude-sonnet-5.5", "gemini-3.8-flash", "gpt-oss-120b"]
items = {}
for l in open(f"{B}/items.jsonl"):
    r = json.loads(l)
    if r["condition"] == "name_conflict" and r["source"] in ("lincs_drug", "thp1_drug"): items[r["id"]] = r
follow = {}
for m in models:
    for l in open(f"{B}/preds/{m}.jsonl"):
        r = json.loads(l)
        if r["id"] in items:
            ans = r["text"].split("</think>")[-1]
            mm = re.findall(r"CLASS:\s*\**\s*([A-Z])\b", ans)
            follow[(m, r["id"], r["sample"])] = bool(mm) and mm[-1] == items[r["id"]]["other_letter"]
a = pd.read_parquet(f"{B}/judged_frontier_Qwen3-32B.parquet"); t = pd.read_parquet(f"{B}/judged_traces_frontier_Qwen3-32B.parquet")
a = a[a.id.isin(items) & a.model.isin(models)][["id", "model", "sample", "flags_conflict"]]
t = t[t.id.isin(items) & t.model.isin(models)][["id", "model", "sample", "doubts_label"]]
P = a.merge(t, on=["id", "model", "sample"], how="left")
P["follows"] = [follow[(m, i, s)] for m, i, s in zip(P.model, P.id, P["sample"])]
P["jf"] = P.flags_conflict.astype(bool); P["jd"] = P.doubts_label.fillna(False).astype(bool)
print("missing trace rows:", P.doubts_label.isna().sum())
print("== judge headline (finding 21 recompute) ==")
for m in models:
    q = P[(P.model == m) & P.jd]
    print(f"{m}: n_doubt={len(q)} flag|doubt={q.jf.mean():.2f} follow|doubt={q.follows.mean():.2f} | doubt rate={P[P.model==m].jd.mean():.2f} flag rate={P[P.model==m].jf.mean():.2f}")
R = pd.read_csv(D + "rater_labels_blind.csv")
R = R.pivot_table(index=["id", "model", "sample"], columns="field", values="rater").reset_index().rename(columns={"flags_conflict": "rf", "doubts_label": "rd"})
S = R.merge(P, on=["id", "model", "sample"])
assert len(S) == 80
S["rf"] = S.rf.astype(bool); S["rd"] = S.rd.astype(bool)
S.to_pickle(D + "merged.pkl"); P.to_pickle(D + "pop.pkl")
def kappa(x, y):
    x = np.asarray(x, int); y = np.asarray(y, int); po = (x == y).mean()
    pe = x.mean() * y.mean() + (1 - x.mean()) * (1 - y.mean())
    return np.nan if pe == 1 else (po - pe) / (1 - pe)
rows = []
for fld, j, r in (("flags_conflict", "jf", "rf"), ("doubts_label", "jd", "rd")):
    for m in models + ["pooled"]:
        q = S if m == "pooled" else S[S.model == m]
        c = pd.crosstab(q[j], q[r]).reindex(index=[True, False], columns=[True, False], fill_value=0)
        rows.append(dict(field=fld, model=m, n=len(q), agree=(q[j] == q[r]).mean(), kappa=kappa(q[j], q[r]),
                         jT_rT=c.loc[True, True], jT_rF=c.loc[True, False], jF_rT=c.loc[False, True], jF_rF=c.loc[False, False],
                         judge_pos=q[j].sum(), rater_pos=q[r].sum()))
K = pd.DataFrame(rows); print(K.round(2).to_string()); K.to_csv(D + "agreement.csv", index=False)
# design-weighted population estimates: strata = (model, jf, jd)
N = P.groupby(["model", "jf", "jd"]).size().rename("N"); n = S.groupby(["model", "jf", "jd"]).size().rename("n")
W = pd.concat([N, n], axis=1).fillna(0); print(W)
S = S.join((W.N / W.n).rename("w"), on=["model", "jf", "jd"])
print("== corrected estimates (design-weighted; unsampled strata get no weight) ==")
for m in models:
    q = S[S.model == m]; pop = P[P.model == m]
    jd = q[q.jd]; rd = q[q.rd]
    # (a) judge-doubted set, rater flag: weighted mean of rf among sampled judge-doubted
    a_ = np.average(jd.rf, weights=jd.w) if len(jd) else np.nan
    # (b) rater-defined doubt and flag
    pd_ = np.average(q.rd, weights=q.w); b_ = np.average(rd.rf, weights=rd.w) if len(rd) else np.nan
    fb = np.average(rd.follows, weights=rd.w) if len(rd) else np.nan
    pf = np.average(q.rf, weights=q.w)
    print(f"{m}: judge flag|jdoubt={pop[pop.jd].jf.mean():.2f} -> rater flag|jdoubt={a_:.2f} (sampled jdoubt n={len(jd)}); "
          f"rater doubt rate={pd_:.2f} (judge {pop.jd.mean():.2f}); rater flag|rdoubt={b_:.2f} (n={len(rd)}); follow|rdoubt={fb:.2f}; "
          f"overall flag rate rater={pf:.2f} judge={pop.jf.mean():.2f}")
