import json, pandas as pd, numpy as np
B = "/home/hmor/orcd/scratch/6S978/bench/v1"
OUT = "/tmp/claude-225993/s/813784056263/scratchpad/jv"
items = {}
for l in open(f"{B}/items.jsonl"):
    r = json.loads(l)
    if r["condition"] == "name_conflict" and r["source"] in ("lincs_drug", "thp1_drug"):
        items[r["id"]] = r["source"]
a = pd.read_parquet(f"{B}/judged_frontier_Qwen3-32B.parquet")
t = pd.read_parquet(f"{B}/judged_traces_frontier_Qwen3-32B.parquet")
models = ["claude-opus-5.5", "claude-sonnet-5.5", "gemini-3.8-flash", "gpt-oss-120b"]
a = a[a.id.isin(items) & a.model.isin(models)][["id", "model", "sample", "flags_conflict"]]
t = t[t.id.isin(items) & t.model.isin(models)][["id", "model", "sample", "doubts_label"]]
d = a.merge(t, on=["id", "model", "sample"], how="left")
d = d[d.flags_conflict.notna()]
rng = np.random.default_rng(0)
picks = []
for m in models:
    dm = d[d.model == m]
    nf = min(10, int((dm.flags_conflict == True).sum()))
    for f, k in ((True, nf), (False, 20 - nf)):
        df_ = dm[dm.flags_conflict == f]
        pos = df_[df_.doubts_label == True]; neg = df_[df_.doubts_label != True]
        npos = min(k // 2, len(pos)); nneg = min(k - npos, len(neg)); npos = min(k - nneg, len(pos))
        for g, n in ((pos, npos), (neg, nneg)):
            if n: picks.append(g.iloc[rng.choice(len(g), n, replace=False)])
s = pd.concat(picks)
s = s.iloc[rng.permutation(len(s))][["id", "model", "sample"]].reset_index(drop=True)  # strata dropped, order shuffled
s["source"] = s.id.map(items)
s.to_csv(f"{OUT}/sample_ids.csv", index=False)
print(s.model.value_counts().to_string()); print(s.source.value_counts().to_string())
print("population sizes:", d.groupby("model").size().to_dict())
