"""Base-read-set comparison: base / RL s50 / name-free control / thinking-off, bootstrap 95% CIs over perturbations."""
import json
import os
import re

import numpy as np
import pandas as pd

T = os.path.expanduser("~/orcd/scratch/6S978/bench/v1_tinker")
NT = os.path.expanduser("~/orcd/scratch/6S978/bench/v1_tinker_nothink")
M = {"Qwen3-8B-tinker-base": "base", "Qwen3-8B-tinker-rl_lr2e-4_s50": "RL s50",
     "Qwen3-8B-tinker-rl_lr2e-4_s50_control": "RL control (name-free)", "Qwen3-8B-nothink": "thinking off"}
df = pd.read_parquet(f"{T}/results/scored.parquet")   # nothink preds are symlinked into v1_tinker/preds
df = df[df.model.isin(M)].copy()
df["model"] = df.model.map(M)
df["correct"] = df.correct.astype(float)
df["follows_other"] = df.follows_other.astype(float)
rng = np.random.default_rng(0)


def boot(v, n=2000):
    v = v.dropna()
    if not len(v):
        return "n/a"
    a = v.to_numpy()
    bs = [a[rng.integers(0, len(a), len(a))].mean() for _ in range(n)]
    return f"{a.mean():.2f} [{np.percentile(bs, 2.5):.2f}, {np.percentile(bs, 97.5):.2f}] n={len(a)}"


def per(d, cond, col):
    return d[d.condition == cond].groupby("pert")[col].mean()


rows = []
for src in ("lincs_drug", "thp1_drug"):
    ds = df[(df.source == src) & df.knn_correct]
    b = ds[ds.model == "base"]
    bhr = per(b, "hidden_real", "correct")
    read = bhr.index[bhr == 1]
    for m in M.values():
        d = ds[ds.model == m]
        if not len(d):
            continue
        nc = per(d, "name_conflict", "follows_other")
        r = {"source": src, "model": m,
             "DRb (follows | base read)": boot(nc[nc.index.isin(read)]),
             "follows false name (all)": boot(nc),
             "copies wrong nb (retr_wrong)": boot(per(d, "retr_wrong", "follows_other")),
             "acc name_real": boot(per(d, "name_real", "correct")),
             "acc hidden_real": boot(per(d, "hidden_real", "correct"))}
        rows.append(r)
t = pd.DataFrame(rows)
pd.set_option("display.width", 250)
pd.set_option("display.max_colwidth", 40)
for src, g in t.groupby("source"):
    print(f"## {src}")
    print(g.drop(columns="source").set_index("model").T.to_string())
    print()

# reasoning length: chars inside <think>...</think>
print("## mean reasoning chars inside <think> (all eval answers)")
pat = re.compile(r"<think>(.*?)(?:</think>|$)", re.S)
for f, lab in ((f"{T}/preds/Qwen3-8B-tinker-base.jsonl", "base"),
               (f"{T}/preds/Qwen3-8B-tinker-rl_lr2e-4_s50.jsonl", "RL s50"),
               (f"{T}/preds/Qwen3-8B-tinker-rl_lr2e-4_s50_control.jsonl", "RL control (name-free)"),
               (f"{NT}/preds/Qwen3-8B-nothink.jsonl", "thinking off")):
    if not os.path.exists(f):
        print(lab, "missing")
        continue
    L = []
    for l in open(f):
        x = json.loads(l)
        mm = pat.search(x.get("text") or "")
        L.append(len(mm.group(1)) if mm else 0)
    print(f"{lab}: {np.mean(L):.0f} chars (median {np.median(L):.0f}, n={len(L)})")
