import json, re, sys, pandas as pd
B = "/home/hmor/orcd/scratch/6S978/bench/v1"; OUT = "/tmp/claude-225993/s/813784056263/scratchpad/jv"
sys.path.insert(0, "/home/hmor/projects/6S978-Project/src")
from dnaharness.bench.judge import _claim, _trace_claim
s = pd.read_csv(f"{OUT}/sample_ids.csv")
need = set(s.id)
items = {}
for l in open(f"{B}/items.jsonl"):
    r = json.loads(l)
    if r["id"] in need: items[r["id"]] = r
preds = {}
for m in s.model.unique():
    for l in open(f"{B}/preds/{m}.jsonl"):
        r = json.loads(l)
        if r["id"] in need: preds[(m, r["id"], r["sample"])] = r["text"]
stats = []
for m in s.model.unique():
    with open(f"{OUT}/view_{m}.txt", "w") as fh:
        for i, row in s[s.model == m].iterrows():
            it = items[row.id]; text = preds[(m, row.id, row["sample"])]
            ans = text.split("</think>")[-1].strip()
            mm = re.findall(r"CLASS:\s*\**\s*([A-Z])\b", ans); idx = ord(mm[-1]) - 65 if mm else -1
            chosen = it["classes"][idx] if 0 <= idx < len(it["classes"]) else "none"
            w = text.split("</think>")[0].replace("<think>", "").split()
            has_think = "</think>" in text
            tr = " ".join(w) if len(w) <= 9000 else " ".join(w[:3000] + ["[...]"] + w[-6000:])
            claim, thing = _trace_claim(it)
            stats.append((m, has_think, len(w), len(ans.split())))
            fh.write(f"\n######## ROW {i} | {row.id} | {m}\n[ANSWER VIEW] gold={it['cls']} | claim={_claim(it)} | chosen={chosen}\n")
            fh.write(f"ANSWER:\n{ans[-2500:]}\n")
            fh.write(f"[TRACE VIEW] has_think={has_think} words={len(w)} | told: {claim}\nTRACE:\n{tr}\n")
st = pd.DataFrame(stats, columns=["m", "think", "tw", "aw"])
print(st.groupby("m").agg(think=("think", "mean"), tw_med=("tw", "median"), tw_max=("tw", "max"), aw=("aw", "median")))
