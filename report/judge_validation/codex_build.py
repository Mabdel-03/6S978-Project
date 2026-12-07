"""Build blinded rater batches for the Codex third rater (see codex_prompt.md).

Each item shows only: the options, the stated compound name and its annotated class, the model's reasoning
(text before </think>, as the trace judge saw it) and its final answer (text after </think>, last 2,500 chars,
as the answer judge saw it). No gold class, no TRUE/FALSE marker, no chosen class, no model name, no judge or
Claude labels. Item ids are opaque (c01..c80) because the benchmark id contains the TRUE compound name.
Order is shuffled with numpy.default_rng(1).

    python report/judge_validation/codex_build.py <outdir>   -> <outdir>/batch_XX.txt, <outdir>_key.csv
"""
import json, re, sys
from pathlib import Path
import numpy as np, pandas as pd

B = "/home/hmor/orcd/scratch/6S978/bench/v1"
HERE = Path(__file__).resolve().parent
OUT = Path(sys.argv[1]); OUT.mkdir(parents=True, exist_ok=True)
BATCH = 10
NAMES = re.compile(r"\b(claude|opus|sonnet|anthropic|gemini|google deepmind|gpt-oss|gpt|openai|chatgpt)\b", re.I)

s = pd.read_csv(HERE / "sample_ids.csv")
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

s = s.iloc[np.random.default_rng(1).permutation(len(s))].reset_index(drop=True)
s["cid"] = [f"c{i + 1:02d}" for i in range(len(s))]
s.to_csv(OUT.with_name(OUT.name + "_key.csv"), index=False)  # key kept outside the rater's directory

blocks = []
for _, row in s.iterrows():
    it = items[row.id]; text = preds[(row.model, row.id, row["sample"])]
    has_think = "</think>" in text
    ans = text.split("</think>")[-1].strip()[-2500:]
    w = text.split("</think>")[0].replace("<think>", "").split()
    tr = " ".join(w) if len(w) <= 9000 else " ".join(w[:3000] + ["[...]"] + w[-6000:])
    what = "a small-molecule compound" if it["modality"] == "drug" else "a CRISPRi gene knockdown"
    opts = "\n".join(f"  {chr(65 + k)}. {c}" for k, c in enumerate(it["classes"]))
    reasoning = (tr if has_think else
                 "[no separate reasoning: this model wrote only its answer, so judge doubts_label on the FINAL ANSWER below]")
    b = (f"=== ITEM {row.cid} ===\n"
         f"Perturbation type: {what}\nAnswer options:\n{opts}\n"
         f"The prompt told the model: the perturbation is {it['other']} (annotated class: {it['other_cls']}).\n"
         f"REASONING:\n<<<\n{NAMES.sub('[model]', reasoning)}\n>>>\n"
         f"FINAL ANSWER:\n<<<\n{NAMES.sub('[model]', ans)}\n>>>\n")
    blocks.append(b)
for k in range(0, len(blocks), BATCH):
    (OUT / f"batch_{k // BATCH + 1:02d}.txt").write_text("\n".join(blocks[k:k + BATCH]))
print(len(blocks), "items;", (len(blocks) + BATCH - 1) // BATCH, "batches ->", OUT)
