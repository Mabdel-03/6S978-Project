"""Evidence-vs-label probe of a forward perturbation model (CellGemma, google/cellgemma-e4b).

CellGemma predicts a knockdown's DEGs from (perturbation text, control cell's top-1000 genes "Source",
dataset mean-shift "Mean Global prediction"). For K562 CRISPRi knockdowns from the gene arm of
moa_pilot (ten complexes), we vary one input at a time and ask which input the prediction depends on:

  real            KG sentence of gene A (its functional-partner graph), real K562 control cell
  symbol_only     "Gene knockdown: A" with no KG graph               -> identity alone (memorised?)
  kg_anon         KG graph with A's symbol replaced by GENE_X        -> partner/mechanism text alone
  null_pert       "Gene knockdown: GENE_X", no graph                 -> floor: cell + mean only
  source_shuffle  real KG, Source = 1000 random genes                -> does it read the cell?
  source_tahoe    real KG, Source = a Tahoe cancer-line cell         -> cell-state swap

Scored against the observed Replogle K562 signature of A (Enrichr, target gene removed): signed overlap
of the predicted top-50 up/down with the observed top-50, the complex recovered by nearest-neighbour
lookup of the predicted signature in the labelled pool (A excluded), the complex recovered among the other
knockdowns' predictions under the same condition (cell-agnostic), and Jaccard to the `real` output.
CellGemma was fine-tuned on Replogle K562, so `real` may be partly recall; symbol_only vs kg_anon
separates recall of the name from use of the described mechanism.

  python -m dnaharness.perturb.cellgemma_probe run   --data <pilot>/data --cg <pilot>/cellgemma --out preds_cellgemma.jsonl
  python -m dnaharness.perturb.cellgemma_probe score --data <pilot>/data --preds preds_cellgemma.jsonl
"""
from __future__ import annotations

import argparse
import json
import random
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

MODEL_ID = "google/cellgemma-e4b"
PREAMBLE = ("Examine how the single-cell sample, captured in 'Source:', responds transcriptionally to the "
            "perturbation under the stated experimental conditions. You are given the dataset-wide average "
            "prediction in 'Mean Global prediction:' and you need to predict the residual from that mean to the "
            "true final expression.")
CONDITIONS = ["real", "symbol_only", "kg_anon", "null_pert", "source_shuffle", "source_tahoe"]
PER_CLASS = 4
TOPK = 50


def top_genes(v, genes, k=1000):
    return " ".join([genes[i] for i in np.argsort(v)[::-1] if v[i] > 0][:k])


def select(data: Path, cg: Path):
    from dnaharness.perturb.moa_pilot import load_task
    classes, pool = load_task("gene", data)
    kg = json.load(open(cg / "kg_sentences.json"))
    by = defaultdict(list)
    for g, (c, _, _) in sorted(pool.items()):
        if g in kg:
            by[c].append(g)
    rng = random.Random(0)
    picked = []
    for c in classes:
        names = by[c][:]
        rng.shuffle(names)
        picked += names[:PER_CLASS]
    return classes, pool, kg, picked


def prompts(data: Path, cg: Path):
    classes, pool, kg, picked = select(data, cg)
    ctr = json.load(open(cg / "controls_sample.json"))
    md = {k.upper(): float(v) for k, v in json.load(open(cg / "decoders/k562/mean_delta_global.json")).items()}
    k = ctr["k562"]
    genes = [g.upper() for g in k["genes"]]
    mean_vec = np.array([md.get(g, 0.0) for g in genes], dtype=np.float32)
    t = ctr["tahoe"]
    tgenes = [g.upper() for g in t["genes"]]
    rng = random.Random(1)
    out = []
    for i, a in enumerate(picked):
        cell = np.array(k["cells"][i % len(k["cells"])]["expression"], dtype=np.float32)
        base = np.maximum(0.0, cell + mean_vec)
        src = top_genes(cell, genes)
        mean_s = top_genes(base, genes)
        tcell = np.array(t["cells"][i % len(t["cells"])]["expression"], dtype=np.float32)
        kg_a = kg[a].strip()
        pert = {
            "real": f"Gene knockdown: {kg_a}",
            "symbol_only": f"Gene knockdown: {a}",
            "kg_anon": "Gene knockdown: " + re.sub(rf"\b{re.escape(a)}\b", "GENE_X", kg_a),
            "null_pert": "Gene knockdown: GENE_X",
            "source_shuffle": f"Gene knockdown: {kg_a}",
            "source_tahoe": f"Gene knockdown: {kg_a}",
        }
        source = {c: src for c in CONDITIONS}
        source["source_shuffle"] = " ".join(rng.sample(genes, 1000))
        source["source_tahoe"] = top_genes(tcell, tgenes)
        for c in CONDITIONS:
            p = f"{PREAMBLE}\n\n{pert[c]}\n\nSource: {source[c]}\n\nMean Global prediction: {mean_s}\nTarget: "
            out.append({"id": f"{a}:{c}", "pert": a, "cls": pool[a][0], "condition": c,
                        "text": f"<bos><|turn>user\n{p}<turn|>\n<|turn>model\n"})
    return out


def run(data: Path, cg: Path, out: Path, n: int, batch: int, max_new: int) -> None:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, device_map="cuda", dtype=torch.bfloat16).eval()
    eot = tok.convert_tokens_to_ids("<turn|>")
    items = prompts(data, cg)
    done = set()
    if out.exists():
        done = {(json.loads(l)["id"], json.loads(l)["sample"]) for l in open(out)}
    jobs = [(it, s) for s in range(n) for it in items if (it["id"], s) not in done]
    print(f"{len(items)} prompts x {n} samples; {len(jobs)} to run", flush=True)
    with open(out, "a") as f:
        for b in range(0, len(jobs), batch):
            chunk = jobs[b:b + batch]
            enc = tok([it["text"] for it, _ in chunk], return_tensors="pt", add_special_tokens=False, padding=True).to("cuda")
            torch.manual_seed(b)
            with torch.no_grad():
                gen = model.generate(**enc, max_new_tokens=max_new, do_sample=True, temperature=0.7,
                                     pad_token_id=tok.pad_token_id, eos_token_id=[tok.eos_token_id, eot])
            for (it, s), g in zip(chunk, gen):
                txt = tok.decode(g[enc["input_ids"].shape[1]:], skip_special_tokens=True).strip()
                f.write(json.dumps({"id": it["id"], "sample": s, "text": txt}) + "\n")
            f.flush()
            print(f"{min(b + batch, len(jobs))}/{len(jobs)}", flush=True)


def parse(text: str):
    toks = text.split()
    up = [t[1:].upper() for t in toks if t.startswith("+")]
    down = [t[1:].upper() for t in toks if t.startswith("-")]
    return up[:TOPK], down[:TOPK]


def score(data: Path, preds: Path, out: Path | None) -> None:
    import pandas as pd
    from dnaharness.perturb.moa_pilot import load_task
    classes, pool = load_task("gene", data)

    def vec(up, down):
        return {"+" + g for g in up[:TOPK]} | {"-" + g for g in down[:TOPK]}

    V = {g: vec(u, d) for g, (_, u, d) in pool.items()}
    rows = []
    texts = {}
    for l in open(preds):
        r = json.loads(l)
        a, cond = r["id"].rsplit(":", 1)
        up, down = parse(r["text"])
        pv = vec(up, down)
        texts[(a, cond, r["sample"])] = pv
        sims = sorted(((len(pv & V[o]) / max(1, (len(pv) * len(V[o])) ** 0.5), pool[o][0]) for o in pool if o != a), reverse=True)
        labs = [c for _, c in sims[:3]]
        rows.append({"pert": a, "cls": pool[a][0], "condition": cond, "sample": r["sample"],
                     "n_up": len(up), "n_down": len(down),
                     "overlap_true": len(pv & V[a]) / max(1, (len(pv) * len(V[a])) ** 0.5),
                     "knn_class_correct": max(labs, key=labs.count) == pool[a][0] if labs else False})
    df = pd.DataFrame(rows)
    df["jaccard_to_real"] = [len(texts[(r.pert, r.condition, r.sample)] & texts.get((r.pert, "real", r.sample), set())) /
                             max(1, len(texts[(r.pert, r.condition, r.sample)] | texts.get((r.pert, "real", r.sample), set())))
                             for r in df.itertuples()]
    # cell-agnostic structure: complex recovered among the other knockdowns' predictions in the same condition
    # and sample (needs no observed signature, so it is fair to the source_tahoe swap)
    within = []
    for r in df.itertuples():
        R = [(b, v) for (b, c, sm), v in texts.items() if c == r.condition and sm == r.sample and b != r.pert]
        me = texts[(r.pert, r.condition, r.sample)]
        sims = sorted(((len(me & v) / max(1, (len(me) * len(v)) ** 0.5), pool[b][0]) for b, v in R), key=lambda t: -t[0])
        labs = [c for _, c in sims[:3]]
        within.append(bool(labs) and max(labs, key=labs.count) == r.cls)
    df["within_cond_knn_correct"] = within
    s = df.groupby("condition")[["overlap_true", "knn_class_correct", "within_cond_knn_correct", "jaccard_to_real",
                                 "n_up", "n_down"]].mean()
    print(s.reindex([c for c in CONDITIONS if c in s.index]).round(3).to_string())
    rng = np.random.default_rng(0)
    perts = df.pert.unique()
    for c in CONDITIONS[1:]:
        if c not in set(df.condition):
            continue
        d = df[df.condition.isin(["real", c])].groupby(["pert", "condition"]).overlap_true.mean().unstack()
        diff = (d["real"] - d[c]).values
        bs = [rng.choice(diff, len(diff)).mean() for _ in range(2000)]
        print(f"overlap_true real - {c}: {diff.mean():+.3f} [{np.percentile(bs, 2.5):+.3f}, {np.percentile(bs, 97.5):+.3f}]")
    if out:
        df.to_parquet(out)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    for p in (r,):
        p.add_argument("--data", type=Path, required=True); p.add_argument("--cg", type=Path, required=True)
        p.add_argument("--out", type=Path, required=True); p.add_argument("--n", type=int, default=2)
        p.add_argument("--batch", type=int, default=8); p.add_argument("--max-new", type=int, default=1536)
    s = sub.add_parser("score"); s.add_argument("--data", type=Path, required=True); s.add_argument("--preds", type=Path, required=True)
    s.add_argument("--out", type=Path)
    a = ap.parse_args(argv)
    if a.cmd == "run":
        run(a.data, a.cg, a.out, a.n, a.batch, a.max_new)
    else:
        score(a.data, a.preds, a.out)


if __name__ == "__main__":
    main()
