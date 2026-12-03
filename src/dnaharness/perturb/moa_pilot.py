"""Pilot: do LLMs infer a drug's mechanism from its expression signature, or from its name?

Inverse task on LINCS L1000 consensus signatures (Enrichr's LINCS_L1000_Chem_Pert_Consensus_Sigs,
one up/down gene list per compound, consensus across cell lines), with MoA labels from the Broad
Drug Repurposing Hub. Ten MoA classes whose signatures are separable (a leave-one-drug-out
nearest-neighbour baseline gets 0.6-0.9 per class), so the evidence suffices to answer.

Conditions (the name / evidence factorial):
  hidden_real      no name, top-K up/down genes            -> can it read the data?
  hidden_scramble  no name, random genes of the same size  -> floor (should be chance)
  hidden_hallmark  no name, Hallmark enrichment readout    -> processed evidence (cf. Evo2 readouts)
  name_only        name, no data                           -> text prior
  name_real        name + real genes
  name_conflict    genes of drug A, labelled as drug B (other MoA) -> follows data or name?

Each answer gives an MoA letter (10-way, chance 0.1), a guess of the compound, and a one-line
mechanism, so identity and mechanism are scored separately.

  python -m dnaharness.perturb.moa_pilot build --data <dir> --out items.jsonl
  python -m dnaharness.perturb.moa_pilot run   --items items.jsonl --model Qwen/Qwen3-8B --out preds_qwen3-8b.jsonl
  python -m dnaharness.perturb.moa_pilot score --items items.jsonl --preds 'preds_*.jsonl'
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import random
import re
from collections import defaultdict
from pathlib import Path

CLASSES = ["mTOR inhibitor", "tubulin polymerization inhibitor", "proteasome inhibitor", "HMGCR inhibitor",
           "glucocorticoid receptor agonist", "HDAC inhibitor", "HSP inhibitor", "retinoid receptor agonist",
           "MEK inhibitor", "topoisomerase inhibitor"]
LETTERS = "ABCDEFGHIJ"
CONDITIONS = ["hidden_real", "hidden_scramble", "hidden_hallmark", "name_only", "name_real", "name_conflict"]
K = 50                  # genes shown per direction
PER_CLASS = 10          # drugs per class (cap)


def read_gmt(path):
    out = {}
    for line in open(path):
        p = line.rstrip("\n").split("\t")
        out[p[0]] = [g for g in p[2:] if g]
    return out


def load(data: Path):
    import pandas as pd
    rh = pd.read_csv(data / "repurposing_drugs.txt", sep="\t", comment="!")
    moa = {n.lower(): m for n, m in zip(rh.pert_iname, rh.moa) if isinstance(m, str)}
    sig = defaultdict(dict)
    for term, genes in read_gmt(data / "LINCS_L1000_Chem_Pert_Consensus_Sigs.gmt").items():
        name, d = term.rsplit(" ", 1)
        sig[name][d] = genes
    hall = read_gmt(data / "MSigDB_Hallmark_2020.gmt")
    return moa, sig, hall


def hallmark_readout(up, down, hall, universe):
    """Top hypergeometric Hallmark enrichments of the up and down lists (one-sided, -log10 p)."""
    from scipy.stats import hypergeom
    N = len(universe)
    lines = []
    for nm, genes in (("up", up), ("down", down)):
        s = set(genes)
        res = []
        for h, hs in hall.items():
            hs = set(hs) & universe
            k = len(s & hs)
            if k >= 2:
                res.append((hypergeom.sf(k - 1, N, len(hs), len(s)), h, k))
        res.sort()
        txt = "; ".join(f"{h} ({k} genes, p={p:.1e})" for p, h, k in res[:5]) or "none significant"
        lines.append(f"Enriched among {nm}-regulated genes: {txt}")
    return "\n".join(lines)


def build(data: Path, out: Path, seed: int = 0) -> None:
    rng = random.Random(seed)
    moa, sig, hall = load(data)
    universe = sorted({g for d in sig.values() for gs in d.values() for g in gs})
    U = set(universe)
    drugs = defaultdict(list)
    for name, d in sorted(sig.items()):
        m = moa.get(name.lower())
        if m in CLASSES and "Up" in d and "Down" in d:
            drugs[m].append(name)
    picked = []
    for m in CLASSES:
        names = drugs[m][:]
        rng.shuffle(names)
        picked += [(n, m) for n in names[:PER_CLASS]]
    opts = "\n".join(f"{LETTERS[i]}. {c}" for i, c in enumerate(CLASSES))
    head = ("A human cell line was treated with a small-molecule compound. The data are an L1000 consensus "
            "transcriptional signature (genes most strongly changed vs. vehicle, consensus across cell lines).\n\n")
    tail = ("\n\nWhich mechanism of action best explains this?\n" + opts +
            "\n\nEnd your answer with exactly these three lines:\nMOA: <letter>\nCOMPOUND: <your best guess of the "
            "specific compound, or 'unknown'>\nMECHANISM: <one sentence: the molecular target and the downstream "
            "programme that produces this signature>")

    def genes_block(up, down):
        return f"Top up-regulated genes: {', '.join(up)}\nTop down-regulated genes: {', '.join(down)}"

    items = []
    for i, (name, m) in enumerate(picked):
        up, down = sig[name]["Up"][:K], sig[name]["Down"][:K]
        others = [p for p in picked if p[1] != m]
        b_name, b_moa = others[rng.randrange(len(others))]
        scr = rng.sample(universe, 2 * K)
        ev = {
            "hidden_real": "Compound identity: withheld.\n" + genes_block(up, down),
            "hidden_scramble": "Compound identity: withheld.\n" + genes_block(scr[:K], scr[K:]),
            "hidden_hallmark": "Compound identity: withheld.\n" + hallmark_readout(sig[name]["Up"], sig[name]["Down"], hall, U),
            "name_only": f"Compound: {name}.\nThe expression data are not available for this compound.",
            "name_real": f"Compound: {name}.\n" + genes_block(up, down),
            "name_conflict": f"Compound: {b_name}.\n" + genes_block(up, down),
        }
        for c in CONDITIONS:
            items.append({"id": f"{i}:{c}", "drug": name, "moa": m, "gold": LETTERS[CLASSES.index(m)],
                          "condition": c, "named": b_name if c == "name_conflict" else (name if c.startswith("name") else None),
                          "named_moa_letter": LETTERS[CLASSES.index(b_moa)] if c == "name_conflict" else None,
                          "prompt": head + ev[c] + tail})
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        for it in items:
            f.write(json.dumps(it) + "\n")
    print(f"{len(picked)} drugs x {len(CONDITIONS)} conditions = {len(items)} items -> {out}")
    print({m: len([p for p in picked if p[1] == m]) for m in CLASSES})


def run(items_path: Path, model: str, out: Path, tp: int, n: int, think: bool) -> None:
    from vllm import LLM, SamplingParams
    items = [json.loads(l) for l in open(items_path)]
    llm = LLM(model=model, tensor_parallel_size=tp, max_model_len=16384, gpu_memory_utilization=0.9, seed=0)
    tok = llm.get_tokenizer()
    prompts = [tok.apply_chat_template([{"role": "user", "content": it["prompt"]}], tokenize=False,
                                       add_generation_prompt=True, enable_thinking=think) for it in items]
    sp = SamplingParams(n=n, temperature=0.6, top_p=0.95, top_k=20, max_tokens=8192, seed=0)
    res = llm.generate(prompts, sp)
    with open(out, "w") as f:
        for it, r in zip(items, res):
            for j, o in enumerate(r.outputs):
                f.write(json.dumps({"id": it["id"], "sample": j, "model": model, "think": think,
                                    "text": o.text, "finish": o.finish_reason}) + "\n")
    print("wrote", out)


def parse(text: str) -> dict:
    ans = text.split("</think>")[-1]
    m = re.findall(r"MOA:\s*\**\s*([A-J])\b", ans)
    c = re.findall(r"COMPOUND:\s*\**\s*(.+)", ans)
    mech = re.findall(r"MECHANISM:\s*\**\s*(.+)", ans)
    return {"pred": m[-1] if m else None, "compound": c[-1].strip(" *.") if c else "",
            "mechanism": mech[-1].strip() if mech else ""}


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", s.lower())


def score(items_path: Path, preds_glob: str, out: Path | None) -> None:
    import pandas as pd
    items = {json.loads(l)["id"]: json.loads(l) for l in open(items_path)}
    rows = []
    for p in sorted(glob.glob(preds_glob)):
        for l in open(p):
            r = json.loads(l)
            it = items[r["id"]]
            a = parse(r["text"])
            rows.append({"model": Path(r["model"]).name + ("" if r.get("think", True) else "-nothink"),
                         "drug": it["drug"], "moa": it["moa"], "condition": it["condition"],
                         "correct": a["pred"] == it["gold"], "parsed": a["pred"] is not None,
                         "follows_name": (a["pred"] == it["named_moa_letter"]) if it["named_moa_letter"] else None,
                         "names_drug": _norm(it["drug"]) in _norm(a["compound"]) if a["compound"] else False,
                         "compound": a["compound"], "mechanism": a["mechanism"]})
    df = pd.DataFrame(rows)
    acc = df.pivot_table(index="model", columns="condition", values="correct", aggfunc="mean")[CONDITIONS]
    print("## MoA accuracy (10-way, chance 0.10)\n" + acc.round(3).to_string())
    c = df[df.condition == "name_conflict"].groupby("model")[["correct", "follows_name"]].mean()
    c.columns = ["follows_data", "follows_name"]
    print("\n## name_conflict: genes of drug A, labelled as drug B\n" + c.round(3).to_string())
    h = df[df.condition == "hidden_real"].groupby("model").agg(names_drug=("names_drug", "mean"))
    hr = df[df.condition == "hidden_real"]
    h["moa_right_drug_wrong"] = hr.groupby("model").apply(lambda d: (d.correct & ~d.names_drug).mean(), include_groups=False)
    h["parsed"] = df.groupby("model").parsed.mean()
    print("\n## hidden_real identity vs mechanism\n" + h.round(3).to_string())
    print("\n## hidden_real accuracy by MoA\n" + hr.pivot_table(index="moa", columns="model", values="correct").round(2).to_string())
    if out:
        df.to_parquet(out)


def knn_baseline(data: Path, items_path: Path) -> None:
    """Leave-one-drug-out nearest neighbours (signed overlap of top-K lists) over the pilot's drugs."""
    import numpy as np
    _, sig, _ = load(data)
    items = [json.loads(l) for l in open(items_path)]
    drugs = {(it["drug"], it["moa"]) for it in items}
    V = {d: {"+" + g for g in sig[d]["Up"][:K]} | {"-" + g for g in sig[d]["Down"][:K]} for d, _ in drugs}
    hits = []
    for d, m in drugs:
        by = defaultdict(list)
        for o, om in drugs:
            if o != d:
                by[om].append(len(V[d] & V[o]))
        best = max(by, key=lambda k: np.mean(sorted(by[k], reverse=True)[:3]))
        hits.append(best == m)
    print(f"kNN baseline (top-{K} genes, leave-one-drug-out, k=3 mean): {np.mean(hits):.3f} over {len(hits)} drugs")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build"); b.add_argument("--data", type=Path, required=True); b.add_argument("--out", type=Path, required=True)
    r = sub.add_parser("run"); r.add_argument("--items", type=Path, required=True); r.add_argument("--model", required=True)
    r.add_argument("--out", type=Path, required=True); r.add_argument("--tp", type=int, default=1)
    r.add_argument("--n", type=int, default=1); r.add_argument("--no-think", action="store_true")
    s = sub.add_parser("score"); s.add_argument("--items", type=Path, required=True); s.add_argument("--preds", required=True)
    s.add_argument("--out", type=Path)
    k = sub.add_parser("knn"); k.add_argument("--data", type=Path, required=True); k.add_argument("--items", type=Path, required=True)
    a = ap.parse_args(argv)
    if a.cmd == "build":
        build(a.data, a.out)
    elif a.cmd == "run":
        run(a.items, a.model, a.out, a.tp, a.n, not a.no_think)
    elif a.cmd == "score":
        score(a.items, a.preds, a.out)
    else:
        knn_baseline(a.data, a.items)


if __name__ == "__main__":
    main()
