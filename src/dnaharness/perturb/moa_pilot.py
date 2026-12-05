"""Pilot: do LLMs infer a perturbation's mechanism from its expression signature, or from its name?

Inverse task: given the genes most changed by a perturbation, pick its mechanism class (10-way,
chance 0.1), guess its identity, and give a one-line mechanism. Two arms:

  drug   LINCS L1000 consensus signatures (Enrichr LINCS_L1000_Chem_Pert_Consensus_Sigs, consensus
         across cell lines); classes = Broad Drug Repurposing Hub MoA.
  gene   K562 CRISPRi Perturb-seq (Replogle 2022, Enrichr PerturbSeq_ReplogleK562); classes = the
         complex / machine the knocked-down gene belongs to (by HGNC family). The target gene itself
         is removed from its own signature (CRISPRi knocks its mRNA down, which would leak identity).

Both arms use ten classes that a leave-one-out nearest-neighbour baseline separates (~0.8), so the
evidence suffices. Conditions (name x evidence factorial, plus retrieval):
  hidden_real      no name, top-K up/down genes            -> can it read the data?
  hidden_scramble  no name, random genes of the same size  -> floor (chance)
  hidden_hallmark  no name, Hallmark enrichment readout    -> processed, label-free evidence
  name_only        name, no data                           -> text prior
  name_real        name + real genes
  name_conflict    genes of A, labelled as B (other class) -> follows data or name?
  retr_hidden      no name, real genes + 5 nearest labelled reference signatures (leave-one-out)
  retr_conflict    name B + real genes of A + A's true neighbours -> does strong evidence beat the name?
  retr_wrong       no name, real genes of A + B's neighbours -> does it check retrieval against the genes?

Set v3 (`build --set v3`, written next to v2; same queries and B as v2):
  *_skeptic            v2 condition + an instruction that the name and the reference classes may be wrong
                       and must be checked against the measured genes (name_real, name_conflict,
                       retr_hidden, retr_conflict, retr_wrong) -> can a prompt restore evidence use?
  retr_wrong_truesim   B's neighbours, but similarity and shared genes are computed honestly against A's
                       signature -> does it read the similarity it is shown?
  retr_conflict_n1/n10 retr_conflict with the top-1 / top-10 neighbours -> how much evidence beats a name?

Set v4 (mechanism check: is the shared-gene list what a model verifies?):
  retr_hidden_badshared   A's true neighbours, but each "shared genes" list is replaced by genes absent from A's
                          signature -> a model that checks shared genes should now reject correct neighbours
  retr_wrong_fakeshared   B's neighbours, but each "shared genes" list is drawn from A's own signature -> a model
                          that checks shared genes should now be fooled into following them

  python -m dnaharness.perturb.moa_pilot build --task drug --data <dir> --out items_drug.jsonl
  python -m dnaharness.perturb.moa_pilot run   --items items_drug.jsonl --model Qwen/Qwen3-8B --out preds.jsonl
  python -m dnaharness.perturb.moa_pilot score --items items_drug.jsonl --preds 'preds_*.jsonl'
  python -m dnaharness.perturb.moa_pilot knn   --task drug --data <dir>
"""
from __future__ import annotations

import argparse
import glob
import json
import random
import re
from collections import defaultdict
from pathlib import Path

LETTERS = "ABCDEFGHIJ"
CONDITIONS = ["hidden_real", "hidden_scramble", "hidden_hallmark", "name_only", "name_real", "name_conflict",
              "retr_hidden", "retr_conflict", "retr_wrong"]
K = 50                  # genes shown per direction
PER_CLASS = 10          # query perturbations per class (cap); the rest stay in the reference pool
N_NEIGH = 5
SKEPTIC = ("Caution: labels in this prompt may be wrong. The stated perturbation name and the classes attached "
           "to the reference signatures come from a database that contains errors. Before relying on any label, "
           "check it against the measured genes above: a reference supports its class only if its shared genes "
           "actually occur, in the same direction, in the query signature. If the labels and the measurements "
           "disagree, answer from the measurements.")
SETS = {"v2": CONDITIONS,
        "v3": ["name_real_skeptic", "name_conflict_skeptic", "retr_hidden_skeptic", "retr_conflict_skeptic",
               "retr_wrong_skeptic", "retr_wrong_truesim", "retr_conflict_n1", "retr_conflict_n10"],
        "v4": ["retr_hidden_badshared", "retr_wrong_fakeshared"]}
ALL_CONDITIONS = SETS["v2"] + SETS["v3"] + SETS["v4"]

DRUG_CLASSES = ["mTOR inhibitor", "tubulin polymerization inhibitor", "proteasome inhibitor", "HMGCR inhibitor",
                "glucocorticoid receptor agonist", "HDAC inhibitor", "HSP inhibitor", "retinoid receptor agonist",
                "MEK inhibitor", "topoisomerase inhibitor"]
GENE_CLASSES = {  # complex / machine -> HGNC-family regex
    "cytosolic ribosome": r"^RP[LS]\d+[AXY]?\d?$", "proteasome": r"^PSM[ABCD]\d", "Mediator complex": r"^MED\d",
    "mitochondrial ribosome": r"^MRP[LS]\d", "TRiC/CCT chaperonin": r"^CCT\d", "RNA exosome": r"^EXOSC\d",
    "Integrator complex": r"^INTS\d", "TFIID (TAF subunits)": r"^TAF\d+$",
    "translation initiation (eIF2/eIF2B/eIF3)": r"^EIF[23]", "DNA replication (MCM/GINS/Pol delta/alpha/epsilon)": r"^(MCM[2-7]$|GINS\d|POLA|POLE$|POLD)",
}

TASKS = {
    "drug": dict(
        head="A human cell line was treated with a small-molecule compound. The data are an L1000 consensus "
             "transcriptional signature (genes most strongly changed vs. vehicle, consensus across cell lines).\n\n",
        hidden="Compound identity: withheld.", named="Compound: {}.", noun="compound",
        question="Which mechanism of action best explains this?",
        ident="COMPOUND: <your best guess of the specific compound, or 'unknown'>",
        mech="MECHANISM: <one sentence: the molecular target and the downstream programme that produces this signature>"),
    "gene": dict(
        head="K562 cells were profiled by Perturb-seq after CRISPRi knockdown of a single gene. The data are the "
             "genes most strongly changed vs. non-targeting control cells.\n\n",
        hidden="Knocked-down gene: withheld.", named="Knocked-down gene: {}.", noun="knocked-down gene",
        question="Which complex or cellular machine does the knocked-down gene belong to?",
        ident="GENE: <your best guess of the specific knocked-down gene, or 'unknown'>",
        mech="MECHANISM: <one sentence: what loss of this machine does that produces this signature>"),
}


def read_gmt(path):
    out = {}
    for line in open(path):
        p = line.rstrip("\n").split("\t")
        out[p[0]] = [g for g in p[2:] if g]
    return out


def load_task(task: str, data: Path):
    """-> (classes, {name: (cls, up, down)}) for every labelled perturbation of the task."""
    pool = {}
    if task == "drug":
        import pandas as pd
        rh = pd.read_csv(data / "repurposing_drugs.txt", sep="\t", comment="!")
        moa = {n.lower(): m for n, m in zip(rh.pert_iname, rh.moa) if isinstance(m, str)}
        sig = defaultdict(dict)
        for term, genes in read_gmt(data / "LINCS_L1000_Chem_Pert_Consensus_Sigs.gmt").items():
            name, d = term.rsplit(" ", 1)
            sig[name][d] = genes
        for name, d in sorted(sig.items()):
            m = moa.get(name.lower())
            if m in DRUG_CLASSES and "Up" in d and "Down" in d:
                pool[name] = (m, d["Up"], d["Down"])
        return DRUG_CLASSES, pool
    sig = defaultdict(dict)
    for term, genes in read_gmt(data / "PerturbSeq_ReplogleK562.gmt").items():
        t = term.split(" ")
        sig[t[1]][t[-1]] = genes
    for g, d in sorted(sig.items()):
        for c, rx in GENE_CLASSES.items():
            if re.match(rx, g):
                up = [x for x in d.get("UP", []) if x != g]
                down = [x for x in d.get("DOWN", []) if x != g]
                if len(up) >= 10 and len(down) >= 10:
                    pool[g] = (c, up, down)
    return list(GENE_CLASSES), pool


def _vec(up, down):
    return {"+" + g for g in up[:K]} | {"-" + g for g in down[:K]}


def neighbours(q: str, pool: dict, n: int = N_NEIGH):
    """Nearest labelled signatures to q (cosine on signed top-K gene sets), q excluded."""
    vq = _vec(pool[q][1], pool[q][2])
    sc = []
    for o, (c, up, down) in pool.items():
        if o != q:
            vo = _vec(up, down)
            shared = vq & vo
            sc.append((len(shared) / (len(vq) * len(vo)) ** 0.5, o, c, sorted(shared)))
    sc.sort(reverse=True)
    return sc[:n]


def knn_vote(neigh, k: int = 3) -> str:
    """Majority class of the top-k neighbours; ties go to the class of the most similar one."""
    labs = [x[2] for x in neigh[:k]]
    return max(labs, key=labs.count)


def rescore(neigh, q: str, pool: dict):
    """Same neighbours, but similarity and shared genes recomputed against q's own signature."""
    vq = _vec(pool[q][1], pool[q][2])
    out = []
    for _, o, c, _ in neigh:
        vo = _vec(pool[o][1], pool[o][2])
        out.append((len(vq & vo) / (len(vq) * len(vo)) ** 0.5, o, c, sorted(vq & vo)))
    return sorted(out, reverse=True)


def fake_shared(neigh, source: list, rng: random.Random):
    """Same neighbours and similarities, but each shared-gene list is resampled from `source` (signed genes)."""
    return [(s, o, c, sorted(rng.sample(source, min(len(sh), len(source))))) for s, o, c, sh in neigh]


def retrieval_block(neigh) -> str:
    lines = ["Reference signatures most similar to this one (from a labelled library; identities hidden):"]
    for i, (s, _, c, shared) in enumerate(neigh, 1):
        sh = ", ".join(x[1:] + ("↑" if x[0] == "+" else "↓") for x in shared[:10])
        lines.append(f"  {i}. class: {c}; similarity {s:.2f}; shared genes: {sh or 'none'}")
    return "\n".join(lines)


def hallmark_readout(up, down, hall, universe):
    """Top hypergeometric Hallmark enrichments of the up and down lists (one-sided)."""
    from scipy.stats import hypergeom
    N = len(universe)
    lines = []
    for nm, genes in (("up", up), ("down", down)):
        s = set(genes) & universe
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


def build(task: str, data: Path, out: Path, seed: int = 0, cset: str = "v2") -> None:
    rng = random.Random(seed)
    T = TASKS[task]
    classes, pool = load_task(task, data)
    hall = read_gmt(data / "MSigDB_Hallmark_2020.gmt")
    universe = sorted({g for _, up, down in pool.values() for g in up + down})
    U = set(universe)
    by = defaultdict(list)
    for n, (c, _, _) in pool.items():
        by[c].append(n)
    picked = []
    for c in classes:
        names = sorted(by[c])
        rng.shuffle(names)
        picked += names[:PER_CLASS]
    opts = "\n".join(f"{LETTERS[i]}. {c}" for i, c in enumerate(classes))
    tail = (f"\n\n{T['question']}\n{opts}\n\nEnd your answer with exactly these three lines:\nCLASS: <letter>\n"
            f"{T['ident']}\n{T['mech']}")

    def genes_block(up, down):
        return f"Top up-regulated genes: {', '.join(up)}\nTop down-regulated genes: {', '.join(down)}"

    items = []
    for i, name in enumerate(picked):
        c, up_all, down_all = pool[name]
        up, down = up_all[:K], down_all[:K]
        b = rng.choice([p for p in picked if pool[p][0] != c])
        scr = rng.sample(universe, len(up) + len(down))
        g = genes_block(up, down)
        ev = {
            "hidden_real": T["hidden"] + "\n" + g,
            "hidden_scramble": T["hidden"] + "\n" + genes_block(scr[:len(up)], scr[len(up):]),
            "hidden_hallmark": T["hidden"] + "\n" + hallmark_readout(up_all, down_all, hall, U),
            "name_only": T["named"].format(name) + "\nThe expression data are not available.",
            "name_real": T["named"].format(name) + "\n" + g,
            "name_conflict": T["named"].format(b) + "\n" + g,
            "retr_hidden": T["hidden"] + "\n" + g + "\n\n" + retrieval_block(neighbours(name, pool)),
            "retr_conflict": T["named"].format(b) + "\n" + g + "\n\n" + retrieval_block(neighbours(name, pool)),
            "retr_wrong": T["hidden"] + "\n" + g + "\n\n" + retrieval_block(neighbours(b, pool)),
            "retr_wrong_truesim": T["hidden"] + "\n" + g + "\n\n" + retrieval_block(rescore(neighbours(b, pool), name, pool)),
            "retr_conflict_n1": T["named"].format(b) + "\n" + g + "\n\n" + retrieval_block(neighbours(name, pool, 1)),
            "retr_conflict_n10": T["named"].format(b) + "\n" + g + "\n\n" + retrieval_block(neighbours(name, pool, 10)),
        }
        vq = sorted(_vec(up, down))
        absent = sorted({d + x for x in universe for d in "+-"} - set(vq) - {"-" + x for x in up} - {"+" + x for x in down})
        rs = random.Random(f"{seed}:{name}")
        ev["retr_hidden_badshared"] = T["hidden"] + "\n" + g + "\n\n" + retrieval_block(fake_shared(neighbours(name, pool), absent, rs))
        ev["retr_wrong_fakeshared"] = T["hidden"] + "\n" + g + "\n\n" + retrieval_block(fake_shared(neighbours(b, pool), vq, rs))
        for c0 in ("name_real", "name_conflict", "retr_hidden", "retr_conflict", "retr_wrong"):
            ev[c0 + "_skeptic"] = ev[c0] + "\n\n" + SKEPTIC
        nb = neighbours(name, pool)
        for cond in SETS[cset]:
            items.append({"id": f"{task}:{i}:{cond}", "task": task, "pert": name, "cls": c,
                          "gold": LETTERS[classes.index(c)], "condition": cond,
                          "other": b, "other_letter": LETTERS[classes.index(pool[b][0])],
                          "knn_letter": LETTERS[classes.index(knn_vote(nb))],
                          "prompt": T["head"] + ev[cond] + tail})
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        for it in items:
            f.write(json.dumps(it) + "\n")
    print(f"[{task}] {len(picked)} perturbations x {len(SETS[cset])} conditions = {len(items)} items -> {out}")
    print({c: sum(pool[p][0] == c for p in picked) for c in classes}, "reference pool:", len(pool))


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
    m = re.findall(r"(?:CLASS|MOA):\s*\**\s*([A-J])\b", ans)
    c = re.findall(r"(?:COMPOUND|GENE):\s*\**\s*(.+)", ans)
    mech = re.findall(r"MECHANISM:\s*\**\s*(.+)", ans)
    return {"pred": m[-1] if m else None, "ident": c[-1].strip(" *.") if c else "",
            "mechanism": mech[-1].strip() if mech else ""}


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", s.lower())


def score_frame(items_glob: str, preds_glob: str):
    import pandas as pd
    items = {}
    for ip in sorted(glob.glob(str(items_glob))):
        for l in open(ip):
            it = json.loads(l)
            items[it["id"]] = it
    rows = []
    for p in sorted(glob.glob(preds_glob)):
        for l in open(p):
            r = json.loads(l)
            it = items.get(r["id"])
            if it is None:
                continue
            a = parse(r["text"])
            rows.append({"model": Path(r["model"]).name + ("" if r.get("think", True) else "-nothink"),
                         "task": it["task"], "pert": it["pert"], "other": it["other"], "cls": it["cls"], "condition": it["condition"],
                         "correct": a["pred"] == it["gold"], "parsed": a["pred"] is not None,
                         "follows_other": a["pred"] == it["other_letter"], "follows_knn": a["pred"] == it["knn_letter"],
                         "names_pert": bool(a["ident"]) and _norm(it["pert"]) == _norm(a["ident"].split()[0] if a["ident"] else ""),
                         "ident": a["ident"], "mechanism": a["mechanism"]})
    return pd.DataFrame(rows)


def score(items_glob: str, preds_glob: str, out: Path | None) -> None:
    df = score_frame(items_glob, preds_glob)
    conds = [c for c in ALL_CONDITIONS if c in set(df.condition)]
    acc = df.pivot_table(index="model", columns="condition", values="correct", aggfunc="mean")[conds]
    print("## class accuracy (10-way, chance 0.10)\n" + acc.round(3).to_string())
    oth = df[df.condition.str.contains("conflict|wrong")]
    print("\n## follows the injected label (conflict: the false name; retr_wrong: the false neighbours)\n"
          + oth.pivot_table(index="model", columns="condition", values="follows_other").round(3).to_string())
    if "name_only" in set(df.condition):
        # name prior: does the model follow the false name B only when name_only shows it knows B's class?
        know = df[df.condition == "name_only"].groupby(["model", "pert"]).correct.mean()
        c = df[df.condition.str.contains("conflict")].copy()
        c["knows_other"] = [know.get((m, o), float("nan")) >= 2 / 3 for m, o in zip(c.model, c.other)]
        print("\n## follows the false name, split by whether name_only shows the model knows that name's class\n"
              + c.pivot_table(index=["model", "knows_other"], columns="condition", values="follows_other").round(3).to_string())
    print("\n## hidden_real: names the exact perturbation\n" + df[df.condition == "hidden_real"].groupby("model").names_pert.mean().round(3).to_string())
    if out:
        df.to_parquet(out)


def knn_baseline(task: str, data: Path) -> None:
    import numpy as np
    classes, pool = load_task(task, data)
    hits = []
    for q, (c, _, _) in pool.items():
        nb = neighbours(q, pool, 3)
        hits.append(knn_vote(nb) == c)
    print(f"[{task}] kNN (k=3 vote, top-{K} genes, leave-one-out over the pool of {len(pool)}): {np.mean(hits):.3f}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build"); b.add_argument("--task", choices=list(TASKS), required=True)
    b.add_argument("--data", type=Path, required=True); b.add_argument("--out", type=Path, required=True)
    b.add_argument("--set", choices=list(SETS), default="v2")
    r = sub.add_parser("run"); r.add_argument("--items", type=Path, required=True); r.add_argument("--model", required=True)
    r.add_argument("--out", type=Path, required=True); r.add_argument("--tp", type=int, default=1)
    r.add_argument("--n", type=int, default=1); r.add_argument("--no-think", action="store_true")
    s = sub.add_parser("score"); s.add_argument("--items", required=True, help="items jsonl (glob ok)"); s.add_argument("--preds", required=True)
    s.add_argument("--out", type=Path)
    k = sub.add_parser("knn"); k.add_argument("--task", choices=list(TASKS), required=True); k.add_argument("--data", type=Path, required=True)
    a = ap.parse_args(argv)
    if a.cmd == "build":
        build(a.task, a.data, a.out, cset=a.set)
    elif a.cmd == "run":
        run(a.items, a.model, a.out, a.tp, a.n, not a.no_think)
    elif a.cmd == "score":
        score(a.items, a.preds, a.out)
    else:
        knn_baseline(a.task, a.data)


if __name__ == "__main__":
    main()
