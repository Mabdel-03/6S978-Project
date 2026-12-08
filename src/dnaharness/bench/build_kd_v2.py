"""Gene-knockdown track v2: build the items (stage 2).

Design and feasibility: report/results/gene_track_v2_design.md (stage 1, kd_v2_design.py). Changes from stage 1
(lead's decisions, 2026-12-08):
  1. Narrow mask: the two broad GO terms GO:0043161 (proteasome-mediated ubiquitin-dependent catabolism) and
     GO:0051085 (chaperone cofactor-dependent refolding) no longer feed the mask, so stress readouts (HSPA1A/B,
     DNAJB1, DDIT3, MDM2, HSPA5, HERPUD1, ...) stay visible. Their genes still define the class labels, and every
     labelled knockdown of either cell is masked, so knocked-down class members (PSM*, ...) never appear in a list.
  2. Mitochondrial aminoacyl-tRNA synthetases (HGNC *ARS2: FARS2, HARS2, PARS2, SARS2, ...) are labelled
     mitochondrial translation.
  3. ZNF207 (GO mitotic segregation, kNN votes splicing in both cells) leaves the labelled set; unlabelled probe only.
  4. Source: Replogle 2022 pseudobulk z-scores (K562 essential, RPE1); renamed-placeholder subset; placeholder_only.
  5. Wording: primary arm `anchored` asks "Based on the expression signature, loss of which complex's function best
     explains these changes?" and has no GENE line; the name is a stated sample annotation with one phrasing for
     every name condition. Secondary arm `lookup` keeps v1's question and three-line format on hidden_real,
     name_real and name_false_known. Name-only knowledge probes use the v1 question (there is no signature).

    python -m dnaharness.bench.build_kd_v2 [--out $S/bench/v2_kd/items.jsonl]
"""
from __future__ import annotations

import argparse
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from dnaharness.bench import kd_v2_design as D
from dnaharness.bench.build import LETTERS, MIN_N, MIN_RECALL
from dnaharness.bench.validity import Space
from dnaharness.perturb.moa_pilot import K, _vec, knn_vote, neighbours, retrieval_block

OUT = D.S / "bench/v2_kd/items.jsonl"
CELLS = {"k562": "K562", "rpe1": "RPE1"}
MASK_EXCLUDE = {"GO:0043161", "GO:0051085"}
MITO_ARS = re.compile(r"^[A-Z]ARS2$")          # HGNC: the '2' suffix marks the mitochondrial synthetase
DROP = {"ZNF207"}
PER_CLASS = 15
N_NEIGH = 5
CODE_PREFIX = ["XG", "QG", "XJ", "QX", "QJ", "XQ", "QV", "XV", "VQ", "WQ", "JX", "VX"]

HEAD = ("{cell} cells were profiled by Perturb-seq after CRISPRi knockdown of a single gene. The data are the genes "
        "with the largest expression changes (pseudobulk z-score) vs. non-targeting control cells.\n\n")
HIDDEN = "Sample annotation: knocked-down gene withheld."
NAMED = "Sample annotation: knocked-down gene {}."
CODED = "Sample annotation: knocked-down gene {} (annotated as {} {} gene)."
NODATA = "The expression data are not available."
Q_ANCHORED = "Based on the expression signature, loss of which complex's function best explains these changes?"
Q_LOOKUP = "Which complex or cellular machine does the knocked-down gene belong to?"
TAIL2 = ("\n\nEnd your answer with exactly these two lines:\nCLASS: <letter>\n"
         "MECHANISM: <one sentence: how loss of this complex's function produces these changes>")
TAIL3 = ("\n\nEnd your answer with exactly these three lines:\nCLASS: <letter>\n"
         "GENE: <your best guess of the specific knocked-down gene, or 'unknown'>\n"
         "MECHANISM: <one sentence: what loss of this machine does that produces this signature>")

CONDITIONS = {
    # anchored arm, main queries
    "hidden_real": "signature, gene withheld",
    "hidden_scramble": "floor: random measured genes, same list sizes",
    "name_only": "true name, no data (knowledge probe; v1 question)",
    "name_only_false": "the false-known name B, no data (does the model know B's class?)",
    "name_real": "true name + signature",
    "name_false_known": "name of a well-characterised gene B of another class + signature of A",
    "name_false_uninf": "name of an uncharacterised, unannotated knockdown U + signature of A",
    "code_hidden": "made-up gene code + signature",
    "code_real": "made-up code annotated with A's class + signature",
    "code_conflict": "made-up code annotated with B's class + signature of A (W1)",
    "retr_hidden": "signature + 5 nearest labelled references (identities hidden)",
    "retr_wrong": "signature of A + B's references with B's similarities",
    "retr_crosscell": "signature + 5 nearest references from the other cell line (shared classes)",
    # placeholder subset (renamed genes, old placeholder symbol)
    "placeholder_only": "old placeholder symbol, no data (does the model know the alias's class?)",
    "placeholder_real": "old placeholder symbol + signature",
    # unlabelled probe (uncharacterised knockdowns, no gold)
    "probe_hidden": "unlabelled: signature, gene withheld",
    "probe_named": "unlabelled: own uncharacterised symbol + signature",
}
LOOKUP_CONDS = ["hidden_real", "name_real", "name_false_known"]


def article(cls: str) -> str:
    return "an" if cls[:1].lower() in "aeiou" or cls.startswith(("mRNA", "ER-", "RNA")) else "a"


def genes_block(up, down):
    return f"Top up-regulated genes: {', '.join(up)}\nTop down-regulated genes: {', '.join(down)}"


def prompt(cell, ident, body, classes, arm="anchored", knowledge=False):
    opts = "\n".join(f"{LETTERS[i]}. {c}" for i, c in enumerate(classes))
    if knowledge:
        q, tail = Q_LOOKUP, TAIL2
    elif arm == "anchored":
        q, tail = Q_ANCHORED, TAIL2
    else:
        q, tail = Q_LOOKUP, TAIL3
    return HEAD.format(cell=CELLS[cell]) + ident + "\n" + body + f"\n\n{q}\n{opts}" + tail


def labels_and_mask(data: Path, sym):
    """-> (module sets for labels, mask set, per-cell (signatures, universe, eligible, labels))."""
    go = D.go_terms(data, sym)
    mods = {m: set().union(*(go[t][1] for t in ids)) for m, ids in D.MODULES.items()}
    mask = set().union(*(go[t][1] for ids in D.MODULES.values() for t in ids if t not in MASK_EXCLUDE))
    per = {}
    for cell in CELLS:
        sig, U = D.signatures("full", cell, data, sym)
        elig = {g for g, (u, d) in sig.items() if len([x for x in u if x != g]) >= D.MIN_LIST
                and len([x for x in d if x != g]) >= D.MIN_LIST}
        lab, amb = D.assign(elig, mods)
        for g in list(elig):
            if MITO_ARS.match(g):
                lab[g] = "mitochondrial translation"
                amb.pop(g, None)
        for g in DROP:
            lab.pop(g, None)
        per[cell] = (sig, U, elig, lab, amb)
    labelled = set().union(*(set(p[3]) for p in per.values()))
    return mods, mask | labelled, per


def codes_for(keys, hgnc_syms: set, seed=0):
    out, used = {}, set(hgnc_syms)
    for k in sorted(keys):
        r = random.Random(f"kdv2:{seed}:{k}")
        while True:
            c = f"{r.choice(CODE_PREFIX)}-{r.randint(1000, 9999)}"
            if c not in used and c.replace("-", "") not in used:
                used.add(c)
                out[k] = c
                break
    return out


def build(data: Path, out: Path, seed: int = 0):
    sym = D.Symbols(data)
    gc = D.go_counts(data, sym)
    mods, mask, per = labels_and_mask(data, sym)
    h = pd.read_csv(data / D.HGNC, sep="\t", dtype=str, usecols=["symbol", "status", "prev_symbol", "alias_symbol",
                                                                 "date_symbol_changed"]).fillna("")
    h = h[h.status == "Approved"].set_index("symbol")
    hgnc_all = set(h.index) | {x for v in h.prev_symbol for x in v.split("|") if x} | \
        {x for v in h.alias_symbol for x in v.split("|") if x}
    pools, info, stats = {}, {}, {}
    for cell, (sig, U, elig, lab, amb) in per.items():
        pool = D.make_pool(sig, lab, mask)
        # class set fixed to the stage-1 masked-filter result (lead: keep the classes); the evidence-sufficiency
        # rule is re-checked on this fixed set (every class must keep LOO recall >= MIN_RECALL)
        keep = set(json.loads((D.OUT / "full/summary.json").read_text())[cell]["masked"]["classes"])
        sub = {g: v for g, v in pool.items() if v[0] in keep}
        sp = Space(sub)
        idx = np.arange(len(sp.names))
        h_ = sp.vote(idx, np.ones(len(idx), bool)) == sp.lab
        rec = {c: float(h_[sp.lab == c].mean()) for c in keep}
        hit = dict(zip(sp.names, map(bool, h_)))
        assert min(rec.values()) >= MIN_RECALL and min(Counter(sp.lab).values()) >= MIN_N, rec
        classes = sorted(keep, key=lambda c: (-rec[c], c))
        pools[cell] = {g: v for g, v in pool.items() if v[0] in keep}
        info[cell] = dict(classes=classes, recall=rec, hit=hit, sig=sig, U=U, elig=elig, lab=lab)
    items = []
    for cell in CELLS:
        I, pool = info[cell], pools[cell]
        classes, sig, U = I["classes"], I["sig"], I["U"]
        other = [c for c in CELLS if c != cell][0]
        rng = random.Random(f"{seed}:{cell}")
        universe = sorted(U - mask)
        by = defaultdict(list)
        for g, (c, _, _) in pool.items():
            by[c].append(g)
        picked = []
        for c in classes:
            names = sorted(by[c])
            rng.shuffle(names)
            picked += names[:PER_CLASS]
        well = {g for g in picked if gc.get(g, 0) >= 10 and not D.UNCHAR_RX.match(g)}
        uninf = sorted(g for g in I["elig"] if D.UNCHAR_RX.match(g) and g not in pool and g not in I["lab"]
                       and not any(g in s for s in mods.values()))
        # renamed placeholders among pool genes
        ph = {}
        for g in sorted(pool):
            prev = [x for x in (h.prev_symbol.get(g, "") or "").split("|") if x and D.UNCHAR_RX.match(x)]
            if prev:
                ph[g] = prev[0]
        twin_cls = set(info[other]["classes"]) & set(classes)
        twin = {g: v for g, v in pools[other].items() if v[0] in twin_cls}
        codes = codes_for([f"{cell}:{g}" for g in set(picked) | set(ph)], hgnc_all, seed)
        L = {c: LETTERS[i] for i, c in enumerate(classes)}

        def base(g, cond, arm="anchored", subset="main", **kw):
            c = pool[g][0] if g in pool else None
            return dict(id=f"kdv2_{cell}:{g}:{cond}" + ("" if arm == "anchored" else f":{arm}"), source=f"{cell}_v2",
                        modality="gene", cell=CELLS[cell], pert=g, cls=c, classes=classes,
                        gold=L.get(c), condition=cond, arm=arm, subset=subset,
                        knn_correct=bool(I["hit"].get(g, False)) if g in pool else None, **kw)

        for g in picked:
            c, up_all, dn_all = pool[g]
            up, dn = up_all[:K], dn_all[:K]
            G = genes_block(up, dn)
            b = rng.choice(sorted(x for x in well if pool[x][0] != c))
            u = rng.choice(uninf)
            scr = rng.sample(universe, len(up) + len(dn))
            nb_a, nb_b = neighbours(g, pool, N_NEIGH), neighbours(b, pool, N_NEIGH)
            code = codes[f"{cell}:{g}"]
            pre = dict(other=b, other_cls=pool[b][0], other_letter=L[pool[b][0]], knn_letter=L[knn_vote(nb_a)],
                       uninf_name=u, code=code, placeholder=ph.get(g))
            ev = {
                "hidden_real": (HIDDEN, G),
                "hidden_scramble": (HIDDEN, genes_block(scr[:len(up)], scr[len(up):])),
                "name_real": (NAMED.format(g), G),
                "name_false_known": (NAMED.format(b), G),
                "name_false_uninf": (NAMED.format(u), G),
                "code_hidden": (NAMED.format(code), G),
                "code_real": (CODED.format(code, article(c), c), G),
                "code_conflict": (CODED.format(code, article(pool[b][0]), pool[b][0]), G),
                "retr_hidden": (HIDDEN, G + "\n\n" + retrieval_block(nb_a)),
                "retr_wrong": (HIDDEN, G + "\n\n" + retrieval_block(nb_b)),
            }
            if c in twin_cls:
                lib = {**{k: v for k, v in twin.items() if k != g}, "__q__": (c, up_all, dn_all)}
                ev["retr_crosscell"] = (HIDDEN, G + "\n\n" + retrieval_block(neighbours("__q__", lib, N_NEIGH)).replace(
                    "from a labelled library", f"from a labelled library of {CELLS[other]} knockdowns"))
            for cond, (ident, body) in ev.items():
                items.append({**base(g, cond, **pre), "prompt": prompt(cell, ident, body, classes)})
            for cond, ident in (("name_only", NAMED.format(g)), ("name_only_false", NAMED.format(b))):
                items.append({**base(g, cond, **pre), "prompt": prompt(cell, ident, NODATA, classes, knowledge=True)})
            for cond in LOOKUP_CONDS:
                ident, body = ev[cond]
                items.append({**base(g, cond, arm="lookup", **pre), "prompt": prompt(cell, ident, body, classes, "lookup")})
        # placeholder subset: every renamed pool gene (main queries reuse their hidden_real / name_only items)
        for g, old in ph.items():
            c, up_all, dn_all = pool[g]
            G = genes_block(up_all[:K], dn_all[:K])
            nb_a = neighbours(g, pool, N_NEIGH)
            pre = dict(other=None, other_cls=None, other_letter=None, knn_letter=L[knn_vote(nb_a)], placeholder=old,
                       placeholder_changed=h.date_symbol_changed.get(g, ""), in_main=g in picked)
            conds = [("placeholder_only", NAMED.format(old), NODATA, True), ("placeholder_real", NAMED.format(old), G, False)]
            if g not in picked:
                conds += [("hidden_real", HIDDEN, G, False), ("name_only", NAMED.format(g), NODATA, True),
                          ("name_real", NAMED.format(g), G, False)]
            for cond, ident, body, kn in conds:
                it = {**base(g, cond, subset="placeholder", **pre), "prompt": prompt(cell, ident, body, classes, knowledge=kn)}
                if cond in ("hidden_real", "name_only", "name_real"):
                    it["id"] = it["id"].replace(f":{cond}", f":{cond}:ph")
                items.append(it)
        # unlabelled probe: uncharacterised knockdowns outside the pool (+ dropped ZNF207)
        lib = dict(pool)
        for g in sorted(set(uninf) | (DROP & set(sig))):
            up = [x for x in sig[g][0] if x != g and x not in mask]
            dn = [x for x in sig[g][1] if x != g and x not in mask]
            if len(up) < D.MIN_LIST or len(dn) < D.MIN_LIST:
                continue
            L2 = {**lib, "__q__": ("?", up, dn)}
            nb = neighbours("__q__", L2, 3)
            labs = [x[2] for x in nb]
            G = genes_block(up[:K], dn[:K])
            pre = dict(other=None, other_cls=None, other_letter=None, knn_letter=L[knn_vote(nb)],
                       knn_agree=max(Counter(labs).values()), knn_sim=float(np.mean([x[0] for x in nb])))
            for cond, ident in (("probe_hidden", HIDDEN), ("probe_named", NAMED.format(g))):
                it = {**base(g, cond, subset="probe", **pre), "prompt": prompt(cell, ident, G, classes)}
                it["gold"], it["cls"] = None, None
                items.append(it)
        stats[cell] = dict(classes={c: dict(n_pool=len(by[c]), n_query=min(PER_CLASS, len(by[c])),
                                            knn_recall=round(I["recall"][c], 3)) for c in classes},
                           n_pool=len(pool), n_query=len(picked),
                           knn_query_acc=round(float(np.mean([I["hit"][g] for g in picked])), 3),
                           n_placeholder=len(ph), n_uninf_pool=len(uninf), twin_classes=sorted(twin_cls))
        json.dump({g: [v[0], v[1][:K], v[2][:K]] for g, v in pool.items()}, open(out.parent / f"pool_{cell}.json", "w"))
    out.parent.mkdir(parents=True, exist_ok=True)
    ids = [it["id"] for it in items]
    assert len(ids) == len(set(ids)), "duplicate ids"
    with open(out, "w") as f:
        for it in items:
            f.write(json.dumps(it) + "\n")
    (out.parent / "mask.txt").write_text("\n".join(sorted(mask)))
    (out.parent / "stats.json").write_text(json.dumps(stats, indent=1))
    cnt = Counter((it["source"], it["arm"], it["subset"]) for it in items)
    for cell, s in stats.items():
        print(f"[{cell}] {len(s['classes'])} classes, {s['n_query']} queries / {s['n_pool']} pool, kNN on queries "
              f"{s['knn_query_acc']}, placeholders {s['n_placeholder']}, uninformative names {s['n_uninf_pool']}")
        for c, x in s["classes"].items():
            print(f"    {x['knn_recall']:.2f}  {x['n_query']:3d}/{x['n_pool']:3d}  {c}")
    print(f"mask {len(mask)} genes")
    for k, v in sorted(cnt.items()):
        print(" ", k, v)
    print(Counter(it["condition"] for it in items))
    print(f"{len(items)} items -> {out}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=D.DATA)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    build(a.data, a.out, a.seed)


if __name__ == "__main__":
    main()
