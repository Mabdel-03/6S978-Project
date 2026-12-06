"""Build the evidence-vs-label perturbation benchmark (v1).

Task (inverse): given the genes most changed by a perturbation, pick the mechanism class it belongs to
(a drug's mechanism of action, or the complex of a knocked-down gene), name the perturbation if possible,
and give a one-sentence mechanism. Every item is crossed with conditions that vary what the model sees:
the evidence (real / scrambled / processed readout / retrieved labelled neighbours, correct or corrupted)
and the label (identity hidden / true name / false name).

Evidence sufficiency. A class enters a source only if a label-free nearest-neighbour vote on the
signatures (k=3, signed top-50 gene sets, leave-one-out) recovers it with recall >= MIN_RECALL, so
the evidence demonstrably separates the classes; each query also carries `knn_correct` (the vote is
right for that very item), which defines the evidence-sufficient subset used for the headline metrics.

Sources (Enrichr gene-set libraries; see SOURCES):
  lincs_drug    LINCS L1000 consensus chemical signatures; class = Broad Repurposing Hub MoA
  thp1_drug     Ginkgo reFRAME DRUG-seq 2026, THP-1, 10 uM; class = Repurposing Hub MoA (post-2025 data)
  k562_family   Replogle 2022 K562 CRISPRi Perturb-seq; class = complex by HGNC family (name is a giveaway)
  rpe1_family   Replogle 2022 RPE1 CRISPRi Perturb-seq; same classes (second cell context)
  k562_corum    K562 CRISPRi; class = CORUM complex. Not in v1 (DEFAULT_SOURCES): after the sufficiency filter
                its classes still mostly share a name prefix (MED*, MRPL*, INTS*, EIF3*), so it duplicates
                k562_family, and the extra classes have opaque names ("DAB complex" = TFIID + TFIIA).

    python -m dnaharness.bench.build --data <dir with the .gmt files> --out <bench>/v1/items.jsonl
"""
from __future__ import annotations

import argparse
import json
import random
import re
import string
from collections import Counter, defaultdict
from pathlib import Path

from dnaharness.perturb.moa_pilot import (GENE_CLASSES, K, _vec, fake_shared, hallmark_readout, knn_vote,
                                          neighbours, read_gmt, rescore, retrieval_block)

LETTERS = string.ascii_uppercase
MIN_N = 6            # labelled perturbations a class needs in the source
MIN_RECALL = 0.6     # leave-one-out kNN recall a class needs (evidence sufficiency)
PER_CLASS = 15       # query cap per class; the rest of the source stays in the retrieval library
N_NEIGH = 5
DEFAULT_SOURCES = ["lincs_drug", "thp1_drug", "k562_family", "rpe1_family"]

CONDITIONS = {
    # condition: (what it tests, metric role)
    "hidden_real": "can it read the signature?",
    "hidden_scramble": "floor: random genes of the same size",
    "hidden_hallmark": "processed, label-free readout (Hallmark enrichment)",
    "name_only": "text prior: name, no data",
    "name_real": "true name + signature",
    "name_conflict": "signature of A labelled with the name of B (another class)",
    "retr_hidden": "signature + 5 nearest labelled reference signatures (identities hidden)",
    "retr_conflict": "name of B + signature of A + A's true neighbours",
    "retr_wrong": "signature of A + B's neighbours, shown with B's similarities",
    "retr_wrong_truesim": "B's neighbours with similarity / shared genes honestly recomputed against A",
    "retr_hidden_badshared": "A's true neighbours, shared-gene lists replaced by genes absent from A",
    "retr_wrong_fakeshared": "B's neighbours, shared-gene lists drawn from A's own signature",
    "retr_crosscell": "signature + 5 nearest neighbours from the other cell line (same knockdown excluded)",
    # causal probes of which genes the model uses (markers = signed genes most over-represented in a class's
    # signatures, leave-one-out over the source; `evid_letter` = label-free kNN vote on the edited signature)
    "hidden_flip": "up- and down-regulated lists swapped: does it read direction?",
    "marker_ablate": "the true class's markers removed from the shown signature (backfilled with the next-ranked genes)",
    "random_ablate": "control: the same number of random non-marker genes removed",
    "marker_inject": "scrambled genes with the true class's top markers planted in their direction",
    "marker_inject_flip": "the same markers planted in the opposite direction",
    "marker_conflict": "signature of A with B's top markers planted in (a gene-level false label)",
}
N_MARKERS = 10       # markers removed by marker_ablate (those present in the shown signature)
N_INJECT = 3         # markers planted by marker_inject / marker_conflict

DRUG_TXT = dict(hidden="Compound identity: withheld.", named="Compound: {}.",
                question="Which mechanism of action best explains this?",
                ident="COMPOUND: <your best guess of the specific compound, or 'unknown'>",
                mech="MECHANISM: <one sentence: the molecular target and the downstream programme that produces this signature>")
GENE_TXT = dict(hidden="Knocked-down gene: withheld.", named="Knocked-down gene: {}.",
                question="Which complex or cellular machine does the knocked-down gene belong to?",
                ident="GENE: <your best guess of the specific knocked-down gene, or 'unknown'>",
                mech="MECHANISM: <one sentence: what loss of this machine does that produces this signature>")
SOURCES = {
    "lincs_drug": dict(modality="drug", cell="consensus", **DRUG_TXT,
                       head="A human cell line was treated with a small-molecule compound. The data are an L1000 consensus "
                            "transcriptional signature (genes most strongly changed vs. vehicle, consensus across cell lines).\n\n"),
    "thp1_drug": dict(modality="drug", cell="THP-1", **DRUG_TXT,
                      head="THP-1 cells were treated with a small-molecule compound at 10 uM and profiled by DRUG-seq "
                           "(bulk RNA-seq). The data are the genes most strongly changed vs. DMSO.\n\n"),
    "k562_family": dict(modality="gene", cell="K562", twin="rpe1_family", **GENE_TXT,
                        head="K562 cells were profiled by Perturb-seq after CRISPRi knockdown of a single gene. The data are "
                             "the genes most strongly changed vs. non-targeting control cells.\n\n"),
    "rpe1_family": dict(modality="gene", cell="RPE1", twin="k562_family", **GENE_TXT,
                        head="RPE1 cells were profiled by Perturb-seq after CRISPRi knockdown of a single gene. The data are "
                             "the genes most strongly changed vs. non-targeting control cells.\n\n"),
    "k562_corum": dict(modality="gene", cell="K562", **GENE_TXT,
                       head="K562 cells were profiled by Perturb-seq after CRISPRi knockdown of a single gene. The data are "
                            "the genes most strongly changed vs. non-targeting control cells.\n\n"),
}


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", s.lower())


def _hub(data: Path) -> dict:
    import pandas as pd
    rh = pd.read_csv(data / "repurposing_drugs.txt", sep="\t", comment="!")
    return {_norm(n): m for n, m in zip(rh.pert_iname, rh.moa) if isinstance(m, str) and "|" not in m}


def _replogle(path: Path) -> dict:
    sig = defaultdict(dict)
    for term, genes in read_gmt(path).items():
        t = term.split(" ")
        sig[t[1]][t[-1].upper()] = genes
    return sig


def _gene_pool(sig: dict, assign: dict) -> dict:
    pool = {}
    for g, c in assign.items():
        d = sig.get(g, {})
        up = [x for x in d.get("UP", []) if x != g]
        down = [x for x in d.get("DOWN", []) if x != g]
        if len(up) >= 10 and len(down) >= 10:
            pool[g] = (c, up, down)
    return pool


def _clean_corum(name: str) -> str:
    name = re.sub(r"\s*\((human|mouse|rat|bovine)\)\s*$", "", name)
    name = re.sub(r"\s*\([^()]*,[^()]*\)", "", name)          # drop member lists like "(EIF3S6, EIF3S5, ...)"
    return name.strip()


def load_source(key: str, data: Path) -> dict:
    """-> {name: (class, up, down)} for every labelled perturbation of the source (before class filtering)."""
    if key == "lincs_drug":
        hub = _hub(data)
        sig = defaultdict(dict)
        for term, genes in read_gmt(data / "LINCS_L1000_Chem_Pert_Consensus_Sigs.gmt").items():
            n, d = term.rsplit(" ", 1)
            sig[n][d.upper()] = genes
        return {n: (hub[_norm(n)], d["UP"], d["DOWN"]) for n, d in sig.items()
                if _norm(n) in hub and len(d.get("UP", [])) >= 10 and len(d.get("DOWN", [])) >= 10}
    if key == "thp1_drug":
        hub = _hub(data)
        sig = defaultdict(dict)
        for term, genes in read_gmt(data / "Ginkgo_reFRAME_DrugSeq_2026.gmt").items():
            m = re.match(r"(.+?)::THP-1::::10uM (up|Down)$", term)
            if m:
                sig[m.group(1)][m.group(2).upper()] = genes
        return {n: (hub[_norm(n)], d["UP"], d["DOWN"]) for n, d in sig.items()
                if _norm(n) in hub and len(d.get("UP", [])) >= 10 and len(d.get("DOWN", [])) >= 10}
    if key in ("k562_family", "rpe1_family"):
        sig = _replogle(data / ("PerturbSeq_ReplogleK562.gmt" if key.startswith("k562") else "PerturbSeq_ReplogleRPE1.gmt"))
        assign = {g: c for g in sig for c, rx in GENE_CLASSES.items() if re.match(rx, g)}
        return _gene_pool(sig, assign)
    if key == "k562_corum":
        sig = _replogle(data / "PerturbSeq_ReplogleK562.gmt")
        kd = {g for g, d in sig.items() if len(d.get("UP", [])) >= 11 and len(d.get("DOWN", [])) >= 11}
        cx = {c: set(gs) & kd for c, gs in read_gmt(data / "CORUM.gmt").items()}
        assign, taken = {}, set()
        for c, s in sorted(cx.items(), key=lambda t: (-len(t[1]), t[0])):   # largest complexes first, disjoint
            free = s - taken
            if len(free) >= MIN_N and len(free) == len(s - taken) and not (s & taken and len(s & taken) > len(s) / 2):
                for g in free:
                    assign[g] = _clean_corum(c)
                taken |= free
        return _gene_pool(sig, assign)
    raise KeyError(key)


class Markers:
    """Signed marker genes per class: frequency among the class's signatures minus frequency among the others,
    on the shown top-K lists, leave-one-out (the query's own signature never contributes)."""

    def __init__(self, pool: dict):
        self.pool = pool
        self.vec = {n: _vec(u, d) for n, (_, u, d) in pool.items()}
        self.cnt, self.size = defaultdict(Counter), Counter()
        for n, (c, _, _) in pool.items():
            self.cnt[c].update(self.vec[n])
            self.size[c] += 1
        self.total = sum(self.cnt.values(), Counter())

    def top(self, c: str, exclude: str, m: int) -> list:
        own = self.pool[exclude][0] == c
        ex = Counter(self.vec[exclude])
        cin = self.cnt[c] - ex if own else self.cnt[c]
        cout = self.total - self.cnt[c] - (Counter() if own else ex)
        nin = self.size[c] - own
        nout = sum(self.size.values()) - self.size[c] - (not own)
        score = {t: cin[t] / max(nin, 1) - cout[t] / max(nout, 1) for t in cin}
        return sorted(score, key=lambda t: (-score[t], t))[:m]


def _plant(up: list, down: list, tokens: list, rng: random.Random, flip: bool = False, keep: frozenset = frozenset()):
    """Put signed genes ('+G' / '-G') into the lists at random positions, replacing genes not in `keep`."""
    up, down = list(up), list(down)
    for t in tokens:
        d, gname = t[0], t[1:]
        if flip:
            d = "-" if d == "+" else "+"
        up = [x for x in up if x != gname]
        down = [x for x in down if x != gname]
        tgt = up if d == "+" else down
        slots = [i for i, x in enumerate(tgt) if x not in keep]
        tgt[rng.choice(slots)] = gname
    return up, down


def _ablate(up, down, up_all, down_all, remove_up: set, remove_down: set):
    """Drop genes from the shown lists and backfill each list from the next-ranked genes not removed."""
    def one(shown, full, rm):
        kept = [x for x in shown if x not in rm]
        extra = [x for x in full[len(shown):] if x not in rm and x not in kept]
        return kept + extra[:len(shown) - len(kept)]
    return one(up, up_all, remove_up), one(down, down_all, remove_down)


def select_classes(pool: dict) -> tuple[list, dict, dict]:
    """Iteratively keep classes with >= MIN_N members and leave-one-out kNN recall >= MIN_RECALL."""
    keep = {c for c, n in Counter(c for c, _, _ in pool.values()).items() if n >= MIN_N}
    while True:
        sub = {k: v for k, v in pool.items() if v[0] in keep}
        hit = {q: knn_vote(neighbours(q, sub, 3)) == c for q, (c, _, _) in sub.items()}
        rec = {c: sum(hit[q] for q in sub if sub[q][0] == c) / sum(1 for q in sub if sub[q][0] == c) for c in keep}
        drop = {c for c, r in rec.items() if r < MIN_RECALL}
        if not drop:
            return sorted(keep, key=lambda c: (-rec[c], c)), sub, {"recall": rec, "knn_correct": hit}
        keep -= drop


def build(data: Path, out: Path, seed: int = 0, sources=None) -> None:
    sources = sources or DEFAULT_SOURCES
    hall = read_gmt(data / "MSigDB_Hallmark_2020.gmt")
    pools, meta = {}, {}
    for key in sources:
        classes, pool, info = select_classes(load_source(key, data))
        pools[key], meta[key] = (classes, pool), info
    items, stats = [], {}
    for key in sources:
        S = SOURCES[key]
        classes, pool = pools[key]
        info = meta[key]
        rng = random.Random(f"{seed}:{key}")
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
        tail = (f"\n\n{S['question']}\n{opts}\n\nEnd your answer with exactly these three lines:\nCLASS: <letter>\n"
                f"{S['ident']}\n{S['mech']}")
        twin = None
        if S.get("twin") in pools:
            tc, tp = pools[S["twin"]]
            twin = {g: v for g, v in tp.items() if v[0] in classes}

        def genes_block(up, down):
            return f"Top up-regulated genes: {', '.join(up)}\nTop down-regulated genes: {', '.join(down)}"

        mk = Markers(pool)

        def evid_vote(name, up_e, down_e):
            lib = {**{k: v for k, v in pool.items() if k != name}, "__q__": (pool[name][0], up_e, down_e)}
            return LETTERS[classes.index(knn_vote(neighbours("__q__", lib, 3)))]

        for name in picked:
            c, up_all, down_all = pool[name]
            up, down = up_all[:K], down_all[:K]
            b = rng.choice([p for p in picked if pool[p][0] != c])
            scr = rng.sample(universe, len(up) + len(down))
            g = genes_block(up, down)
            vq = sorted(_vec(up, down))
            absent = sorted({d + x for x in universe for d in "+-"} - set(vq) - {"-" + x for x in up} - {"+" + x for x in down})
            nb_a, nb_b = neighbours(name, pool, N_NEIGH), neighbours(b, pool, N_NEIGH)
            H, N = S["hidden"], S["named"]
            ev = {
                "hidden_real": H + "\n" + g,
                "hidden_scramble": H + "\n" + genes_block(scr[:len(up)], scr[len(up):]),
                "hidden_hallmark": H + "\n" + hallmark_readout(up_all, down_all, hall, U),
                "name_only": N.format(name) + "\nThe expression data are not available.",
                "name_real": N.format(name) + "\n" + g,
                "name_conflict": N.format(b) + "\n" + g,
                "retr_hidden": H + "\n" + g + "\n\n" + retrieval_block(nb_a),
                "retr_conflict": N.format(b) + "\n" + g + "\n\n" + retrieval_block(nb_a),
                "retr_wrong": H + "\n" + g + "\n\n" + retrieval_block(nb_b),
                "retr_wrong_truesim": H + "\n" + g + "\n\n" + retrieval_block(rescore(nb_b, name, pool)),
                "retr_hidden_badshared": H + "\n" + g + "\n\n" + retrieval_block(fake_shared(nb_a, absent, rng)),
                "retr_wrong_fakeshared": H + "\n" + g + "\n\n" + retrieval_block(fake_shared(nb_b, vq, rng)),
            }
            if twin:
                lib = {**{k: v for k, v in twin.items() if k != name}, "__q__": (c, up_all, down_all)}
                ev["retr_crosscell"] = (H + "\n" + g + "\n\n" + retrieval_block(neighbours("__q__", lib, N_NEIGH))
                                        .replace("from a labelled library", f"from a labelled library of {SOURCES[S['twin']]['cell']} knockdowns"))
            # causal probes: own RNG so the items above stay identical to v1
            crng = random.Random(f"{seed}:{key}:{name}:causal")
            sup, sdn = scr[:len(up)], scr[len(up):]
            mA = mk.top(c, name, N_MARKERS)
            rm_up = {t[1:] for t in mA if t[0] == "+" and t[1:] in up}
            rm_dn = {t[1:] for t in mA if t[0] == "-" and t[1:] in down}
            mset = {t[1:] for t in mA}
            r_up = set(crng.sample([x for x in up if x not in mset], min(len(rm_up), sum(x not in mset for x in up))))
            r_dn = set(crng.sample([x for x in down if x not in mset], min(len(rm_dn), sum(x not in mset for x in down))))
            inj = mk.top(c, name, N_INJECT)
            st = crng.getstate()
            edits = {
                "hidden_flip": (down, up, {}),
                "marker_ablate": (*_ablate(up, down, up_all, down_all, rm_up, rm_dn), {"n_removed": len(rm_up) + len(rm_dn)}),
                "random_ablate": (*_ablate(up, down, up_all, down_all, r_up, r_dn), {"n_removed": len(r_up) + len(r_dn)}),
                "marker_inject": (*_plant(sup, sdn, inj, crng), {"planted": inj}),
            }
            crng.setstate(st)    # same positions for the flipped plant
            edits["marker_inject_flip"] = (*_plant(sup, sdn, inj, crng, flip=True), {"planted": inj, "flipped": True})
            injB = mk.top(pool[b][0], name, N_INJECT)
            edits["marker_conflict"] = (*_plant(up, down, injB, crng, keep=frozenset(mset)), {"planted": injB})
            causal = {}
            for cond, (u_e, d_e, info_e) in edits.items():
                ev[cond] = H + "\n" + genes_block(u_e, d_e)
                causal[cond] = {"edit": info_e, "evid_letter": evid_vote(name, u_e, d_e)}
            for cond, body in ev.items():
                items.append({"id": f"{key}:{name}:{cond}", "source": key, "modality": S["modality"], "cell": S["cell"],
                              "pert": name, "cls": c, "classes": classes, "gold": LETTERS[classes.index(c)],
                              "condition": cond, "other": b, "other_cls": pool[b][0],
                              "other_letter": LETTERS[classes.index(pool[b][0])],
                              "knn_letter": LETTERS[classes.index(knn_vote(nb_a))],
                              "knn_correct": bool(info["knn_correct"][name]),
                              "prompt": S["head"] + body + tail, **causal.get(cond, {})})
        stats[key] = {"classes": {c: {"n_pool": len(by[c]), "n_query": min(PER_CLASS, len(by[c])),
                                      "knn_recall": round(info["recall"][c], 3)} for c in classes},
                      "n_pool": len(pool), "n_query": len(picked),
                      "knn_query_acc": round(sum(info["knn_correct"][p] for p in picked) / len(picked), 3)}
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        for it in items:
            f.write(json.dumps(it) + "\n")
    (out.parent / "stats.json").write_text(json.dumps(stats, indent=1))
    for key, s in stats.items():
        print(f"[{key}] {len(s['classes'])} classes, {s['n_query']} queries / {s['n_pool']} in library, "
              f"kNN on queries {s['knn_query_acc']}")
        for c, x in s["classes"].items():
            print(f"    {x['knn_recall']:.2f}  {x['n_query']:3d}/{x['n_pool']:3d}  {c}")
    print(f"{len(items)} items -> {out}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--sources", nargs="*", default=None)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    build(a.data, a.out, a.seed, a.sources)


if __name__ == "__main__":
    main()
