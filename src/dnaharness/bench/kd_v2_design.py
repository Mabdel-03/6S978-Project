"""Gene-knockdown track v2, stage 1: design and feasibility (no model runs, no API calls, CPU only).

v1 knockdown classes were HGNC symbol families (RPL*, MRPL*, PSM*, ...), so the class was a regex on the name and
the signature also carried family names (README V6). v2 replaces them with *functional modules* defined from Gene
Ontology (Enrichr GO_Biological_Process_2023 / GO_Cellular_Component_2023, a priori term lists in MODULES), and masks
every annotated module gene out of the displayed signature, so the evidence has to be read through downstream
programmes.

    python -m dnaharness.bench.kd_v2_design classes  [--source enrichr|full|gwps] [--data $DATA] [--out $S/bench/v2_kd/design]
    python -m dnaharness.bench.kd_v2_design hallmark [...]   # only after the pre-registration YAML is committed
    python -m dnaharness.bench.kd_v2_design uninformative [...]

classes        candidate modules -> exclusive gene labels -> unmasked and masked kNN filter (k=3, signed top-50,
               LOO recall >= 0.6, >= 6 members), masked vs unmasked kNN, symbol-prefix leakage per class, residual
               family-stem leakage in the masked lists, Hallmark coverage after masking (no enrichment)
hallmark       top Hallmark programmes per passing class on the masked shown lists; test of
               benchmark/validity_expected_pathways_kd_v2.yaml (same test as validity.hallmark)
uninformative  poorly characterised knocked-down genes (symbol pattern / GO-sparse): annotation, kNN vote
"""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from dnaharness.bench.build import MIN_N, MIN_RECALL, _replogle
from dnaharness.bench.validity import Space, hallmark_matrix
from dnaharness.perturb.moa_pilot import K, read_gmt

S = Path.home() / "orcd/scratch/6S978"
DATA = S / "pilot_perturb/data"
FULL = S / "pilot_perturb/replogle2022"
OUT = S / "bench/v2_kd/design"
PYLIB_H5 = S / "pylib_h5"            # h5py installed with `uv pip install --target` (the main env has none)
REPO = Path(__file__).resolve().parents[3]
PREREG = REPO / "benchmark/validity_expected_pathways_kd_v2.yaml"
GO_LIBS = ("GO_Biological_Process_2023.gmt", "GO_Cellular_Component_2023.gmt")   # 2025 libraries miss MCM2, RPL17, ...
HGNC = "hgnc_complete_set.txt"
CELLS = {"enrichr": {"k562": "PerturbSeq_ReplogleK562.gmt", "rpe1": "PerturbSeq_ReplogleRPE1.gmt"},
         "full": {"k562": "K562_essential_normalized_bulk_01.h5ad", "rpe1": "rpe1_normalized_bulk_01.h5ad"},
         "gwps": {"k562": "K562_gwps_normalized_bulk_01.h5ad"}}
MIN_LIST = 10        # genes per direction a signature needs after masking (as v1 after target removal)
KEEP = 400           # full data: genes kept per direction (ranked by z) before masking
FULL_P, FULL_AD = 0.05, 50   # full data: energy-test p < 0.05 and >= 50 Anderson-Darling DE genes (Replogle 2022)

# Candidate functional modules, fixed before any kNN / enrichment was run on them. Each is the union of the listed
# GO terms (Enrichr GO_*_2023, matched by GO ID). Chosen to cut across symbol families: e.g. cytosolic translation
# mixes RPL/RPS/EIF/EEF, transcription initiation mixes TAF/GTF2/POLR2/MED/TBP.
MODULES = {
    "cytosolic translation": ["GO:0002181", "GO:0002183", "GO:0006414"],     # cytoplasmic translation (+initiation, elongation)
    "ribosome biogenesis (rRNA processing)": ["GO:0006364", "GO:0042274", "GO:0042273"],
    "mRNA splicing": ["GO:0000398", "GO:0000387"],                           # mRNA splicing via spliceosome, snRNP assembly
    "mitochondrial translation": ["GO:0032543"],
    "oxidative phosphorylation (respiratory chain)": ["GO:0033108", "GO:0019646", "GO:0042776"],
    "DNA replication": ["GO:0006260", "GO:0006270", "GO:0006261"],
    "tRNA aminoacylation": ["GO:0006418", "GO:0043039"],
    "proteasome-mediated protein degradation": ["GO:0043248", "GO:0043161"],
    "Pol II transcription initiation": ["GO:0006367", "GO:0051123"],
    "RNA exosome": ["GO:0101019"],                                           # CC nucleolar exosome
    "nucleocytoplasmic transport (nuclear pore)": ["GO:0006913", "GO:0006406", "GO:0006606", "GO:0006999"],
    "chaperone-mediated protein folding": ["GO:0051084", "GO:0051085"],
    "mitotic chromosome segregation": ["GO:0000070", "GO:0007094"],
    "mRNA 3'-end processing": ["GO:0031123"],
    "snRNA processing (Integrator)": ["GO:0034472", "GO:0016180"],
    "ER-to-Golgi transport and N-glycosylation": ["GO:0006888", "GO:0006487"],
    "mitochondrial protein import": ["GO:0030150"],
    "Pol I / Pol III transcription": ["GO:0006360", "GO:0042797"],
    "cholesterol biosynthesis": ["GO:0006695"],
    "heme biosynthesis": ["GO:0006783"],
    "iron-sulfur cluster assembly": ["GO:0016226"],
}
UNCHAR_RX = re.compile(r"^(C\d+orf\d+|FAM\d+[A-Z]?\d*|TMEM\d+[A-Z]?|CCDC\d+[A-Z]?|KIAA\d+|ZNF\d+[A-Z]?|LOC\d+)$",
                       re.IGNORECASE)
HALL_MAIN = ["p53 Pathway", "Unfolded Protein Response", "mTORC1 Signaling", "Oxidative Phosphorylation",
             "Myc Targets V1", "E2F Targets", "G2-M Checkpoint", "heme Metabolism", "Cholesterol Homeostasis"]


# ------------------------------------------------------------------------------------------------ annotation
class Symbols:
    """Map any symbol (old, alias, upper-cased 'C1ORF131') or Ensembl gene ID to the current HGNC symbol. Order:
    approved symbol, case-insensitive approved, unique previous symbol, unique alias; otherwise unchanged."""

    def __init__(self, data: Path):
        h = pd.read_csv(data / HGNC, sep="\t", dtype=str, usecols=["symbol", "status", "prev_symbol", "alias_symbol",
                                                                    "ensembl_gene_id"])
        h = h[h.status == "Approved"]
        self.m = {}
        app = set(h.symbol)
        for s in h.symbol:
            self.m[s] = s
            self.m.setdefault(s.upper(), s)
        for col in ("prev_symbol", "alias_symbol"):
            cand = defaultdict(set)
            for s, v in zip(h.symbol, h[col]):
                if isinstance(v, str):
                    for x in v.split("|"):
                        cand[x].add(s)
            for x, ss in cand.items():
                if len(ss) == 1 and x not in app:
                    self.m.setdefault(x, next(iter(ss)))
                    self.m.setdefault(x.upper(), next(iter(ss)))
        self.ens = {e: s for e, s in zip(h.ensembl_gene_id, h.symbol) if isinstance(e, str)}

    def __call__(self, s: str, ens: str | None = None) -> str:
        if ens and ens in self.ens:
            return self.ens[ens]
        return self.m.get(s) or self.m.get(s.upper()) or s


def go_terms(data: Path, sym: Symbols) -> dict:
    out = {}
    for lib in GO_LIBS:
        for t, gs in read_gmt(data / lib).items():
            m = re.search(r"\((GO:\d+)\)$", t)
            out[m.group(1) if m else t] = (t, {sym(g) for g in gs})
    return out


def module_sets(data: Path, sym: Symbols) -> dict:
    go = go_terms(data, sym)
    out = {}
    for m, ids in MODULES.items():
        miss = [t for t in ids if t not in go]
        if miss:
            raise KeyError(f"{m}: GO terms not found: {miss}")
        out[m] = set().union(*(go[t][1] for t in ids))
    return out


def go_counts(data: Path, sym: Symbols) -> Counter:
    c = Counter()
    for _, gs in go_terms(data, sym).values():
        c.update(gs)
    return c


def assign(genes, mods: dict):
    """Exclusive labels: a gene in exactly one module's set gets that module; genes in >= 2 are 'ambiguous'."""
    lab, amb = {}, {}
    for g in genes:
        hit = [m for m, s in mods.items() if g in s]
        if len(hit) == 1:
            lab[g] = hit[0]
        elif len(hit) > 1:
            amb[g] = hit
    return lab, amb


def _h5():
    import sys
    try:
        import h5py
    except ImportError:
        sys.path.insert(0, str(PYLIB_H5))
        import h5py
    return h5py


def _full(path: Path, sym: Symbols):
    """Replogle 2022 pseudobulk z-scores (rows = perturbations, cols = measured genes) -> {target: (up, down)}:
    genes with z > 0 ranked by z (up) and z < 0 ranked by -z (down), KEEP per direction. Perturbations must pass the
    energy test and have >= FULL_AD DE genes; for a target with several entries (guide sets) the one with most DE
    genes is used."""
    h5py = _h5()
    f = h5py.File(path, "r")
    o, v = f["obs"], f["var"]
    idx = [x.decode() for x in o["gene_transcript"][:]]
    p, ad = o["energy_test_p_value"][:], o["anderson_darling_counts"][:]
    cats = [x.decode() for x in v["__categories"]["gene_name"][:]]
    gname = [cats[i] for i in v["gene_name"][:]]
    gid = [x.decode() for x in v["gene_id"][:]]
    genes = np.array([sym(n, e) for n, e in zip(gname, gid)], dtype=object)
    best = {}
    for i, t in enumerate(idx):
        parts = t.split("_")
        if parts[1] == "non-targeting" or not (p[i] < FULL_P and ad[i] >= FULL_AD):
            continue
        g = sym(parts[1], parts[-1])
        if g not in best or ad[i] > ad[best[g]]:
            best[g] = i
    rows = sorted(best.values())
    X = f["X"][rows, :]
    out = {}
    for r, i in enumerate(rows):
        z = X[r]
        o_up = np.argsort(-z, kind="stable")[:KEEP]
        o_dn = np.argsort(z, kind="stable")[:KEEP]
        g = sym(idx[i].split("_")[1], idx[i].split("_")[-1])
        out[g] = ([genes[j] for j in o_up if z[j] > 0], [genes[j] for j in o_dn if z[j] < 0])
    return out, set(genes)


def signatures(source: str, cell: str, data: Path, sym: Symbols):
    """-> ({target: (UP list, DOWN list)} ranked, current HGNC symbols; universe of measurable genes)."""
    if source == "enrichr":
        sig = _replogle(data / CELLS[source][cell])
        out = {}
        for g, d in sig.items():
            out[sym(g)] = ([sym(x) for x in d.get("UP", [])], [sym(x) for x in d.get("DOWN", [])])
        return out, {x for u, d in out.values() for x in u + d}
    return _full(FULL / CELLS[source][cell], sym)


def make_pool(sig: dict, lab: dict, mask: set | None):
    """-> {gene: (class, up, down)}; target always removed; `mask` genes removed before taking the top-K."""
    pool = {}
    for g, c in lab.items():
        if g not in sig:
            continue
        rm = {g} | (mask or set())
        up = [x for x in sig[g][0] if x not in rm]
        dn = [x for x in sig[g][1] if x not in rm]
        if len(up) >= MIN_LIST and len(dn) >= MIN_LIST:
            pool[g] = (c, up, dn)
    return pool


# ------------------------------------------------------------------------------------------------ leakage
def _stem(g: str) -> str:
    m = re.match(r"[A-Z]+", g)
    return m.group(0) if m else g


RULES = {f"prefix{L}": (lambda g, L=L: g[:L]) for L in (2, 3, 4, 5)}
RULES["alpha_stem"] = _stem
RULES["stem_suffix3"] = lambda g: _stem(g)[-3:]      # e.g. *ARS (tRNA synthetases)


def prefix_leak(pool: dict) -> pd.DataFrame:
    """Leave-one-out symbol rule: predict the majority class of the *other* pool genes sharing the key (no
    neighbour -> wrong). One row per gene, one column per rule."""
    names = sorted(pool)
    lab = {n: pool[n][0] for n in names}
    rows = []
    for n in names:
        r = dict(gene=n, cls=lab[n])
        for rn, f in RULES.items():
            k = f(n)
            cnt = Counter(lab[o] for o in names if o != n and f(o) == k)
            best = max(cnt.values(), default=0)
            r[rn] = best > 0 and [c for c, v in cnt.items() if v == best] == [lab[n]]   # ties count as wrong
        rows.append(r)
    return pd.DataFrame(rows)


def stem_rule(pool: dict) -> tuple[float, float]:
    """Residual name leakage inside the shown lists: vote for the class whose members' alphabetic stems (>= 3
    letters, unique to one class; the query's own symbol excluded) occur most often in the shown genes."""
    names = sorted(pool)
    acc, present = [], []
    for q in names:
        st = defaultdict(set)
        for o in names:
            if o != q and len(_stem(o)) >= 3:
                st[_stem(o)].add(pool[o][0])
        uniq = {s: next(iter(c)) for s, c in st.items() if len(c) == 1}
        shown = pool[q][1][:K] + pool[q][2][:K]
        cnt = Counter(uniq[_stem(g)] for g in shown if _stem(g) in uniq)
        present.append(cnt.get(pool[q][0], 0) > 0)
        if cnt:
            top = max(cnt.values())
            acc.append([c for c, v in cnt.items() if v == top] == [pool[q][0]])
        else:
            acc.append(False)
    return float(np.mean(acc)), float(np.mean(present))


# ------------------------------------------------------------------------------------------------ kNN
def filt(pool: dict):
    """build.select_classes via validity.Space: -> (kept classes, recall, hit dict, kNN acc over the kept pool)."""
    if not pool:
        return set(), {}, {}, np.nan
    sp = Space(pool)
    keep, rec, hit = sp.select()
    return keep, rec, hit, (float(np.mean(list(hit.values()))) if hit else np.nan)


def loo_acc(pool: dict, classes: set):
    sub = {k: v for k, v in pool.items() if v[0] in classes}
    sp = Space(sub)
    idx = np.arange(len(sp.names))
    pred = sp.vote(idx, np.ones(len(idx), bool))
    hit = pred == sp.lab
    per = {c: float(hit[sp.lab == c].mean()) for c in classes}
    return float(hit.mean()), per, dict(zip(sp.names, hit))


# ------------------------------------------------------------------------------------------------ commands
def cmd_classes(source: str, data: Path, out: Path):
    sym = Symbols(data)
    mods = module_sets(data, sym)
    mask = set().union(*mods.values())
    hall = read_gmt(data / "MSigDB_Hallmark_2020.gmt")
    res, rows_cls, rows_mod, members = {}, [], [], {}
    print(f"{len(MODULES)} candidate modules, mask = union of their GO gene sets = {len(mask)} genes")
    for cell in CELLS[source]:
        sig, U = signatures(source, cell, data, sym)
        elig = {g for g, (u, d) in sig.items() if len([x for x in u if x != g]) >= MIN_LIST
                and len([x for x in d if x != g]) >= MIN_LIST}
        lab, amb = assign(elig, mods)
        for m in MODULES:
            rows_mod.append(dict(cell=cell, module=m, go_set=len(mods[m]), kd_eligible_in_set=len(elig & mods[m]),
                                 exclusive=sum(1 for v in lab.values() if v == m),
                                 ambiguous=sum(1 for v in amb.values() if m in v)))
        un = make_pool(sig, lab, None)
        ms = make_pool(sig, lab, mask)
        # fraction of the shown (unmasked) top-50 that masking removes
        frac_rm = np.mean([len([x for x in un[g][1][:K] + un[g][2][:K] if x in mask]) /
                           len(un[g][1][:K] + un[g][2][:K]) for g in un])
        cnt_un, cnt_ms = Counter(v[0] for v in un.values()), Counter(v[0] for v in ms.values())
        cand_un = {c for c, n in cnt_un.items() if n >= MIN_N}
        cand_ms = {c for c, n in cnt_ms.items() if n >= MIN_N}
        k_un, r_un, h_un, a_un = filt(un)
        k_ms, r_ms, h_ms, a_ms = filt(ms)
        # same class set, same genes: masking cost
        common = {g for g in ms if ms[g][0] in k_ms}
        a_same_un, per_un, _ = loo_acc({g: un[g] for g in common}, k_ms) if k_ms else (np.nan, {}, {})
        a_same_ms, per_ms, hit_ms = loo_acc({g: ms[g] for g in common}, k_ms) if k_ms else (np.nan, {}, {})
        # symbol-prefix leakage on the final masked pool
        final = {g: ms[g] for g in common}
        pl = prefix_leak(final)
        best_rule = max(RULES, key=lambda r: pl[r].mean())
        st_acc, st_present = stem_rule(final)
        st_acc_un, st_present_un = stem_rule({g: un[g] for g in common})
        # Hallmark coverage after masking (gene counts only; no enrichment)
        hall_cov = {h: (len(set(gs) & U), len(set(gs) & U - mask)) for h, gs in hall.items()}
        res[cell] = dict(
            eligible=len(elig), labelled=len(lab), ambiguous=len(amb), unmasked_pool=len(un), masked_pool=len(ms),
            mask_size=len(mask), frac_shown_removed_by_mask=float(frac_rm),
            unmasked=dict(candidates=len(cand_un), passing=len(k_un), acc=a_un, classes=sorted(k_un, key=lambda c: -r_un[c]),
                          recall={c: round(r_un[c], 3) for c in k_un}, n_pool=len(h_un)),
            masked=dict(candidates=len(cand_ms), passing=len(k_ms), acc=a_ms, classes=sorted(k_ms, key=lambda c: -r_ms[c]),
                        recall={c: round(r_ms[c], 3) for c in k_ms}, n_pool=len(h_ms)),
            same_set=dict(unmasked_acc=a_same_un, masked_acc=a_same_ms, n=len(common)),
            prefix_rule_best=best_rule, prefix_rule_best_acc=float(pl[best_rule].mean()),
            prefix_rule_acc={r: float(pl[r].mean()) for r in RULES},
            stem_rule_masked=st_acc, stem_present_masked=st_present,
            stem_rule_unmasked=st_acc_un, stem_present_unmasked=st_present_un,
            hallmark_coverage={h: hall_cov[h] for h in HALL_MAIN},
            chance=1 / len(k_ms) if k_ms else np.nan)
        for c in sorted(cand_ms | cand_un):
            m = [g for g in common if ms[g][0] == c]
            mem = pl[pl.cls == c]
            rows_cls.append(dict(
                cell=cell, cls=c, n_unmasked=cnt_un.get(c, 0), n_masked=cnt_ms.get(c, 0),
                recall_unmasked_filter=r_un.get(c), recall_masked_filter=r_ms.get(c),
                passes_unmasked=c in k_un, passes_masked=c in k_ms,
                loo_unmasked_same_set=per_un.get(c), loo_masked_same_set=per_ms.get(c),
                prefix_best_rule=float(mem[best_rule].mean()) if len(mem) else None,
                prefix_max_rule=float(mem[list(RULES)].mean().max()) if len(mem) else None,
                n_stems=len({_stem(g) for g in m}) if m else None,
                top_stem_share=(Counter(_stem(g) for g in m).most_common(1)[0][1] / len(m)) if m else None))
            if m:
                members[f"{cell}::{c}"] = sorted(m)
        pl.assign(cell=cell, knn_masked=[hit_ms.get(g) for g in pl.gene]).to_csv(out / f"prefix_leak_{cell}.csv", index=False)
        json.dump({g: [v[0], v[1][:K], v[2][:K]] for g, v in final.items()}, open(out / f"pool_masked_{cell}.json", "w"))
    pd.DataFrame(rows_mod).to_csv(out / "modules.csv", index=False)
    cl = pd.DataFrame(rows_cls)
    cl.to_csv(out / "classes.csv", index=False)
    (out / "summary.json").write_text(json.dumps(res, indent=1, default=float))
    (out / "members.json").write_text(json.dumps(members, indent=1))
    (out / "mask.txt").write_text("\n".join(sorted(mask)))
    pd.set_option("display.width", 250)
    print(pd.DataFrame(rows_mod).pivot_table(index="module", columns="cell",
                                              values=["kd_eligible_in_set", "exclusive", "ambiguous"]).to_string())
    for cell, r in res.items():
        print(f"\n== {cell}: eligible {r['eligible']}, labelled {r['labelled']} (ambiguous {r['ambiguous']}), "
              f"mask {r['mask_size']} genes removes {r['frac_shown_removed_by_mask']:.2f} of the unmasked shown genes")
        for k in ("unmasked", "masked"):
            x = r[k]
            print(f"  {k:9s}: {x['passing']}/{x['candidates']} classes pass, kNN acc {x['acc']:.3f} (n={x['n_pool']})")
        print(f"  same (masked-passing) set: unmasked {r['same_set']['unmasked_acc']:.3f} vs masked "
              f"{r['same_set']['masked_acc']:.3f} (n={r['same_set']['n']}); chance {r['chance']:.3f}")
        print(f"  prefix rules (masked pool): " + ", ".join(f"{k} {v:.2f}" for k, v in r['prefix_rule_acc'].items()))
        print(f"  stem-in-signature rule: masked {r['stem_rule_masked']:.2f} (own-stem present {r['stem_present_masked']:.2f}); "
              f"unmasked {r['stem_rule_unmasked']:.2f} ({r['stem_present_unmasked']:.2f})")
        print("  Hallmark genes in universe -> after mask: " + "; ".join(f"{h} {a}->{b}" for h, (a, b) in r['hallmark_coverage'].items()))
    print()
    print(cl.round(2).to_string(index=False))


def cmd_hallmark(source: str, data: Path, out: Path, top=6):
    import subprocess
    import yaml
    rev = subprocess.run(["git", "-C", str(REPO), "log", "-1", "--format=%h", "--", str(PREREG)],
                         capture_output=True, text=True).stdout.strip()
    if not rev:
        raise SystemExit(f"{PREREG.name} is not committed: commit the pre-registration before running enrichment")
    pre = yaml.safe_load(PREREG.read_text())
    hall = read_gmt(data / "MSigDB_Hallmark_2020.gmt")
    mask = set((out / "mask.txt").read_text().split())
    tops, tests = [], []
    sym = Symbols(data)
    for cell in CELLS[source]:
        sig, U = signatures(source, cell, data, sym)
        U = U - mask
        pool = {g: tuple(v) for g, v in json.load(open(out / f"pool_masked_{cell}.json")).items()}
        names = sorted(pool)
        lab = np.array([pool[n][0] for n in names], dtype=object)
        H, hn = hallmark_matrix(pool, names, hall, U, K)
        pd.DataFrame(H, index=names, columns=hn).assign(cls=lab).to_csv(out / f"hallmark_sig_{cell}.csv")
        from scipy.stats import mannwhitneyu
        for c in sorted(set(lab)):
            prof = H[lab == c].mean(0)
            o = np.argsort(-np.abs(prof))[:top]
            tops.append(dict(cell=cell, cls=c, n=int((lab == c).sum()),
                             top=" | ".join(f"{hn[j]} {'+' if prof[j] > 0 else '-'}{abs(prof[j]):.1f}" for j in o)))
            e = (pre.get(cell) or {}).get(c) or {}
            tl = ([("primary", e["primary"])] if e.get("primary") else []) + [("secondary", x) for x in e.get("secondary") or []]
            for role, t in tl:
                j = hn.index(t["pathway"])
                d = 1 if t["direction"] == "up" else -1
                rank = int(1 + (d * prof > d * prof[j]).sum())
                mem, oth = d * H[lab == c, j], d * H[lab != c, j]
                p = mannwhitneyu(mem, oth, alternative="greater").pvalue
                tests.append(dict(cell=cell, cls=c, role=role, pathway=t["pathway"], direction=t["direction"],
                                  class_mean=prof[j], rank=rank, mwu_p=p, frac_in_direction=float((mem > 0).mean()),
                                  status="confirmed" if rank <= 5 and p < 0.05 else
                                  ("partial" if rank <= 5 or p < 0.05 else "not confirmed")))
        # pre-registered marker genes (fraction of class members with the gene in the expected masked shown list)
        for c, e in (pre.get(cell) or {}).items():
            for dname, gs in (e.get("genes") or {}).items():
                for g in gs:
                    hit = np.array([g in (pool[n][1][:K] if dname == "up" else pool[n][2][:K]) for n in names])
                    m = lab == c
                    if not m.any():
                        continue
                    from scipy.stats import fisher_exact
                    a, b, cc, dd = hit[m].sum(), m.sum(), hit[~m].sum(), (~m).sum()
                    p = fisher_exact([[a, b - a], [cc, dd - cc]], alternative="greater")[1]
                    tests.append(dict(cell=cell, cls=c, role="gene", pathway=g, direction=dname,
                                      class_mean=a / b, rank=None, mwu_p=p, frac_in_direction=cc / max(dd, 1),
                                      status="supported" if a > 0 and a / b >= 2 * cc / max(dd, 1) and p < 0.05
                                      else ("masked" if g in mask else ("not measured" if g not in U else "not supported"))))
    T, Te = pd.DataFrame(tops), pd.DataFrame(tests)
    T.to_csv(out / "hallmark_top.csv", index=False)
    Te.to_csv(out / "hallmark_tests.csv", index=False)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_colwidth", 200)
    print(f"pre-registration {PREREG.name} @ {rev}\n")
    print(T.to_string(index=False))
    print()
    print(Te.round(3).to_string(index=False))


def cmd_uninformative(source: str, data: Path, out: Path):
    sym = Symbols(data)
    mods = module_sets(data, sym)
    mask = set((out / "mask.txt").read_text().split())
    gc = go_counts(data, sym)
    summ = json.loads((out / "summary.json").read_text())
    rows = []
    for cell in CELLS[source]:
        sig, _ = signatures(source, cell, data, sym)
        pool = {g: tuple(v) for g, v in json.load(open(out / f"pool_masked_{cell}.json")).items()}
        for g, (u, d) in sig.items():
            up = [x for x in u if x != g and x not in mask]
            dn = [x for x in d if x != g and x not in mask]
            pat = bool(UNCHAR_RX.match(g))
            sparse = gc.get(g, 0) <= 1
            if not (pat or sparse):
                continue
            hit = [m for m, s in mods.items() if g in s]
            r = dict(cell=cell, gene=g, pattern=pat, go_terms=gc.get(g, 0), modules="; ".join(hit),
                     passing_module="; ".join(m for m in hit if m in summ[cell]["masked"]["classes"]),
                     eligible=len(up) >= MIN_LIST and len(dn) >= MIN_LIST, n_up=len(u), n_down=len(d))
            if r["eligible"] and pool:
                lib = {**{k: v for k, v in pool.items() if k != g}, "__q__": ("?", up, dn)}
                sp = Space(lib)
                nb = sp.neigh([sp.idx["__q__"]], np.array([n != "__q__" for n in sp.names]), 3)[0]
                labs = [sp.lab[i] for i in nb]
                top, cnt = Counter(labs).most_common(1)[0]
                r.update(knn_vote=max(labs, key=labs.count), knn_agree=cnt,
                         knn_sim=float(np.mean([sp.S[sp.idx['__q__'], i] for i in nb])))
            rows.append(r)
    D = pd.DataFrame(rows)
    D.to_csv(out / "uninformative.csv", index=False)
    pd.set_option("display.width", 250)
    for cell, x in D.groupby("cell"):
        el = x[x.eligible]
        print(f"== {cell}: candidates {len(x)} (pattern {x.pattern.sum()}, GO<=1 {(x.go_terms <= 1).sum()}); "
              f"eligible {len(el)}; in any module {(el.modules != '').sum()}; in a passing module "
              f"{(el.passing_module != '').sum()}; kNN 3/3 agree {(el.knn_agree == 3).sum()}")
        y = el[(el.passing_module != "") | (el.pattern) | (el.knn_agree == 3)]
        print(y.drop(columns=["cell"]).round(3).to_string(index=False))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["classes", "hallmark", "uninformative"])
    ap.add_argument("--source", choices=list(CELLS), default="enrichr")
    ap.add_argument("--data", type=Path, default=DATA)
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args(argv)
    out = a.out / a.source
    out.mkdir(parents=True, exist_ok=True)
    {"classes": cmd_classes, "hallmark": cmd_hallmark, "uninformative": cmd_uninformative}[a.cmd](a.source, a.data, out)


if __name__ == "__main__":
    main()
