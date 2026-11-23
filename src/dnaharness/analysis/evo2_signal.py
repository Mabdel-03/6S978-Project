"""What IS the Evo2 probe signal on the 165-row cohort?  (follow-up to evo2_probe.py, regime A)

Same protocol as regime A (bio-mirage dna_probe_raw.py): StandardScaler + LogisticRegression(C=1),
5 folds grouped by DNA pair x 10 seeds -- and the SAME folds for every predictor, so all differences
are paired.  Three checks:

1. Residual.  Does the embedding predict anything beyond question text + variant class?
   `X|TV` = predictor X restricted to the labels seen with the row's (text, variant class) cell in the
   training fold.  A cell with one training label is answered by text + class alone, so any gain over
   the `TV` majority baseline comes from mixed cells.  Null: labels permuted within (text, class)
   cells (keeps everything text + class can explain, destroys any further DNA-label association).
2. Localization.  Evo2 is causal: ref and var embeddings agree (to bf16 noise, ~2-3% relative)
   upstream of the variant.  Ref-window / upstream features carry the LOCUS only (where in the gene);
   site and downstream ref->var differences carry the CHANGE.
3. Simple sequence baselines: variant class + indel length, bases at the site, +-10 bp context,
   position within the gene (from overlaps of the ~4 kb source sequences), 3-mer composition.

Variant class (v2): snv | mnv | ins | del, from the full source sequences (bio-mirage variant_span).
All windows put the first differing base at position 1024 (truncate_around per_side=1024).

    python -m dnaharness.analysis.evo2_signal --out results/evo2_signal      # serve env, CPU
"""
from __future__ import annotations

import argparse
import collections
import itertools
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from dnaharness import config
from dnaharness.analysis.evo2_probe import META, _folds, _lr, bm_kind

SITE = 1024
SEEDS = tuple(range(10))
BASES = "ACGT"


# ------------------------------------------------------------------------------------------ rows

def cohort() -> pd.DataFrame:
    from dnaharness.data import conditions
    from dnaharness.data.kegg import load_rows
    config.ensure_bio_mirage_on_path()
    from input_use.modalities.dna.importance import variant_span

    man = pd.read_parquet(config.path("manifest"))
    df = man[man.role == "cohort"].reset_index(drop=True)
    meta = pd.DataFrame([json.loads(l) for l in (config.path("datasets") / META / "rows.jsonl").read_text().splitlines()])
    df = df.merge(meta, on="row_id", how="left")
    idx = [json.loads(l) for l in (config.path("datasets") / "kegg-dx/_meta/index.jsonl").read_text().splitlines()]
    scr = {r["row_id"]: r["dna_shas"] for r in idx if r["condition"] == "scramble" and r["interface"] == "raw"}
    df["scr_ref_sha"] = [scr[r][0] for r in df.row_id]
    df["scr_var_sha"] = [scr[r][1] for r in df.row_id]
    src = {r["example_id"]: r for r in load_rows()}
    rec = collections.defaultdict(list)
    for rid in df.row_id:
        R, V = src[rid]["reference_sequence"], src[rid]["variant_sequence"]
        s, er, ev = variant_span(R, V)
        wr, wv = conditions.build(rid, ["wt"])["wt"].dna
        assert wr[:SITE] == wv[:SITE] and wr[SITE] != wv[SITE], rid
        d = len(V) - len(R)
        rec["dlen"].append(d)
        rec["v2"].append("ins" if d > 0 else "del" if d < 0 else ("snv" if er - s == 1 else "mnv"))
        rec["full_ref"].append(R)
        rec["full_start"].append(s)
        rec["win_ref"].append(wr)
        rec["win_var"].append(wv)
    for k, v in rec.items():
        df[k] = v
    df["vclass"] = [v if v in ("snv", "mnv") else f"{v}{abs(d)}" for v, d in zip(df.v2, df.dlen)]
    df["position_comp"], df["position"] = positions(df)
    df["kind"] = bm_kind(df.label.to_numpy(dtype=object), df.text_group_id.astype("category").cat.codes.to_numpy())
    cell_n = df.groupby(["text_group_id", "v2"]).label.transform("nunique")
    df["mixed_cell"] = cell_n > 1
    return df


def positions(df: pd.DataFrame, k: int = 61):
    """Relative genomic coordinate of each variant within its gene: rows whose source sequences
    overlap are chained by a UNIQUE k-mer centred on one row's variant found in the other's sequence.
    Returns (component id, offset within component)."""
    comp, pos = [None] * len(df), [0] * len(df)
    h = k // 2
    for g, idx in df.groupby("gene").groups.items():
        idx = list(idx)
        edges = collections.defaultdict(list)
        for i in idx:
            c, Ri = df.full_start[i], df.full_ref[i]
            if c - h < 0 or c + h + 1 > len(Ri):
                continue
            kmer = Ri[c - h:c + h + 1]
            for j in idx:
                a = df.full_ref[j].find(kmer)
                if i != j and a >= 0 and df.full_ref[j].rfind(kmer) == a:
                    off = (a + h) - df.full_start[j]          # pos_i - pos_j
                    edges[i].append((j, -off))                # pos_j = pos_i - off
                    edges[j].append((i, off))
        seen = {}
        for root in idx:
            if root in seen:
                continue
            seen[root] = (root, 0)
            todo = [root]
            while todo:
                u = todo.pop()
                for v, d in edges[u]:
                    if v not in seen:
                        seen[v] = (root, seen[u][1] + d)
                        todo.append(v)
        for i in idx:
            comp[i], pos[i] = f"{g}:{seen[i][0]}", seen[i][1]
    return comp, pos


# -------------------------------------------------------------------------------------- features

def _onehot(values, prefix=""):
    cats = sorted(set(values))
    return np.array([[float(v == c) for c in cats] for v in values]), [f"{prefix}{c}" for c in cats]


def _base(ch):
    return [float(ch == b) for b in BASES]


def simple_features(df: pd.DataFrame) -> dict:
    v2, _ = _onehot(df.v2)
    dl = df.dlen.to_numpy(float)
    cls = np.column_stack([v2, dl, np.abs(dl), ((dl != 0) & (dl % 3 == 0)).astype(float)])
    site = []
    for wr, wv in zip(df.win_ref, df.win_var):
        a, b = wr[SITE], wv[SITE]
        ts = float({a, b} in ({"A", "G"}, {"C", "T"}))
        cpg = float(wr[SITE - 1:SITE + 1] == "CG" or wr[SITE:SITE + 2] == "CG")
        site.append(_base(a) + _base(b) + [ts, cpg])
    site = np.column_stack([cls, np.array(site)])
    ctx = np.array([sum((_base(ch) for ch in wr[SITE - 10:SITE + 11] + wv[SITE - 10:SITE + 11]), [])
                    for wr, wv in zip(df.win_ref, df.win_var)])
    comp, _ = _onehot(df.position_comp)
    p = df.position.to_numpy(float)
    gene_sd = df.groupby("gene").position.transform(lambda s: s.std() if s.std() > 0 else 1.0).to_numpy(float)
    bins, _ = _onehot([f"{c}:{int(x // 100)}" for c, x in zip(df.position_comp, p)])
    posf = np.column_stack([comp, p / gene_sd, bins])
    kmers = ["".join(t) for t in itertools.product(BASES, repeat=3)]

    def comp3(s):
        c = collections.Counter(s[i:i + 3] for i in range(len(s) - 2))
        n = max(1, sum(c.values()))
        return [c[m] / n for m in kmers]
    k3 = np.array([comp3(wv) + list(np.subtract(comp3(wv), comp3(wr)) * 100) for wr, wv in zip(df.win_ref, df.win_var)])
    return {"S_class": cls, "S_site": site, "S_context": np.column_stack([site, ctx]), "S_position": posf,
            "S_position+site": np.column_stack([posf, site]), "S_kmer3": k3,
            "S_all": np.column_stack([site, ctx, posf])}


def evo2_features(df: pd.DataFrame, cache: Path, W: np.ndarray, b: np.ndarray) -> dict:
    import torch

    def load(sha):
        return torch.load(cache / f"{sha}.pt").float().numpy()
    F = collections.defaultdict(list)
    for r in df.itertuples():
        R, V = load(r.ref_sha), load(r.var_sha)
        mr, mv = R.mean(0), V.mean(0)
        F["E_var"].append(mv)                                   # regime A reference (raw_var)
        F["E_ref||var"].append(np.r_[mr, mv])
        F["P_var"].append(mv @ W.T + b)                         # after BioReason's projection
        F["E_ref"].append(mr)                                   # locus only: no variant anywhere
        F["E_upstream"].append(R[:SITE].mean(0))                # locus only, 5' of the site
        F["E_site_var"].append(V[SITE])                         # the variant base itself
        F["E_site_diff"].append(V[SITE] - R[SITE])
        for k in (16, 64, 256):
            F[f"E_down{k}_diff"].append(V[SITE:SITE + k].mean(0) - R[SITE:SITE + k].mean(0))
        F["E_down256_var"].append(V[SITE:SITE + 256].mean(0))
        F["E_distal_var"].append(V[SITE + 256:].mean(0))        # >=256 bp 3' of the site
        F["E_ref||down256_diff"].append(np.r_[mr, F["E_down256_diff"][-1]])
        F["E_scr_var"].append(load(r.scr_var_sha).mean(0))      # composition-preserving shuffle
    return {k: np.stack(v).astype(np.float32) for k, v in F.items()}


# ------------------------------------------------------------------------------------- predictors

def _fit_proba(Ftr, ytr, Fte):
    sc, clf = _lr(Ftr, ytr)
    return clf.classes_, clf.predict_proba(sc.transform(Fte))


def _par(fn, jobs):
    from joblib import Parallel, delayed
    n = int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count() or 1))
    return Parallel(n_jobs=n)(delayed(fn)(*j) for j in jobs)


def _majority(keys_tr, y_tr, keys_te, fallback):
    m = {}
    for k in sorted(set(keys_tr), key=str):
        m[k] = collections.Counter(y_tr[[kk == k for kk in keys_tr]]).most_common(1)[0][0]
    return [m.get(k, f) for k, f in zip(keys_te, fallback)]


def _candidates(tr, te, text, cell, y):
    by_cell, by_text = collections.defaultdict(set), collections.defaultdict(set)
    for i in tr:
        by_cell[cell[i]].add(y[i])
        by_text[text[i]].add(y[i])
    return [by_cell.get(cell[i]) or by_text.get(text[i]) or None for i in te]


def _decode(classes, proba, cands):
    out = []
    for p, c in zip(proba, cands):
        if c:
            p = np.where(np.isin(classes, list(c)), p, -1.0)
        out.append(classes[int(np.argmax(p))])
    return np.array(out, dtype=object)


def baselines(df, y, splits):
    text = df.text_group_id.to_numpy()
    tv = list(zip(text, df.v2))
    tvl = list(zip(text, df.vclass))
    rowc = {k: np.zeros(len(y)) for k in ("T", "TV", "TV+len")}
    for s in SEEDS:
        P = {k: np.empty(len(y), dtype=object) for k in rowc}
        for tr, te in splits[s]:
            g = collections.Counter(y[tr]).most_common(1)[0][0]
            t = _majority(list(text[tr]), y[tr], list(text[te]), [g] * len(te))
            c = _majority([tv[i] for i in tr], y[tr], [tv[i] for i in te], t)
            cl = _majority([tvl[i] for i in tr], y[tr], [tvl[i] for i in te], c)
            P["T"][te], P["TV"][te], P["TV+len"][te] = t, c, cl
        for k in rowc:
            rowc[k] += (P[k] == y) / len(SEEDS)
    return rowc


def probe_rowc(feats: dict, df, y, splits) -> dict:
    """{name: per-row seed-averaged correctness} for X and X|TV, every feature set."""
    text = df.text_group_id.to_numpy()
    cell = list(zip(text, df.v2))
    jobs, keys = [], []
    for name, F in feats.items():
        for s in SEEDS:
            for fi, (tr, te) in enumerate(splits[s]):
                jobs.append((F[tr], y[tr], F[te]))
                keys.append((name, s, fi))
    res = dict(zip(keys, _par(_fit_proba, jobs)))
    out = {}
    for name in feats:
        rc, rr = np.zeros(len(y)), np.zeros(len(y))
        for s in SEEDS:
            P, Q = np.empty(len(y), dtype=object), np.empty(len(y), dtype=object)
            for fi, (tr, te) in enumerate(splits[s]):
                cls, pr = res[(name, s, fi)]
                P[te] = _decode(cls, pr, [None] * len(te))
                Q[te] = _decode(cls, pr, _candidates(tr, te, text, cell, y))
            rc += (P == y) / len(SEEDS)
            rr += (Q == y) / len(SEEDS)
        out[name], out[name + "|TV"] = rc, rr
    return out


def null_within_cell(F, df, y, grp, n_perm=25):
    """Accuracy of X|TV when labels are permuted within (text, v2) cells."""
    text = df.text_group_id.to_numpy()
    cell = list(zip(text, df.v2))
    cells = collections.defaultdict(list)
    for i, c in enumerate(cell):
        cells[c].append(i)
    perms, jobs = [], []
    for k in range(n_perm):
        r = np.random.default_rng(1000 + k)
        ys = y.copy()
        for c in sorted(cells, key=str):
            ix = np.array(cells[c])
            ys[ix] = r.permutation(y[ix])
        sp = _folds(grp, 5, k)
        perms.append((ys, sp))
        jobs += [(F[tr], ys[tr], F[te]) for tr, te in sp]
    res, out, j = _par(_fit_proba, jobs), [], 0
    mixed = df.mixed_cell.to_numpy()
    for ys, sp in perms:
        Q = np.empty(len(y), dtype=object)
        for tr, te in sp:
            cls, pr = res[j]
            j += 1
            Q[te] = _decode(cls, pr, _candidates(tr, te, text, cell, ys))
        out.append(((Q == ys).mean(), (Q[mixed] == ys[mixed]).mean()))
    return np.array(out)


# ---------------------------------------------------------------------------------------- metrics

def _pair_boot(v, grp, n=2000, seed=0):
    g = sorted(set(grp))
    gi = [np.where(grp == x)[0] for x in g]
    r = np.random.default_rng(seed)
    m = [v[np.concatenate([gi[j] for j in r.integers(0, len(g), len(g))])].mean() for _ in range(n)]
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def summarize(rowc: dict, df, ref="TV") -> pd.DataFrame:
    grp = df.pair_id.to_numpy()
    minor, mixed = (df.kind == "minor").to_numpy(), df.mixed_cell.to_numpy()
    genes = sorted(df.gene.unique())
    out = []
    for name, v in rowc.items():
        d = v - rowc[ref]
        row = {"predictor": name, "acc": v.mean(), "ci95": _pair_boot(v, grp), "minority": v[minor].mean(),
               "mixed_cells": v[mixed].mean(), f"diff_vs_{ref}": d.mean(), "diff_ci95": _pair_boot(d, grp),
               f"diff_mixed_vs_{ref}": d[mixed].mean()}
        row.update({f"acc_{g}": v[(df.gene == g).to_numpy()].mean() for g in genes})
        out.append(row)
    return pd.DataFrame(out)


def label_ceilings(df) -> dict:
    """Upper bounds set by the labels themselves."""
    pair_major = df.groupby("pair_id").label.agg(lambda s: s.value_counts().index[0])
    multi = df.groupby("pair_id").text_group_id.transform("nunique") > 1
    cons = df.groupby("pair_id").label.transform("nunique") == 1
    tv_major = df.groupby(["text_group_id", "v2"]).label.transform(lambda s: s.value_counts().index[0])
    return {
        "dna_only_ceiling": float((df.label == df.pair_id.map(pair_major)).mean()),   # best text-blind DNA map
        "tv_in_sample": float((df.label == tv_major).mean()),
        "pairs_in_multiple_texts": int(df[multi].pair_id.nunique()),
        "of_which_label_constant": int(df[multi & cons].pair_id.nunique()),
        "rows_mixed_cells": int(df.mixed_cell.sum()), "rows_minority": int((df.kind == "minor").sum()),
    }


def bioreason_rowc(df) -> dict:
    out = {}
    for name, path, filt in (("BioReason greedy native direct", "results/repro_trials.parquet", {}),
                             ("BioReason sampled native direct", "results/exp_b_trials.parquet", {"arm": "direct"})):
        p = Path(path)
        if not p.exists():
            continue
        d = pd.read_parquet(p)
        d = d[d.condition == "wt"]
        if "interface" in d:
            d = d[d.interface == "native"]
        for k, v in filt.items():
            d = d[d[k] == v]
        if "model" in d:
            d = d[d.model == "bioreason-1.7b"]
        m = d.groupby("row_id").correct.mean()
        if len(m):
            out[name] = df.row_id.map(m).fillna(0).to_numpy(float)
    return out


# ------------------------------------------------------------------------------------------- main

def run(out: Path, cache: Path, n_perm: int) -> None:
    import torch
    df = cohort()
    y = df.label.to_numpy(dtype=object)
    grp = df.pair_id.to_numpy()
    splits = {s: _folds(grp, 5, s) for s in SEEDS}
    st = torch.load(config.path("ckpts") / "bioreason-1.7b" / "dna_projection.pt", map_location="cpu")
    feats = {**simple_features(df),
             **evo2_features(df, cache, st["weight"].float().numpy(), st["bias"].float().numpy())}
    print({k: v.shape for k, v in feats.items()}, flush=True)
    rowc = baselines(df, y, splits)
    rowc.update(probe_rowc(feats, df, y, splits))
    rowc.update(bioreason_rowc(df))
    tab = summarize(rowc, df)
    nulls = {}
    for name in ("E_var", "E_ref", "E_upstream", "E_site_diff", "E_down256_diff", "S_position", "S_context"):
        a = null_within_cell(feats[name], df, y, grp, n_perm)
        obs = tab.set_index("predictor").loc[name + "|TV"]
        nulls[name + "|TV"] = {"null_acc": [float(a[:, 0].mean()), float(a[:, 0].std())],
                               "null_mixed": [float(a[:, 1].mean()), float(a[:, 1].std())],
                               "p_acc": float((a[:, 0] >= obs.acc).mean()),
                               "p_mixed": float((a[:, 1] >= obs.mixed_cells).mean())}
        print(name, nulls[name + "|TV"], flush=True)
    out.mkdir(parents=True, exist_ok=True)
    tab.to_csv(out / "table.csv", index=False)
    pd.DataFrame({"row_id": df.row_id, "gene": df.gene, "text_group_id": df.text_group_id, "pair_id": df.pair_id,
                  "label": df.label, "v2": df.v2, "vclass": df.vclass, "position_comp": df.position_comp,
                  "position": df.position, "kind": df.kind, "mixed_cell": df.mixed_cell,
                  **{f"rowc:{k}": v for k, v in rowc.items()}}).to_parquet(out / "rows.parquet")
    res = {"ceilings": label_ceilings(df), "nulls": nulls, "n_perm": n_perm,
           "position_components": df.groupby("gene").position_comp.nunique().to_dict(),
           "table": json.loads(tab.to_json(orient="records"))}
    (out / "signal.json").write_text(json.dumps(res, indent=1, default=float))
    cols = ["predictor", "acc", "minority", "mixed_cells", "diff_vs_TV", "diff_mixed_vs_TV"] + \
           [c for c in tab.columns if c.startswith("acc_")]
    md = ["# Evo2 signal characterization (cohort, regime-A folds)\n", "## Label ceilings\n",
          "```\n" + json.dumps(res["ceilings"], indent=1) + "\n```\n", "## Predictors\n",
          tab[cols].round(3).to_markdown(index=False), "\n## Within-(text, class) permutation nulls for X|TV\n",
          pd.DataFrame(nulls).T.to_markdown(), "\n"]
    (out / "report.md").write_text("\n".join(md))
    print(tab[cols].round(3).to_string(index=False))
    print(f"-> {out / 'report.md'}")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="results/evo2_signal")
    ap.add_argument("--cache", default=None)
    ap.add_argument("--n-perm", type=int, default=25)
    a = ap.parse_args(argv)
    run(Path(a.out), Path(a.cache) if a.cache else config.path("evo2_cache"), a.n_perm)


if __name__ == "__main__":
    main()
