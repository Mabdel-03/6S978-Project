"""VEP manifest: roles, clusters, subsets and donors for both sources -> <datasets>/vep/_meta/.

Roles (pre-registered; asserted disjoint):
  indel  eval        the 873 rows of the source's test split (comparable with BioReason's reported 0.882)
         dev         HF-train rows of a seeded set of genes that appear in no eval row (>= 150 rows,
                     <= 5 per gene); all other rows of those genes are excluded
         train_pool  remaining HF-train rows, minus eval genes, minus rows within +-4 kb of any eval
                     variant on the same chromosome, minus exact eval windows -> no gene or locus shared
                     with eval, so "DNA as a gene identifier" cannot help on eval
  brca1  exon blocks = Findlay SGE experiments (13): eval 4, dev 1, train_pool 8 (seeded, disjoint)
Clusters (bootstrap; merged as text_group_id): gene for indels, 100-bp position block for BRCA1.
seen_gene: the gene occurs in the source's ORIGINAL train split (what BioReason was trained on); our own
SFT never sees eval genes.
harness_subset: stratified ~300 eval rows per source (label x geometry class), sample_weight = 1/p.
swap_donor_row_id (subset rows): opposite label, same geometry class, other gene (indel) / other exon
(BRCA1), drawn from eval rows.

    python -m dnaharness.data.vep.build
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from dnaharness import config
from dnaharness.data import conditions
from dnaharness.data.kegg import pair_key
from dnaharness.data.vep import sources as S

SEED = 20261122
LOCUS_BP = 4000
DEV_MIN_ROWS, DEV_PER_GENE = 150, 5
BRCA1_N_EVAL, BRCA1_N_DEV = 4, 1
SUBSET_PER_SOURCE = 300
SITE = conditions.PER_SIDE                      # first differing base in every 2,048-bp window


def meta_dir() -> Path:
    return config.path("datasets") / "vep" / "_meta"


def _sha(s: str) -> str:
    return hashlib.sha256(s.encode()).hexdigest()


def _windows(df: pd.DataFrame) -> pd.DataFrame:
    rw, vw = [], []
    for r, v in zip(df.ref_full, df.var_full):
        a, b = conditions.window(r, v)
        assert len(a) == len(b) == conditions.MAX_LEN_DNA and a[:SITE] == b[:SITE] and a[SITE] != b[SITE]
        rw.append(a)
        vw.append(b)
    return df.assign(ref_w=rw, var_w=vw, ref_sha=[_sha(x) for x in rw], var_sha=[_sha(x) for x in vw],
                     pair_id=[pair_key(a, b) for a, b in zip(rw, vw)])


def _indel_roles(d: pd.DataFrame, rng: np.random.Generator) -> pd.Series:
    role = pd.Series("excluded", index=d.index)
    ev = d.src_split == "test"
    role[ev] = "eval"
    eval_genes = set(d.loc[ev, "gene"])
    tr = d[~ev]
    cand = sorted(set(tr.gene) - eval_genes)
    rng.shuffle(cand)
    dev_genes, n = [], 0
    for g in cand:
        dev_genes.append(g)
        n += min(DEV_PER_GENE, int((tr.gene == g).sum()))
        if n >= DEV_MIN_ROWS:
            break
    for g in dev_genes:
        idx = tr.index[tr.gene == g]
        role[rng.permutation(idx)[:DEV_PER_GENE]] = "dev"
    # locus exclusion: any train row within +-LOCUS_BP of an eval variant on the same chromosome
    near = pd.Series(False, index=tr.index)
    epos = d.loc[ev].groupby("chrom")["pos"].apply(lambda s: np.sort(s.to_numpy()))
    for c, t in tr.groupby("chrom"):
        if c in epos.index:
            e = epos[c]
            j = np.searchsorted(e, t.pos.to_numpy())
            lo = np.abs(t.pos.to_numpy() - e[np.clip(j - 1, 0, len(e) - 1)])
            hi = np.abs(e[np.clip(j, 0, len(e) - 1)] - t.pos.to_numpy())
            near[t.index] = np.minimum(lo, hi) <= LOCUS_BP
    eval_pairs = set(d.loc[ev, "pair_id"])
    ok = (~tr.gene.isin(eval_genes) & ~tr.gene.isin(dev_genes) & ~near & ~tr.pair_id.isin(eval_pairs))
    role[ok[ok].index] = "train_pool"
    return role


def _brca1_roles(d: pd.DataFrame, rng: np.random.Generator) -> pd.Series:
    exps = sorted(d.experiment.unique(), key=lambda x: int(x.lstrip("X")))
    perm = list(rng.permutation(exps))
    ev, dv = set(perm[:BRCA1_N_EVAL]), set(perm[BRCA1_N_EVAL:BRCA1_N_EVAL + BRCA1_N_DEV])
    return d.experiment.map(lambda e: "eval" if e in ev else "dev" if e in dv else "train_pool")


def _subset(d: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """Stratified harness subset of eval rows: equal allocation over (label, geom_class) strata, capped
    by stratum size; sample_weight = stratum size / sampled -> unbiased weighted estimates."""
    d = d.assign(harness_subset=False, sample_weight=np.nan)
    for src, e in d[d.role == "eval"].groupby("source"):
        strata = {k: v.index.to_numpy() for k, v in e.groupby(["label", "geom_class"])}
        alloc = {k: 0 for k in strata}
        left = SUBSET_PER_SOURCE
        while left > 0 and any(alloc[k] < len(v) for k, v in strata.items()):
            for k, v in sorted(strata.items()):
                if left and alloc[k] < len(v):
                    alloc[k] += 1
                    left -= 1
        for k, v in strata.items():
            pick = rng.permutation(v)[:alloc[k]]
            d.loc[pick, "harness_subset"] = True
            d.loc[pick, "sample_weight"] = len(v) / max(1, alloc[k])
    return d


def _donors(d: pd.DataFrame, rng: np.random.Generator) -> pd.Series:
    donor = pd.Series(None, index=d.index, dtype=object)
    ev = d[d.role == "eval"]
    group_key = np.where(ev.source == "brca1", ev.experiment.fillna(""), ev.gene.fillna(""))
    ev = ev.assign(_grp=group_key)
    for i, r in d[d.harness_subset].iterrows():
        c = ev[(ev.source == r.source) & (ev.geom_class == r.geom_class) & (ev.label != r.label)
               & (ev._grp != (r.experiment if r.source == "brca1" else r.gene))]
        if len(c):
            donor[i] = c.row_id.iloc[int(rng.integers(len(c)))]
    return donor


def build(out_dir: Path | None = None) -> dict:
    out = Path(out_dir or meta_dir())
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    ind = _windows(S.load_indel())
    br = _windows(S.load_brca1())
    ind["role"] = _indel_roles(ind, rng)
    br["role"] = _brca1_roles(br, rng)
    hf_train_genes = set(ind.loc[ind.src_split == "train", "gene"])
    ind["seen_gene"] = ind.gene.isin(hf_train_genes)
    br["seen_gene"] = np.nan
    ind["cluster"] = ind.gene
    br["cluster"] = "pos" + (br.pos // 100).astype(str)
    d = pd.concat([ind, br], ignore_index=True)
    maj = d.groupby(["source", "cluster"]).label.agg(lambda s: s.value_counts().index[0])
    d["is_minority_label"] = [lab != maj[(s, c)] for s, c, lab in zip(d.source, d.cluster, d.label)]
    d = _subset(d, rng)
    d["swap_donor_row_id"] = _donors(d, rng)

    # ---- invariants
    e, t, v = (d[(d.source == "indel") & (d.role == r)] for r in ("eval", "train_pool", "dev"))
    assert len(e) == 873, len(e)
    assert not (set(e.gene) & set(t.gene)) and not (set(e.gene) & set(v.gene)) and not (set(v.gene) & set(t.gene))
    assert not (set(e.pair_id) & set(t.pair_id))
    be, bt, bv = (d[(d.source == "brca1") & (d.role == r)] for r in ("eval", "train_pool", "dev"))
    assert len(be) + len(bt) + len(bv) == 3893
    assert not (set(be.experiment) & set(bt.experiment)) and not (set(be.experiment) & set(bv.experiment))

    windows = d[["row_id", "ref_w", "var_w"]]
    man = d.drop(columns=["ref_full", "var_full", "ref_w", "var_w"])
    man.to_parquet(out / "manifest.parquet", index=False)
    windows.to_parquet(out / "windows.parquet", index=False)
    summary = {
        "seed": SEED, "sources": S.sources(),
        "counts": {f"{s}/{r}": int(n) for (s, r), n in d.groupby(["source", "role"]).size().items()},
        "label_rate_pathogenic": {f"{s}/{r}": round(float(x), 3) for (s, r), x in
                                  d.groupby(["source", "role"]).label.apply(lambda z: (z == "pathogenic").mean()).items()},
        "brca1_experiments": {r: sorted(g.experiment.unique().tolist()) for r, g in br.groupby("role")},
        "indel_eval_seen_gene_rate": round(float(e.seen_gene.mean()), 3),
        "harness_subset": {s: int(g.harness_subset.sum()) for s, g in d.groupby("source")},
        "swap_donors_found": int(d.swap_donor_row_id.notna().sum()),
        "manifest_sha256": hashlib.sha256((out / "manifest.parquet").read_bytes()).hexdigest(),
    }
    (out / "build.json").write_text(json.dumps(summary, indent=1))
    return summary


def load_manifest() -> pd.DataFrame:
    return pd.read_parquet(meta_dir() / "manifest.parquet")


def load_windows() -> pd.DataFrame:
    return pd.read_parquet(meta_dir() / "windows.parquet")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    s = build(Path(a.out) if a.out else None)
    print(json.dumps({k: v for k, v in s.items() if k != "sources"}, indent=1))


if __name__ == "__main__":
    main()
