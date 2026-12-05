"""Stage 1 of bm-mutcomp: ProteinGym -> five corpora of matched-depth variant comparisons.

    python -m dnaharness.bm.families.mutcomp.build groups   # wild-type homology groups (bm-brp: Biopython)
    python -m dnaharness.bm.families.mutcomp.build build    # split, corpora, embedding jobs

### The split: by protein family, not by assay

Two assays on homologous proteins measure overlapping biology -- the four GFP orthologs, the two SPG1
scans -- so assays are grouped by their WILD-TYPE sequence: local alignment (BLOSUM62, Biopython's C
aligner) links two wild types at >= 30% identity over >= 50% of the shorter one, and groups are the
connected components. Whole groups go to train or eval. That is the standard identity criterion, applied
to the 69 multi-mutant assays' wild types; it is affordable here because there are 69, not 64,000.

The held-out composition depth (k >= 3) exists in only nine assays, so the seeded group draw is required
to put at least `MIN_DEEP_EVAL_GROUPS` of the deep-capable groups in eval, by advancing the seed until it
does. The procedure, not a hand-picked list, is what is recorded.

### What a pair is, and the shortcuts it closes

  * both variants carry the SAME number of substitutions k -- otherwise "fewer mutations is fitter"
    answers most pairs without reading anything;
  * both come from the same assay, so they share a wild type and a scale;
  * their scores differ by >= `MARGIN_SD` assay SDs, so the label is not measurement noise;
  * every constituent single mutant is measured in the same assay ("decomposable"), so the composition
    is well defined from in-distribution pieces;
  * each variant is used in at most `MAX_USES` pairs, and pairs are spread evenly over assays, so one
    large scan (SPG1 Olson: 536k doubles) cannot dominate a split.
"""
from __future__ import annotations

import argparse
import glob
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Set, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from dnaharness.bm.families.mutcomp import common as G     # noqa: E402


def load_ref():
    import pandas as pd
    r = pd.read_csv(G.REF)
    return r[r.includes_multiple_mutants].set_index("DMS_id")


def load_dms(ids: Set[str]):
    import pandas as pd
    fs = sorted(glob.glob(str(G.PG / "*.parquet")))
    df = pd.concat([pd.read_parquet(f) for f in fs])
    df = df[df.DMS_id.isin(ids)].copy()
    df["k"] = df.mutant.str.count(":") + 1
    return df


# ------------------------------------------------------------------------------------------- groups
def cmd_groups(a):
    """Wild-type homology groups by local alignment. Needs Biopython (R/envs/bm-brp)."""
    from Bio.Align import PairwiseAligner, substitution_matrices
    ref = load_ref()
    al = PairwiseAligner(mode="local", substitution_matrix=substitution_matrices.load("BLOSUM62"),
                         open_gap_score=-11, extend_gap_score=-1)
    ids = sorted(ref.index)
    seqs = {i: ref.loc[i, "target_seq"] for i in ids}
    parent = {i: i for i in ids}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    import random as _random
    import statistics
    rng = _random.Random(G.SEED)
    links, near = [], []
    for i, x in enumerate(ids):
        for y in ids[i + 1:]:
            sx, sy = seqs[x], seqs[y]
            if sx == sy:
                ident, cov, z = 1.0, 1.0, float("inf")
            else:
                aln = al.align(sx, sy)[0]
                c = aln.counts()
                aligned = c.identities + c.mismatches
                ident = c.identities / max(aligned, 1)
                cov = aligned / min(len(sx), len(sy))
                # significance: the same alignment against residue-shuffled copies of the longer sequence.
                # Without it, 40-72-residue Tsuboyama domains linked to everything: a ~25-residue random
                # local alignment reaches 30% identity and "covers" half a short domain, and 64 of the 69
                # assays collapsed into one group.
                lo, sh = (sx, sy) if len(sx) >= len(sy) else (sy, sx)
                null = []
                for _ in range(G.NULL_SHUFFLES):
                    t = list(lo)
                    rng.shuffle(t)
                    null.append(al.score("".join(t), sh))
                mu, sd = statistics.mean(null), (statistics.pstdev(null) or 1.0)
                z = (aln.score - mu) / sd
            if ident >= G.IDENTITY_MIN and cov >= G.COVERAGE_MIN and z >= G.Z_MIN:
                links.append((x, y, round(ident, 3), round(cov, 3), round(min(z, 999.0), 1)))
                parent[find(x)] = find(y)
            elif ident >= G.IDENTITY_MIN and cov >= G.COVERAGE_MIN:
                near.append((x, y, round(ident, 3), round(cov, 3), round(z, 1)))
    groups = {i: find(i) for i in ids}
    G.V1.mkdir(parents=True, exist_ok=True)
    json.dump({"groups": groups, "links": links, "rejected_as_insignificant": near,
               "identity_min": G.IDENTITY_MIN, "coverage_min": G.COVERAGE_MIN, "z_min": G.Z_MIN,
               "null_shuffles": G.NULL_SHUFFLES}, open(G.V1 / "groups.json", "w"), indent=1)
    sizes = Counter(groups.values())
    print(f"[groups] {len(ids)} multi-mutant assays -> {len(sizes)} groups; {len(links)} significant links, "
          f"{len(near)} identity/coverage passes rejected as insignificant (z < {G.Z_MIN})")
    for g, n in sizes.most_common(8):
        print(f"   {n} x {sorted(i for i in ids if groups[i] == g)}")


# ------------------------------------------------------------------------------------------- build
def _h(seed: int, s: str) -> float:
    import hashlib
    return int(hashlib.sha256(f"{seed}|{s}".encode()).hexdigest()[:12], 16) / float(16 ** 12)


def assay_split(groups: Dict[str, str], deep_capable: Set[str]) -> Tuple[Set[str], Set[str], int]:
    gids = sorted(set(groups.values()))
    deep_groups = {groups[a] for a in deep_capable}
    for off in range(1000):
        ev = {g for g in gids if _h(G.SEED + off, g) < G.EVAL_FRACTION}
        if getattr(G, "DEEP_ALL_EVAL", False):
            ev = ev | deep_groups
            eval_assays = {a for a, g in groups.items() if g in ev}
            return set(groups) - eval_assays, eval_assays, off
        if len(ev & deep_groups) >= G.MIN_DEEP_EVAL_GROUPS and len(deep_groups - ev) >= 1:
            eval_assays = {a for a, g in groups.items() if g in ev}
            return set(groups) - eval_assays, eval_assays, off
    raise RuntimeError("no seed offset satisfies the deep-eval constraint")


def sample_pairs(g, ks, n_pairs: int, rng: random.Random) -> List[Tuple[int, int]]:
    """Pairs (row_a, row_b) of the SAME k with a score margin, each row used <= MAX_USES times."""
    sd = float(g.DMS_score.std()) or 1.0
    out: List[Tuple[int, int]] = []
    uses: Counter = Counter()
    seen: Set[frozenset] = set()     # a pair drawn twice across rounds would yield two tasks with one id
    by_k = {k: list(g.index[g.k == k]) for k in ks}
    by_k = {k: v for k, v in by_k.items() if len(v) >= 2}
    if not by_k:
        return out
    per_k = max(1, n_pairs // len(by_k))
    score = g.DMS_score.to_dict()
    for k, rows in sorted(by_k.items()):
        rows = rows[:]
        got = 0
        for _round in range(G.MAX_USES):
            rng.shuffle(rows)
            for i in range(0, len(rows) - 1, 2):
                a, b = rows[i], rows[i + 1]
                if uses[a] >= G.MAX_USES or uses[b] >= G.MAX_USES:
                    continue
                if abs(score[a] - score[b]) < G.MARGIN_SD * sd:
                    continue
                if frozenset((a, b)) in seen:
                    continue
                seen.add(frozenset((a, b)))
                out.append((a, b))
                uses[a] += 1
                uses[b] += 1
                got += 1
                if got >= per_k:
                    break
            if got >= per_k:
                break
    return out


def cmd_build(a):
    import pandas as pd
    ref = load_ref()
    grp = json.load(open(G.V1 / "groups.json"))["groups"]
    df = load_dms(set(grp))
    df = df[df.target_seq.str.len() <= G.MAX_LEN]
    singles_by_assay = {d: set(g.mutant[g.k == 1]) for d, g in df.groupby("DMS_id")}
    df["decomposable"] = [k == 1 or all(x in singles_by_assay.get(d, ()) for x in m.split(":"))
                          for d, m, k in zip(df.DMS_id, df.mutant, df.k)]
    df = df[df.decomposable].reset_index(drop=True)
    stats = df.groupby("DMS_id").DMS_score.agg(["mean", "std"])
    df["z"] = (df.DMS_score - df.DMS_id.map(stats["mean"])) / df.DMS_id.map(stats["std"]).replace(0, 1)
    zsingle = {(d, m): z for d, m, z, k in zip(df.DMS_id, df.mutant, df.z, df.k) if k == 1}
    deep_ok = {d for d, g in df.groupby("DMS_id")
               if ((g.k >= G.K_DEEP[0]) & (g.k <= G.K_DEEP[1])).sum() >= 300}
    train_a, eval_a, off = assay_split({d: grp[d] for d in df.DMS_id.unique()}, deep_ok)
    print(f"[build] {df.DMS_id.nunique()} assays with decomposable variants (wild type <= {G.MAX_LEN} aa); "
          f"{len(train_a)} train / {len(eval_a)} eval assays (seed offset {off}); "
          f"deep-capable in eval: {sorted(eval_a & deep_ok)}")

    plan = {"train-singles": (train_a, (1,)), "train-k2": (train_a, (2,)),
            "singles": (eval_a, (1,)), "k2": (eval_a, (2,)),
            "deep": (eval_a & deep_ok, tuple(range(G.K_DEEP[0], G.K_DEEP[1] + 1)))}
    rng = random.Random(G.SEED)
    G.V1.mkdir(parents=True, exist_ok=True)
    seqs: Dict[str, str] = {}
    meta = {"train_assays": sorted(train_a), "eval_assays": sorted(eval_a), "deep_assays": sorted(eval_a & deep_ok),
            "seed_offset": off, "splits": {}}
    for name in G.SPLITS:
        assays, ks = plan[name]
        assays = sorted(assays)
        quota = max(1, G.MAX_ITEMS[name] // max(1, len(assays)))
        items = []
        for d in assays:
            g = df[df.DMS_id == d]
            for ia, ib in sample_pairs(g, ks, quota, rng):
                ra, rb = df.loc[ia], df.loc[ib]
                parts_a, parts_b = ra.mutant.split(":"), rb.mutant.split(":")
                add_a = sum(zsingle[(d, x)] for x in parts_a)
                add_b = sum(zsingle[(d, x)] for x in parts_b)
                items.append({"split": name, "DMS_id": d, "k": int(ra.k), "a": ra.mutant, "b": rb.mutant,
                              "z_a": float(ra.z), "z_b": float(rb.z), "parts_a": parts_a, "parts_b": parts_b,
                              "additive_a": add_a, "additive_b": add_b,
                              "winner": "a" if ra.z > rb.z else "b",
                              "additive_winner": "a" if add_a > add_b else "b",
                              "coarse": ref.loc[d, "coarse_selection_type"]})
                seqs[f"{d}|{ra.mutant}"] = ra.mutated_sequence
                seqs[f"{d}|{rb.mutant}"] = rb.mutated_sequence
                for x in parts_a + parts_b:
                    if (d, x) in zsingle:
                        seqs.setdefault(f"{d}|{x}", None)
                seqs[f"{d}|WT"] = ra.target_seq
        rng.shuffle(items)
        items = items[:G.MAX_ITEMS[name]]
        with open(G.V1 / f"{name}.items.jsonl", "w") as fh:
            for it in items:
                fh.write(json.dumps(it) + "\n")
        add_acc = sum(it["additive_winner"] == it["winner"] for it in items) / max(1, len(items))
        meta["splits"][name] = {"n_items": len(items), "n_assays": len({it["DMS_id"] for it in items}),
                                "k": dict(Counter(it["k"] for it in items)), "additive_oracle": add_acc}
        print(f"[build] {name:<14} {len(items):>6} pairs over {meta['splits'][name]['n_assays']:>3} assays; "
              f"k {dict(sorted(Counter(it['k'] for it in items).items()))}; additive oracle {add_acc:.3f}")
    # singles of train assays for the single-effect extractor (<= 1500 per assay)
    for d in sorted(train_a):
        s = df[(df.DMS_id == d) & (df.k == 1)]
        for m, sq in zip(s.mutant[:1500], s.mutated_sequence[:1500]):
            seqs[f"{d}|{m}"] = sq
        seqs[f"{d}|WT"] = s.target_seq.iloc[0] if len(s) else seqs.get(f"{d}|WT")
    lut = {(d, m): sq for d, m, sq in zip(df.DMS_id, df.mutant, df.mutated_sequence)}
    for key in list(seqs):
        if seqs[key] is None:
            d, m = key.split("|", 1)
            seqs[key] = lut[(d, m)]
    with open(G.V1 / "esm3_jobs.jsonl", "w") as fh:
        for k, s in sorted(seqs.items()):
            if s:
                fh.write(json.dumps({"key": k, "sequence": s}) + "\n")
    df[["DMS_id", "mutant", "k", "z", "DMS_score"]].to_parquet(G.V1 / "variants.parquet")
    meta["n_embedding_jobs"] = len(seqs)
    json.dump(meta, open(G.V1 / "split.json", "w"), indent=1)
    print(f"[build] {len(seqs)} sequences to embed -> {G.V1 / 'esm3_jobs.jsonl'}")


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("groups")
    sub.add_parser("build")
    a = ap.parse_args(argv)
    {"groups": cmd_groups, "build": cmd_build}[a.cmd](a)


if __name__ == "__main__":
    main()
