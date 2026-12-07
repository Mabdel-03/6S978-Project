"""Input-only biological grouping of source families into connected components (spec 8.1).

Nodes: two-motif families and the 19 three-motif families (null mutants belong to their parent family).
Edges (each recorded with its type):
  region        shared source parent region (`region=` in source metadata)
  feature       overlapping 1 kb source feature intervals (same build/chromosome)
  exact         any identical insert across families, any state (pair states, triple states, null mutants)
  revcomp       any reverse-complement-identical insert (leakage grouping only; no assay-label invariance claim)
  homology      near-homology between WT inserts: local alignment (BLASTN-like scores 2/-3/-5/-2, both
                orientations) with identity >= I and coverage of the shorter insert >= C, frozen I=C=0.90
  kmer40        a shared non-low-complexity exact 40-mer (either orientation) between any family sequences
Connected components are the split and bootstrap unit. No outcome is read here.

The near-homology search needs Biopython (env bm-brp); the frozen edge list is written once and reused.
"""
from __future__ import annotations

import itertools
import math
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import pandas as pd

COMP = str.maketrans("ACGT", "TGCA")
ALIGN = dict(match_score=2, mismatch_score=-3, open_gap_score=-5, extend_gap_score=-2)
PREFILTER_SCORE = 60          # random 160 bp pairs score ~20-30 under ALIGN; 80/80 needs >~120


def revcomp(s: str) -> str:
    return s.translate(COMP)[::-1]


class UnionFind:
    def __init__(self, items: Iterable[str]):
        self.p = {x: x for x in items}

    def find(self, x: str) -> str:
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a: str, b: str) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            if ra < rb:
                self.p[rb] = ra
            else:
                self.p[ra] = rb


def _interval(s: Optional[str]) -> Optional[Tuple[str, int, int]]:
    if not s or ":" not in s:
        return None
    chrom, rng = s.split(":", 1)
    a, b = rng.split("-")
    return chrom, int(a), int(b)


# ----------------------------------------------------------------------------------------- node table

def family_nodes(families: pd.DataFrame, triples: pd.DataFrame, constructs: pd.DataFrame) -> pd.DataFrame:
    """One row per grouping node: family_id, kind, region, features, wt, seqs (all distinct inserts)."""
    seqs_by_fam: Dict[str, set] = defaultdict(set)
    for r in constructs.itertuples():
        if r.family_id is not None and isinstance(r.family_id, str):
            seqs_by_fam[r.family_id].add(r.insert_dna)
    rows = []
    for r in families.itertuples():
        rows.append({"family_id": r.family_id, "kind": "pair", "region": r.region, "features": r.features,
                     "wt": r.insert_00, "seqs": sorted(seqs_by_fam[r.family_id])})
    for r in triples.itertuples():
        rows.append({"family_id": r.family_id, "kind": "triple", "region": r.region, "features": r.features,
                     "wt": r.insert_000, "seqs": sorted(seqs_by_fam[r.family_id])})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------------------- edges

def metadata_edges(nodes: pd.DataFrame) -> List[Tuple[str, str, str]]:
    edges = []
    by_region = defaultdict(list)
    for r in nodes.itertuples():
        if r.region:
            by_region[r.region].append(r.family_id)
    for fams in by_region.values():
        for a, b in itertools.combinations(sorted(fams), 2):
            edges.append((a, b, "region"))
    by_chrom = defaultdict(list)
    for r in nodes.itertuples():
        iv = _interval(r.features)
        if iv:
            by_chrom[iv[0]].append((iv[1], iv[2], r.family_id))
    for ivs in by_chrom.values():
        ivs.sort()
        active: List[Tuple[int, int, str]] = []
        for s, e, f in ivs:
            active = [x for x in active if x[1] > s]
            for _, _, g in active:
                edges.append((min(f, g), max(f, g), "feature"))
            active.append((s, e, f))
    return edges


def sequence_edges(nodes: pd.DataFrame) -> List[Tuple[str, str, str]]:
    edges = []
    owner: Dict[str, set] = defaultdict(set)
    for r in nodes.itertuples():
        for s in r.seqs:
            owner[s].add(r.family_id)
    for fams in owner.values():
        for a, b in itertools.combinations(sorted(fams), 2):
            edges.append((a, b, "exact"))
    for s, fams in owner.items():
        rc = revcomp(s)
        if rc in owner and rc != s:
            for a in fams:
                for b in owner[rc]:
                    if a != b:
                        edges.append((min(a, b), max(a, b), "revcomp"))
    return edges


def low_complexity(k: str, min_entropy_bits: float = 3.0) -> bool:
    """Dinucleotide-entropy filter for shared k-mers (max 4 bits). Homopolymer/dinucleotide repeats < 3 bits."""
    c = Counter(k[i:i + 2] for i in range(len(k) - 1))
    n = sum(c.values())
    h = -sum(v / n * math.log2(v / n) for v in c.values())
    return h < min_entropy_bits


def kmer_edges(nodes: pd.DataFrame, k: int = 40) -> List[Tuple[str, str, str]]:
    owner: Dict[str, set] = defaultdict(set)
    for r in nodes.itertuples():
        for s in r.seqs:
            for i in range(len(s) - k + 1):
                km = s[i:i + k]
                rc = revcomp(km)
                owner[min(km, rc)].add(r.family_id)
    edges = set()
    for km, fams in owner.items():
        if len(fams) > 1 and not low_complexity(km):
            for a, b in itertools.combinations(sorted(fams), 2):
                edges.add((a, b, "kmer40"))
    return sorted(edges)


def _align_chunk(args) -> List[Tuple[int, int, str, float, float, float]]:
    """Score-only prefilter, then full local alignment for candidate pairs (both orientations)."""
    from Bio import Align
    seqs, pairs = args
    al = Align.PairwiseAligner(mode="local", **ALIGN)
    rcs = [revcomp(s) for s in seqs]
    out = []
    for i, j in pairs:
        for orient, b in (("+", seqs[j]), ("-", rcs[j])):
            sc = al.score(seqs[i], b)
            if sc < PREFILTER_SCORE:
                continue
            aln = al.align(seqs[i], b)[0]
            ident, cols, cov = _identity_coverage(aln, len(seqs[i]), len(b))
            out.append((i, j, orient, float(sc), ident, cov))
    return out


def _identity_coverage(aln, la: int, lb: int) -> Tuple[float, int, float]:
    coords = aln.aligned  # ((a_blocks), (b_blocks))
    matches = 0
    a_cov = sum(e - s for s, e in coords[0])
    b_cov = sum(e - s for s, e in coords[1])
    for (sa, ea), (sb, eb) in zip(coords[0], coords[1]):
        seg_a, seg_b = aln.target[sa:ea], aln.query[sb:eb]
        matches += sum(1 for x, y in zip(seg_a, seg_b) if x == y)
    a_span = coords[0][-1][1] - coords[0][0][0]
    b_span = coords[1][-1][1] - coords[1][0][0]
    cols = max(a_span, b_span)  # alignment columns incl. gaps
    ident = matches / cols if cols else 0.0
    cov = min(a_span, b_span) / min(la, lb)
    return ident, cols, cov


def homology_pairs(nodes: pd.DataFrame, workers: int = 16, chunk: int = 20000) -> pd.DataFrame:
    """All WT-vs-WT candidate alignments passing the score prefilter (both orientations)."""
    wt = nodes[["family_id", "wt"]].dropna().reset_index(drop=True)
    seqs = wt["wt"].tolist()
    n = len(seqs)
    all_pairs = [(i, j) for i in range(n) for j in range(i + 1, n) if seqs[i] != seqs[j]]
    jobs = [(seqs, all_pairs[s:s + chunk]) for s in range(0, len(all_pairs), chunk)]
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for res in ex.map(_align_chunk, jobs):
            rows.extend(res)
    df = pd.DataFrame(rows, columns=["i", "j", "orientation", "score", "identity", "coverage"])
    df["family_a"] = df["i"].map(wt["family_id"])
    df["family_b"] = df["j"].map(wt["family_id"])
    return df.drop(columns=["i", "j"])


def homology_edges(hom: pd.DataFrame, identity: float, coverage: float) -> List[Tuple[str, str, str]]:
    keep = hom[(hom["identity"] >= identity) & (hom["coverage"] >= coverage)]
    return sorted({(min(a, b), max(a, b), "homology") for a, b in zip(keep["family_a"], keep["family_b"])})


# ----------------------------------------------------------------------------------------- components

def components(node_ids: Sequence[str], edges: Iterable[Tuple[str, str, str]]) -> Dict[str, str]:
    uf = UnionFind(node_ids)
    for a, b, _ in edges:
        uf.union(a, b)
    roots = {x: uf.find(x) for x in node_ids}
    # stable, secret-free component ids
    import hashlib
    members = defaultdict(list)
    for x, r in roots.items():
        members[r].append(x)
    cid = {}
    for r, ms in members.items():
        h = hashlib.sha256("|".join(sorted(ms)).encode()).hexdigest()[:10]
        for x in ms:
            cid[x] = f"g_{h}"
    return cid


def component_stats(cid: Dict[str, str]) -> dict:
    sizes = Counter(cid.values())
    return {"n_nodes": len(cid), "n_components": len(sizes), "largest": max(sizes.values()),
            "size_histogram": dict(sorted(Counter(sizes.values()).items()))}


def build_groups(nodes: pd.DataFrame, hom: pd.DataFrame, identity: float = 0.90, coverage: float = 0.90,
                 use_kmer40: bool = True) -> Tuple[Dict[str, str], pd.DataFrame, dict]:
    """Final grouping. Returns (family_id -> component_id, edge table, report)."""
    meta = metadata_edges(nodes)
    seq = sequence_edges(nodes)
    km = kmer_edges(nodes) if use_kmer40 else []
    homo = homology_edges(hom, identity, coverage)
    ids = nodes["family_id"].tolist()
    report = {"edges_by_type": dict(Counter(t for _, _, t in meta + seq + km + homo))}
    base = components(ids, meta + seq)
    report["components_metadata_exact_rc"] = component_stats(base)
    audit = {}
    for lvl in (0.80, 0.90, 0.95):
        c = components(ids, meta + seq + km + homology_edges(hom, lvl, lvl))
        audit[f"{int(lvl * 100)}/{int(lvl * 100)}"] = component_stats(c)
    report["near_homology_audit"] = audit
    final = components(ids, meta + seq + km + homo)
    report["final"] = component_stats(final)
    report["rule"] = {"identity": identity, "coverage": coverage, "kmer40": use_kmer40, "align": ALIGN,
                      "prefilter_score": PREFILTER_SCORE}
    edges = pd.DataFrame(meta + seq + km + homo, columns=["family_a", "family_b", "edge_type"]).drop_duplicates()
    return final, edges, report
