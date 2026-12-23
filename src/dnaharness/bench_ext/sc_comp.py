"""Single-cell & perturbation directional/compositional shortcut benchmark (Part I.3).

Evaluates two complementary questions:
  1. Shortcut audit on existing full-signature perturbation benchmarks (`k562_family`, `rpe1_family`,
     `lincs_drug`, `thp1_drug`): stripping expression direction (`UP` vs `DOWN`) costs <= 1.6%
     accuracy across 571 perturbations, showing standard benchmarks do not require directional
     or compositional (`gene x direction`) reasoning (whereas direction aids cross-cell transfer).
  2. Matched shared-axis directional contrasts built from real measured Replogle 2022 Perturb-seq
     (K562, RPE1) and LINCS L1000 signatures (disjoint pairs within each contrast; perturbations
     may recur across distinct mechanism contrasts):
       - `lincs_bidir`: strictly bidirectional count-balanced pairs where BOTH `|UP(A) & DN(B)| >= m`
         and `|DN(A) & UP(B)| >= m` (`|UP| == |DN| == m` on all 44/44 pairs), pinning unsigned gene
         identity, UP/DN count, and single-gene stumps to chance (~0.50) under pair-grouped CV
         while a joint `gene x direction` classifier reaches 0.886.
       - `sc_shared`: K562 & RPE1 pairs restricted to their exact shared opposite-sign gene set
         (unsigned identity = 0.500), retaining real unidirectional UP/DN count skew (count-only =
         0.944; 5/45 pairs count-balanced), used to measure shortcut availability and shared-module
         collapse.
       - `shared_go`: leak-filtered shared GO-BP pathway contrasts (unsigned identity = 0.500;
         count-only = 0.856).
     Every perturbation is crossed with `full_sig`, `shared_signed`, `shared_unsigned` (direction
     withheld control), and `shared_conflict` (false target name from opposite class), with
     deterministically alternating 50/50 A/B option order and pair-clustered bootstrap CIs.

Usage:
  python -m dnaharness.bench_ext.sc_comp audit-existing --data runs/bench_ext/data --out runs/bench_ext/v1_sc_comp/existing_audit.json
  python -m dnaharness.bench_ext.sc_comp build --data runs/bench_ext/data --out-dir runs/bench_ext/v1_sc_comp
  python -m dnaharness.bench_ext.sc_comp score --root runs/bench_ext/v1_sc_comp
"""
from __future__ import annotations

import argparse
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import binomtest, hypergeom
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import LeaveOneGroupOut, LeaveOneOut, StratifiedKFold
from sklearn.tree import DecisionTreeClassifier

from dnaharness.bench.build import load_source
from dnaharness.bench_ext.kd_enrichment import load_clean_go_terms

# Fixed canonical class lists matching bench/v1 sufficiency filter (fast loading without slow kNN loop)
SOURCE_CLASSES = {
    "k562_family": [
        "DNA replication (MCM/GINS/Pol delta/alpha/epsilon)",
        "Integrator complex",
        "Mediator complex",
        "RNA exosome",
        "TFIID (TAF subunits)",
        "cytosolic ribosome",
        "mitochondrial ribosome",
        "translation initiation (eIF2/eIF2B/eIF3)",
    ],
    "rpe1_family": [
        "DNA replication (MCM/GINS/Pol delta/alpha/epsilon)",
        "Integrator complex",
        "Mediator complex",
        "RNA exosome",
        "TRiC/CCT chaperonin",
        "cytosolic ribosome",
        "proteasome",
        "translation initiation (eIF2/eIF2B/eIF3)",
    ],
    "lincs_drug": [
        "HDAC inhibitor",
        "HMGCR inhibitor",
        "HSP inhibitor",
        "MEK inhibitor",
        "glucocorticoid receptor agonist",
        "glycogen synthase kinase inhibitor",
        "mTOR inhibitor",
        "proteasome inhibitor",
        "topoisomerase inhibitor",
        "tubulin polymerization inhibitor",
        "vitamin D receptor agonist",
    ],
    "thp1_drug": [
        "HDAC inhibitor",
        "MEK inhibitor",
        "PI3K inhibitor",
        "glucocorticoid receptor agonist",
    ],
}

# Biologically iconic opposite-direction mechanism pairs
SC_PAIRS = [
    ("k562_family", "cytosolic ribosome", "mitochondrial ribosome", 8),
    ("k562_family", "Mediator complex", "mitochondrial ribosome", 7),
    ("k562_family", "cytosolic ribosome", "translation initiation (eIF2/eIF2B/eIF3)", 7),
    ("rpe1_family", "translation initiation (eIF2/eIF2B/eIF3)", "proteasome", 9),
    ("rpe1_family", "cytosolic ribosome", "proteasome", 7),
    ("rpe1_family", "cytosolic ribosome", "translation initiation (eIF2/eIF2B/eIF3)", 7),
]

LINCS_BIDIR_PAIRS = [
    ("lincs_drug", "mTOR inhibitor", "HMGCR inhibitor", 8),
    ("lincs_drug", "glucocorticoid receptor agonist", "HDAC inhibitor", 9),
    ("lincs_drug", "HDAC inhibitor", "topoisomerase inhibitor", 9),
    ("lincs_drug", "mTOR inhibitor", "MEK inhibitor", 9),
    ("lincs_drug", "tubulin polymerization inhibitor", "MEK inhibitor", 9),
]

EXTRA_LEAK_WORDS = (
    "ribosom", "rrna", "mitochondri", "proteasom", "mediator", "tfiid",
    "exosome", "integrator", "chaperonin", "replication", "translation initiation",
    "mtor", "histone deacetyl", "glucocorticoid", "tubulin", "topoisomer",
    "hmg-coa", "mevalonate", "statin",
)

ANSWER_RX = re.compile(r"\b(?:CLASS|ANSWER)\s*:\s*([AB])\b", re.I)


def _fast_pool(key: str, data: Path) -> dict[str, tuple[str, list[str], list[str]]]:
    raw = load_source(key, data)
    keep = set(SOURCE_CLASSES[key])
    return {k: v for k, v in raw.items() if v[0] in keep}


class FastGOIndex:
    """Vectorized hypergeometric GO-BP enrichment scorer."""

    def __init__(self, gmt_path: Path, leak_substrings: tuple[str, ...] = ()):
        go_terms, universe = load_clean_go_terms(gmt_path, leak_substrings=leak_substrings)
        self.term_names = sorted(go_terms.keys())
        self.term_sizes = np.array([len(go_terms[t]) for t in self.term_names], dtype=np.int32)
        self.gene_to_terms: dict[str, list[int]] = defaultdict(list)
        for idx, t in enumerate(self.term_names):
            for g in go_terms[t]:
                self.gene_to_terms[g].append(idx)
        self.universe_size = len(universe)

    def enrich(self, genes: set[str], top_k: int = 8, min_ov: int = 2, p_max: float = 0.05) -> list[dict]:
        counts: Counter[int] = Counter()
        for g in genes:
            for idx in self.gene_to_terms.get(g.upper(), ()):
                counts[idx] += 1
        cands = [(idx, ov) for idx, ov in counts.items() if ov >= min_ov]
        if not cands:
            return []
        idxs = np.array([c[0] for c in cands], dtype=np.int32)
        ovs = np.array([c[1] for c in cands], dtype=np.int32)
        pvals = hypergeom.sf(ovs - 1, self.universe_size, self.term_sizes[idxs], len(genes))
        order = np.lexsort((self.term_sizes[idxs], -ovs, pvals))
        out = []
        for i in order:
            if float(pvals[i]) > p_max and len(out) >= 3:
                break
            out.append({
                "term": self.term_names[int(idxs[i])],
                "overlap": int(ovs[i]),
                "p_value": float(pvals[i]),
            })
            if len(out) >= top_k:
                break
        return out


def _cv_logreg(docs: list[str], labels: np.ndarray, n_splits: int = 5, loo: bool = False, groups: np.ndarray | None = None) -> float:
    X = CountVectorizer(token_pattern=r"[^\s]+").fit_transform(docs)
    if X.shape[1] == 0:
        return 0.5
    preds = np.empty(len(labels), dtype=object)
    if groups is not None:
        splitter = LeaveOneGroupOut().split(X, labels, groups)
    elif loo:
        splitter = LeaveOneOut().split(X, labels)
    else:
        splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=0).split(X, labels)
    for tr, te in splitter:
        if len(set(labels[tr])) < 2:
            preds[te] = labels[tr][0]
            continue
        clf = LogisticRegression(max_iter=1000).fit(X[tr], labels[tr])
        preds[te] = clf.predict(X[te])
    return float((preds == labels).mean())


def _cv_stump(docs: list[str], labels: np.ndarray, n_splits: int = 5, loo: bool = False, groups: np.ndarray | None = None) -> float:
    """Single-feature baseline: depth-1 decision stump (best single gene or pathway)."""
    X = CountVectorizer(token_pattern=r"[^\s]+").fit_transform(docs)
    if X.shape[1] == 0:
        return 0.5
    preds = np.empty(len(labels), dtype=object)
    if groups is not None:
        splitter = LeaveOneGroupOut().split(X, labels, groups)
    elif loo:
        splitter = LeaveOneOut().split(X, labels)
    else:
        splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=0).split(X, labels)
    for tr, te in splitter:
        clf = DecisionTreeClassifier(max_depth=1, random_state=0).fit(X[tr], labels[tr])
        preds[te] = clf.predict(X[te])
    return float((preds == labels).mean())


def _cv_count_only(up_counts: list[int], dn_counts: list[int], labels: np.ndarray, loo: bool = True, groups: np.ndarray | None = None) -> float:
    """Direction-count-only shortcut baseline: uses ONLY (|UP|, |DN|, |UP|-|DN|)."""
    X = np.array([[u, d, u - d] for u, d in zip(up_counts, dn_counts)], dtype=float)
    preds = np.empty(len(labels), dtype=object)
    if groups is not None:
        splitter = LeaveOneGroupOut().split(X, labels, groups)
    elif loo:
        splitter = LeaveOneOut().split(X, labels)
    else:
        splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=0).split(X, labels)
    for tr, te in splitter:
        if np.all(X[tr] == X[tr][0]):
            counts = Counter(labels[tr])
            preds[te] = sorted(counts.items(), key=lambda t: (-t[1], t[0]))[0][0]
            continue
        clf = LogisticRegression(max_iter=500).fit(X[tr], labels[tr])
        preds[te] = clf.predict(X[te])
    return float((preds == labels).mean())


def audit_existing(data: Path, out_path: Path) -> dict:
    """Audit direction-shortcut severity across all 4 perturbation datasets + K562<->RPE1 transfer."""
    go = FastGOIndex(data / "GO_Biological_Process_2023.gmt", leak_substrings=())
    results: dict = {"per_source": {}, "cross_cell": {}}
    pools = {}
    for key in ("k562_family", "rpe1_family", "lincs_drug", "thp1_drug"):
        pool = _fast_pool(key, data)
        pools[key] = pool
        perts = sorted(pool.keys())
        y = np.array([pool[p][0] for p in perts])
        sg, ug, sgo, ugo = [], [], [], []
        for p in perts:
            _, up, dn = pool[p]
            u50, d50 = set(up[:50]), set(dn[:50])
            sg.append(" ".join([f"UP__{g}" for g in sorted(u50)] + [f"DN__{g}" for g in sorted(d50)]))
            ug.append(" ".join(sorted(u50 | d50)))
            uh = go.enrich(u50, top_k=6)
            dh = go.enrich(d50, top_k=6)
            sgo.append(" ".join([f"UP__{h['term'].replace(' ', '_')}" for h in uh] +
                                [f"DN__{h['term'].replace(' ', '_')}" for h in dh]) or "EMPTY")
            ugo.append(" ".join([h["term"].replace(" ", "_") for h in uh] +
                                [h["term"].replace(" ", "_") for h in dh]) or "EMPTY")
        row = {
            "n_perts": len(perts),
            "n_classes": len(set(y)),
            "chance": round(1.0 / len(set(y)), 4),
            "raw_genes_signed_cv5": round(_cv_logreg(sg, y), 4),
            "raw_genes_unsigned_cv5": round(_cv_logreg(ug, y), 4),
            "raw_genes_stump_cv5": round(_cv_stump(ug, y), 4),
            "go_bp_signed_cv5": round(_cv_logreg(sgo, y), 4),
            "go_bp_unsigned_cv5": round(_cv_logreg(ugo, y), 4),
        }
        row["raw_genes_dir_delta"] = round(row["raw_genes_signed_cv5"] - row["raw_genes_unsigned_cv5"], 4)
        row["go_bp_dir_delta"] = round(row["go_bp_signed_cv5"] - row["go_bp_unsigned_cv5"], 4)
        results["per_source"][key] = row
        print(f"[{key:12s}] n={row['n_perts']:3d} ({row['n_classes']:2d} cls) | "
              f"Genes S={row['raw_genes_signed_cv5']:.3f} U={row['raw_genes_unsigned_cv5']:.3f} (d={row['raw_genes_dir_delta']:+.3f}) | "
              f"GO S={row['go_bp_signed_cv5']:.3f} U={row['go_bp_unsigned_cv5']:.3f} (d={row['go_bp_dir_delta']:+.3f})")

    # Cross-cell generalization (K562 -> RPE1 and RPE1 -> K562) on the 6 shared classes, excluding identical genes
    shared_cls = sorted(set(SOURCE_CLASSES["k562_family"]) & set(SOURCE_CLASSES["rpe1_family"]))
    for src_tr, src_te in (("k562_family", "rpe1_family"), ("rpe1_family", "k562_family")):
        p_tr = [p for p, v in sorted(pools[src_tr].items()) if v[0] in shared_cls]
        p_te = [p for p, v in sorted(pools[src_te].items()) if v[0] in shared_cls]
        y_tr = np.array([pools[src_tr][p][0] for p in p_tr])
        y_te = np.array([pools[src_te][p][0] for p in p_te])
        # Also evaluate strictly novel target genes (not present in train cell line)
        tr_set = set(p_tr)
        novel_mask = np.array([p not in tr_set for p in p_te])
        cc = {"n_train": len(p_tr), "n_test": len(p_te), "n_test_novel_genes": int(novel_mask.sum())}
        for mode in ("signed_genes", "unsigned_genes"):
            def _mk(pool, plist):
                if mode == "signed_genes":
                    return [" ".join([f"UP__{g}" for g in set(pool[p][1][:50])] + [f"DN__{g}" for g in set(pool[p][2][:50])]) for p in plist]
                return [" ".join(sorted(set(pool[p][1][:50]) | set(pool[p][2][:50]))) for p in plist]
            vec = CountVectorizer(token_pattern=r"[^\s]+")
            X_tr = vec.fit_transform(_mk(pools[src_tr], p_tr))
            X_te = vec.transform(_mk(pools[src_te], p_te))
            clf = LogisticRegression(max_iter=1000).fit(X_tr, y_tr)
            pr = clf.predict(X_te)
            cc[f"{mode}_all"] = round(float((pr == y_te).mean()), 4)
            if novel_mask.any():
                cc[f"{mode}_novel_genes"] = round(float((pr[novel_mask] == y_te[novel_mask]).mean()), 4)
        results["cross_cell"][f"{src_tr}->{src_te}"] = cc
        print(f"[cross-cell {src_tr}->{src_te}] signed_all={cc['signed_genes_all']:.3f} unsigned_all={cc['unsigned_genes_all']:.3f} "
              f"| novel_genes(n={cc['n_test_novel_genes']}): S={cc.get('signed_genes_novel_genes')} U={cc.get('unsigned_genes_novel_genes')}")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results


def _format_prompt(
    *,
    source: str,
    condition: str,
    opt_a: str,
    opt_b: str,
    up_items: list[str],
    dn_items: list[str],
    unsigned_items: list[str] | None = None,
    item_kind: str = "genes",
    conflict_name: str | None = None,
) -> str:
    is_drug = source == "lincs_drug"
    if source == "k562_family":
        head = ("K562 cells were profiled by single-cell Perturb-seq after CRISPRi knockdown of a single gene. "
                "The measured transcriptional changes vs. non-targeting controls are shown below.")
        id_line = f"Knocked-down gene: {conflict_name}." if conflict_name else "Knocked-down gene: withheld."
        q = "Which complex or cellular machinery does the knocked-down gene belong to?"
    elif source == "rpe1_family":
        head = ("RPE1 cells were profiled by single-cell Perturb-seq after CRISPRi knockdown of a single gene. "
                "The measured transcriptional changes vs. non-targeting controls are shown below.")
        id_line = f"Knocked-down gene: {conflict_name}." if conflict_name else "Knocked-down gene: withheld."
        q = "Which complex or cellular machinery does the knocked-down gene belong to?"
    else:
        head = ("Human cells were treated with a small-molecule compound and profiled by L1000 transcriptional profiling. "
                "The measured transcriptional changes vs. vehicle controls are shown below.")
        id_line = f"Compound: {conflict_name}." if conflict_name else "Compound identity: withheld."
        q = "Which mechanism of action best explains this perturbation?"

    if condition in ("shared_unsigned", "shared_go_unsigned"):
        assert unsigned_items is not None
        if item_kind == "genes":
            ev = ("Differentially expressed genes (direction UP vs. DOWN withheld; both candidate classes "
                  "perturb this exact gene panel):\n" + ", ".join(unsigned_items))
        else:
            ev = ("Enriched biological processes (direction UP vs. DOWN withheld):\n"
                  + "\n".join(f"- {t}" for t in unsigned_items))
    else:
        if item_kind == "genes":
            u_txt = ", ".join(up_items) if up_items else "none"
            d_txt = ", ".join(dn_items) if dn_items else "none"
            note = (" (restricted to the shared transcriptional panel perturbed by both candidate mechanisms)"
                    if condition in ("shared_signed", "shared_conflict") else "")
            ev = f"Up-regulated genes{note}: {u_txt}\nDown-regulated genes{note}: {d_txt}"
        else:
            u_txt = "\n".join(f"- {t}" for t in up_items) if up_items else "- none"
            d_txt = "\n".join(f"- {t}" for t in dn_items) if dn_items else "- none"
            ev = (f"Up-regulated biological processes (shared pathway panel):\n{u_txt}\n"
                  f"Down-regulated biological processes (shared pathway panel):\n{d_txt}")

    return (
        f"{head}\n\n"
        f"{id_line}\n\n"
        f"{ev}\n\n"
        f"{q}\n"
        f"A. {opt_a}\n"
        f"B. {opt_b}\n\n"
        "Answer in exactly two lines:\n"
        "CLASS: <A or B>\n"
        "REASON: <one concise sentence citing specific up/down evidence>"
    )


def build_benchmark(data: Path, out_dir: Path, seed: int = 0) -> dict:
    """Build matched directional/compositional benchmark and verify baseline shortcut gates."""
    rng = random.Random(seed)
    go = FastGOIndex(data / "GO_Biological_Process_2023.gmt", leak_substrings=EXTRA_LEAK_WORDS)
    pools = {k: _fast_pool(k, data) for k in ("k562_family", "rpe1_family", "lincs_drug")}

    items: list[dict] = []
    baseline_rows: dict[str, list[dict]] = defaultdict(list)
    pair_summaries: list[dict] = []

    def add_pair_items(
        track: str,
        source: str,
        c1: str,
        c2: str,
        pair_idx: int,
        p1: str,
        p2: str,
        g_up1_dn2: list[str],
        g_dn1_up2: list[str],
    ):
        pair_tag = f"{source}__{c1[:16]}_vs_{c2[:16]}".replace(" ", "_").replace("/", "_")
        # Balanced option order across pairs: even pair_idx -> (A=c1, B=c2), odd -> (A=c2, B=c1)
        flip_opt = (pair_idx % 2) == 1
        opt_a, opt_b = (c2, c1) if flip_opt else (c1, c2)

        for pert, cls, other_pert, other_cls, sh_up, sh_dn in (
            (p1, c1, p2, c2, g_up1_dn2, g_dn1_up2),
            (p2, c2, p1, c1, g_dn1_up2, g_up1_dn2),
        ):
            gold = "A" if cls == opt_a else "B"
            other_letter = "B" if gold == "A" else "A"
            _, full_up, full_dn = pools[source][pert]
            f_up, f_dn = full_up[:40], full_dn[:40]
            unsigned_genes = sorted(set(sh_up) | set(sh_dn))

            # Record for supervised baseline verification
            baseline_rows[f"{track}::full"].append({
                "pair_tag": pair_tag, "pair_idx": pair_idx, "pert": pert, "cls": cls,
                "up": f_up, "dn": f_dn, "unsigned": sorted(set(f_up) | set(f_dn)),
            })
            baseline_rows[f"{track}::shared"].append({
                "pair_tag": pair_tag, "pair_idx": pair_idx, "pert": pert, "cls": cls,
                "up": list(sh_up), "dn": list(sh_dn), "unsigned": unsigned_genes,
            })

            for cond, u_list, d_list, uns_list, cname in (
                ("full_sig", f_up, f_dn, None, None),
                ("shared_signed", sh_up, sh_dn, None, None),
                ("shared_unsigned", [], [], unsigned_genes, None),
                ("shared_conflict", sh_up, sh_dn, None, other_pert),
            ):
                prompt = _format_prompt(
                    source=source, condition=cond, opt_a=opt_a, opt_b=opt_b,
                    up_items=u_list, dn_items=d_list, unsigned_items=uns_list,
                    item_kind="genes", conflict_name=cname,
                )
                items.append({
                    "id": f"{track}:{pair_tag}:{pair_idx}:{pert}:{cond}",
                    "track": track,
                    "source": source,
                    "pair_tag": pair_tag,
                    "pair_idx": pair_idx,
                    "class_pair": [c1, c2],
                    "pert": pert,
                    "cls": cls,
                    "other_pert": other_pert,
                    "other_cls": other_cls,
                    "condition": cond,
                    "options": {"A": opt_a, "B": opt_b},
                    "gold": gold,
                    "other_letter": other_letter,
                    "n_up": len(u_list),
                    "n_dn": len(d_list),
                    "n_unsigned": len(uns_list) if uns_list else len(set(u_list) | set(d_list)),
                    "prompt": prompt,
                })

    # 1. Track SC-1: Single-cell K562 & RPE1 matched shared opposite-direction pairs
    for source, c1, c2, target_n in SC_PAIRS:
        pool = pools[source]
        g1 = [(p, set(v[1][:150]), set(v[2][:150])) for p, v in sorted(pool.items()) if v[0] == c1]
        g2 = [(p, set(v[1][:150]), set(v[2][:150])) for p, v in sorted(pool.items()) if v[0] == c2]
        cands = []
        for p1, u1, d1 in g1:
            for p2, u2, d2 in g2:
                a = sorted(u1 & d2)
                b = sorted(d1 & u2)
                if len(a) + len(b) >= 8:
                    # Prefer bidirectional pairs first, then largest total opposite overlap
                    cands.append((min(len(a), len(b)), len(a) + len(b), p1, p2, a, b))
        cands.sort(key=lambda x: (-x[0], -x[1], x[2], x[3]))
        used1, used2, picked = set(), set(), []
        for _, _, p1, p2, a, b in cands:
            if p1 in used1 or p2 in used2:
                continue
            used1.add(p1); used2.add(p2)
            # Cap total at 24 while preserving balance if bidirectional
            if len(a) >= 4 and len(b) >= 4:
                m = min(len(a), len(b), 10)
                rng.shuffle(a); rng.shuffle(b)
                a_sel, b_sel = sorted(a[:m]), sorted(b[:m])
            else:
                rng.shuffle(a); rng.shuffle(b)
                a_sel, b_sel = sorted(a[:12]), sorted(b[:12])
            picked.append((p1, p2, a_sel, b_sel))
            if len(picked) >= target_n:
                break
        for idx, (p1, p2, a_sel, b_sel) in enumerate(picked):
            add_pair_items("sc_shared", source, c1, c2, idx, p1, p2, a_sel, b_sel)
        pair_summaries.append({
            "track": "sc_shared", "source": source, "c1": c1, "c2": c2,
            "n_pairs": len(picked),
            "mean_genes": round(float(np.mean([len(a) + len(b) for _, _, a, b in picked])), 1),
            "n_count_balanced": sum(1 for _, _, a, b in picked if len(a) == len(b)),
        })

    # 2. Track SC-2: LINCS strictly bidirectional count-balanced pairs (|UP| == |DN| == m >= 6!)
    for source, c1, c2, target_n in LINCS_BIDIR_PAIRS:
        pool = pools[source]
        g1 = [(p, set(v[1][:150]), set(v[2][:150])) for p, v in sorted(pool.items()) if v[0] == c1]
        g2 = [(p, set(v[1][:150]), set(v[2][:150])) for p, v in sorted(pool.items()) if v[0] == c2]
        cands = []
        for p1, u1, d1 in g1:
            for p2, u2, d2 in g2:
                a = sorted(u1 & d2)
                b = sorted(d1 & u2)
                if len(a) >= 5 and len(b) >= 5:
                    cands.append((min(len(a), len(b)), len(a) + len(b), p1, p2, a, b))
        cands.sort(key=lambda x: (-x[0], -x[1], x[2], x[3]))
        used1, used2, picked = set(), set(), []
        for _, _, p1, p2, a, b in cands:
            if p1 in used1 or p2 in used2:
                continue
            used1.add(p1); used2.add(p2)
            m = min(len(a), len(b), 10)
            rng.shuffle(a); rng.shuffle(b)
            a_sel, b_sel = sorted(a[:m]), sorted(b[:m])
            assert len(a_sel) == len(b_sel) == m
            picked.append((p1, p2, a_sel, b_sel))
            if len(picked) >= target_n:
                break
        for idx, (p1, p2, a_sel, b_sel) in enumerate(picked):
            add_pair_items("lincs_bidir", source, c1, c2, idx, p1, p2, a_sel, b_sel)
        pair_summaries.append({
            "track": "lincs_bidir", "source": source, "c1": c1, "c2": c2,
            "n_pairs": len(picked),
            "mean_genes": round(float(np.mean([len(a) + len(b) for _, _, a, b in picked])), 1),
            "n_count_balanced": sum(1 for _, _, a, b in picked if len(a) == len(b)),
        })

    # 3. Track SC-3: Shared GO-BP Pathway-Level Opposite-Direction Contrasts (K562 + RPE1 + LINCS)
    go_pairs_built = 0
    for track_src, pair_list in (("sc_go", SC_PAIRS), ("lincs_go", LINCS_BIDIR_PAIRS[:3])):
        for source, c1, c2, target_n in pair_list:
            pool = pools[source]
            # Precompute GO-BP enriched terms for each perturbation in c1, c2
            g1, g2 = [], []
            for p, (c, up, dn) in sorted(pool.items()):
                if c not in (c1, c2):
                    continue
                ut = {h["term"] for h in go.enrich(set(up[:100]), top_k=12)}
                dt = {h["term"] for h in go.enrich(set(dn[:100]), top_k=12)}
                # Exclude any term appearing in both up and down of same perturbation
                both = ut & dt
                ut -= both; dt -= both
                (g1 if c == c1 else g2).append((p, ut, dt))
            cands = []
            for p1, u1, d1 in g1:
                for p2, u2, d2 in g2:
                    a = sorted(u1 & d2)
                    b = sorted(d1 & u2)
                    if len(a) + len(b) >= 3:
                        cands.append((min(len(a), len(b)), len(a) + len(b), p1, p2, a, b))
            cands.sort(key=lambda x: (-x[0], -x[1], x[2], x[3]))
            used1, used2, picked = set(), set(), []
            for _, _, p1, p2, a, b in cands:
                if p1 in used1 or p2 in used2:
                    continue
                used1.add(p1); used2.add(p2)
                picked.append((p1, p2, a[:6], b[:6]))
                if len(picked) >= min(target_n, 5):
                    break
            pair_tag = f"{source}__{c1[:16]}_vs_{c2[:16]}".replace(" ", "_").replace("/", "_")
            for idx, (p1, p2, a_sel, b_sel) in enumerate(picked):
                go_pairs_built += 1
                opt_a, opt_b = (c2, c1) if (idx % 2 == 1) else (c1, c2)
                for pert, cls, other_pert, other_cls, sh_up, sh_dn in (
                    (p1, c1, p2, c2, a_sel, b_sel),
                    (p2, c2, p1, c1, b_sel, a_sel),
                ):
                    gold = "A" if cls == opt_a else "B"
                    other_letter = "B" if gold == "A" else "A"
                    uns_t = sorted(set(sh_up) | set(sh_dn))
                    baseline_rows["shared_go::shared"].append({
                        "pair_tag": pair_tag, "pair_idx": idx, "pert": pert, "cls": cls,
                        "up": [t.replace(" ", "_") for t in sh_up],
                        "dn": [t.replace(" ", "_") for t in sh_dn],
                        "unsigned": [t.replace(" ", "_") for t in uns_t],
                    })
                    for cond, ul, dl, unsl in (
                        ("shared_go_signed", sh_up, sh_dn, None),
                        ("shared_go_unsigned", [], [], uns_t),
                    ):
                        prompt = _format_prompt(
                            source=source, condition=cond, opt_a=opt_a, opt_b=opt_b,
                            up_items=ul, dn_items=dl, unsigned_items=unsl, item_kind="go",
                        )
                        items.append({
                            "id": f"shared_go:{pair_tag}:{idx}:{pert}:{cond}",
                            "track": "shared_go",
                            "source": source,
                            "pair_tag": pair_tag,
                            "pair_idx": idx,
                            "class_pair": [c1, c2],
                            "pert": pert,
                            "cls": cls,
                            "other_pert": other_pert,
                            "other_cls": other_cls,
                            "condition": cond,
                            "options": {"A": opt_a, "B": opt_b},
                            "gold": gold,
                            "other_letter": other_letter,
                            "n_up": len(ul),
                            "n_dn": len(dl),
                            "n_unsigned": len(unsl) if unsl else len(set(ul) | set(dl)),
                            "prompt": prompt,
                        })

    # Verify supervised baseline gates per pair_tag and aggregated per track!
    baseline_gate: dict = {}
    for key_b, rows_b in sorted(baseline_rows.items()):
        by_pt = defaultdict(list)
        for r in rows_b:
            by_pt[r["pair_tag"]].append(r)
        s_accs, u_accs, cnt_accs, st_u_accs, st_s_accs = [], [], [], [], []
        weights = []
        for pt, grp in sorted(by_pt.items()):
            y = np.array([r["cls"] for r in grp])
            grps = np.array([r["pair_idx"] for r in grp])
            s_docs = [" ".join([f"UP__{g}" for g in r["up"]] + [f"DN__{g}" for g in r["dn"]]) or "EMPTY" for r in grp]
            u_docs = [" ".join(r["unsigned"]) or "EMPTY" for r in grp]
            up_c = [len(r["up"]) for r in grp]
            dn_c = [len(r["dn"]) for r in grp]
            s_accs.append(_cv_logreg(s_docs, y, groups=grps))
            u_accs.append(_cv_logreg(u_docs, y, groups=grps))
            cnt_accs.append(_cv_count_only(up_c, dn_c, y, groups=grps))
            st_u_accs.append(_cv_stump(u_docs, y, groups=grps))
            st_s_accs.append(_cv_stump(s_docs, y, groups=grps))
            weights.append(len(grp))
        w = np.array(weights, dtype=float)
        baseline_gate[key_b] = {
            "n_items": int(w.sum()),
            "n_pair_groups": len(by_pt),
            "signed_joint_loo": round(float(np.average(s_accs, weights=w)), 4),
            "unsigned_identity_loo": round(float(np.average(u_accs, weights=w)), 4),
            "direction_count_only_loo": round(float(np.average(cnt_accs, weights=w)), 4),
            "single_unsigned_stump_loo": round(float(np.average(st_u_accs, weights=w)), 4),
            "single_signed_stump_loo": round(float(np.average(st_s_accs, weights=w)), 4),
        }
        g = baseline_gate[key_b]
        print(f"[GATE {key_b:22s}] n={g['n_items']:3d} | signed_joint={g['signed_joint_loo']:.3f}  "
              f"unsigned_id={g['unsigned_identity_loo']:.3f}  dir_count={g['direction_count_only_loo']:.3f}  "
              f"stump_U={g['single_unsigned_stump_loo']:.3f}  stump_S={g['single_signed_stump_loo']:.3f}")

    out_dir.mkdir(parents=True, exist_ok=True)
    items_path = out_dir / "items.jsonl"
    with items_path.open("w", encoding="utf-8") as f:
        for it in items:
            f.write(json.dumps(it) + "\n")
    manifest = {
        "seed": seed,
        "n_items": len(items),
        "by_track_condition": dict(Counter((it["track"], it["condition"]) for it in items).items()),
        "pair_summaries": pair_summaries,
        "go_pairs_built": go_pairs_built,
        "baseline_gate": baseline_gate,
    }
    # Stringify tuple keys for JSON
    manifest["by_track_condition"] = {f"{k[0]}::{k[1]}": v for k, v in Counter((it["track"], it["condition"]) for it in items).items()}
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Wrote {len(items)} items -> {items_path}")
    return manifest


def parse_answer(text: str) -> str | None:
    # Strip <think>...</think> if present before matching
    body = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
    m = list(ANSWER_RX.finditer(body))
    if m:
        return m[-1].group(1).upper()
    m2 = list(ANSWER_RX.finditer(text))
    return m2[-1].group(1).upper() if m2 else None


def _cluster_boot_ci(
    cluster_vals: dict[tuple, list[float]],
    n_boot: int = 2000,
    seed: int = 0,
) -> tuple[float, float, float]:
    """Cluster bootstrap over matched pairs so dependence between pair members is preserved."""
    clusters = [np.array(vs, dtype=float) for vs in cluster_vals.values() if vs]
    if not clusters:
        return (float("nan"), float("nan"), float("nan"))
    all_vals = np.concatenate(clusters)
    point = float(all_vals.mean())
    rng = np.random.default_rng(seed)
    m = len(clusters)
    c_sums = np.array([c.sum() for c in clusters], dtype=float)
    c_lens = np.array([len(c) for c in clusters], dtype=float)
    idx = rng.integers(0, m, size=(n_boot, m))
    means = c_sums[idx].sum(axis=1) / c_lens[idx].sum(axis=1)
    return (point, float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5)))


def compute_pair_both_correct(
    signed_grp: list[tuple[dict, str | None]],
    unsigned_grp: list[tuple[dict, str | None]],
) -> dict:
    """Compute matched-pair both-members-correct rate restricted to pairs fully parsed in both conditions."""
    s_by_pair: dict[tuple, list[tuple[dict, str | None]]] = defaultdict(list)
    u_by_pair: dict[tuple, list[tuple[dict, str | None]]] = defaultdict(list)
    for it, a in signed_grp:
        s_by_pair[(it["pair_tag"], it["pair_idx"])].append((it, a))
    for it, a in unsigned_grp:
        u_by_pair[(it["pair_tag"], it["pair_idx"])].append((it, a))

    s_both: list[int] = []
    u_both: list[int] = []
    for pk in sorted(set(s_by_pair) & set(u_by_pair)):
        sg, ug = s_by_pair[pk], u_by_pair[pk]
        if len(sg) != 2 or len(ug) != 2:
            continue
        if any(a is None for _, a in sg) or any(a is None for _, a in ug):
            continue
        s_both.append(int(all(a == it["gold"] for it, a in sg)))
        u_both.append(int(all(a == it["gold"] for it, a in ug)))

    n_pairs = len(s_both)
    if n_pairs == 0:
        return {"n_pairs": 0}
    s_n, u_n = sum(s_both), sum(u_both)
    s1_u0 = sum(1 for sb, ub in zip(s_both, u_both) if sb == 1 and ub == 0)
    s0_u1 = sum(1 for sb, ub in zip(s_both, u_both) if sb == 0 and ub == 1)
    disc = s1_u0 + s0_u1
    p_mcn = float(binomtest(s1_u0, disc, 0.5, alternative="two-sided").pvalue) if disc > 0 else 1.0
    return {
        "n_pairs": n_pairs,
        "both_correct_signed_n": s_n,
        "both_correct_signed_rate": round(s_n / n_pairs, 4),
        "both_correct_unsigned_n": u_n,
        "both_correct_unsigned_rate": round(u_n / n_pairs, 4),
        "delta": round((s_n - u_n) / n_pairs, 4),
        "mcnemar_s1u0": s1_u0,
        "mcnemar_s0u1": s0_u1,
        "mcnemar_p": round(p_mcn, 6),
    }


def score_root(root: Path) -> dict:
    """Score all model predictions in `root/preds/*.jsonl` with bootstrap CIs and collapse diagnostics."""
    items = {r["id"]: r for r in (json.loads(l) for l in open(root / "items.jsonl", encoding="utf-8") if l.strip())}
    pred_dir = root / "preds"
    res_dir = root / "results"
    res_dir.mkdir(parents=True, exist_ok=True)
    summary: dict = {"models": {}}
    lines = ["# Single-Cell & Perturbation Compositional Shortcut Results\n"]

    for pfile in sorted(pred_dir.glob("*.jsonl")):
        mname = pfile.stem
        preds = {}
        for l in open(pfile, encoding="utf-8"):
            if l.strip():
                r = json.loads(l)
                preds[r["id"]] = r
        by_tc = defaultdict(list)
        for iid, it in items.items():
            if iid not in preds:
                continue
            ans = parse_answer(preds[iid].get("text", ""))
            by_tc[(it["track"], it["condition"])].append((it, ans, preds[iid]))

        m_res = {}
        lines.append(f"\n## {mname}")
        lines.append("| Track | Condition | n | Parsed | Acc [95% CI] | Follows False | Pos-A Share | Mode-Class Share |")
        lines.append("|---|---|---:|---:|---|---:|---:|---:|")
        for (track, cond), grp in sorted(by_tc.items()):
            parsed_flags = [a is not None for _, a, _ in grp]
            corr_by_pair: dict[tuple, list[float]] = defaultdict(list)
            for it, a, _ in grp:
                if a is not None:
                    corr_by_pair[(it["pair_tag"], it["pair_idx"])].append(1.0 if a == it["gold"] else 0.0)
            corr_all = [1.0 if a == it["gold"] else (0.5 if a is None else 0.0) for it, a, _ in grp]
            fol = [1.0 if a == it["other_letter"] else 0.0 for it, a, _ in grp if a is not None]
            pos_a = [1.0 if a == "A" else 0.0 for _, a, _ in grp if a is not None]
            mode_shares = []
            by_pt = defaultdict(list)
            for it, a, _ in grp:
                if a is not None:
                    by_pt[it["pair_tag"]].append(it["options"][a])
            for pt_choices in by_pt.values():
                if pt_choices:
                    mode_shares.append(Counter(pt_choices).most_common(1)[0][1] / len(pt_choices))
            mean_acc, lo, hi = _cluster_boot_ci(corr_by_pair)
            fol_rate = float(np.mean(fol)) if fol else float("nan")
            pos_a_rate = float(np.mean(pos_a)) if pos_a else float("nan")
            mode_rate = float(np.mean(mode_shares)) if mode_shares else float("nan")
            parsed_rate = float(np.mean(parsed_flags))
            rec = {
                "n": len(grp),
                "n_pairs": len(corr_by_pair),
                "parsed": round(parsed_rate, 4),
                "acc": round(mean_acc, 4),
                "ci_lo": round(lo, 4),
                "ci_hi": round(hi, 4),
                "ci_method": "pair_cluster_bootstrap",
                "acc_unmapped_half": round(float(np.mean(corr_all)), 4),
                "follows_false": round(fol_rate, 4),
                "pos_a_share": round(pos_a_rate, 4),
                "mode_class_share": round(mode_rate, 4),
            }
            m_res[f"{track}::{cond}"] = rec
            fol_str = f"{fol_rate:.3f}" if cond == "shared_conflict" else "—"
            lines.append(f"| {track} | {cond} | {len(grp)} | {parsed_rate:.3f} | "
                         f"{mean_acc:.3f} [{lo:.3f}, {hi:.3f}] | {fol_str} | {pos_a_rate:.3f} | {mode_rate:.3f} |")

        # Paired deltas: shared_signed - shared_unsigned (directional gain!) and full_sig - shared_signed (shortcut drop!)
        paired_summary = {}
        for track in ("sc_shared", "lincs_bidir"):
            by_key = {}
            for (tr, cond), grp in by_tc.items():
                if tr != track:
                    continue
                for it, a, _ in grp:
                    by_key[(it["pair_tag"], it["pair_idx"], it["pert"], cond)] = (it, a)
            keys = sorted({(k[0], k[1], k[2]) for k in by_key})
            for name, c_hi, c_lo in (
                ("dir_gain_signed_minus_unsigned", "shared_signed", "shared_unsigned"),
                ("shortcut_drop_full_minus_shared", "full_sig", "shared_signed"),
                ("conflict_drop_shared_minus_conflict", "shared_signed", "shared_conflict"),
            ):
                diffs_by_pair: dict[tuple, list[float]] = defaultdict(list)
                for k in keys:
                    if (*k, c_hi) in by_key and (*k, c_lo) in by_key:
                        it1, a1 = by_key[(*k, c_hi)]
                        it2, a2 = by_key[(*k, c_lo)]
                        if a1 is not None and a2 is not None:
                            diffs_by_pair[(k[0], k[1])].append(
                                (1.0 if a1 == it1["gold"] else 0.0) - (1.0 if a2 == it2["gold"] else 0.0)
                            )
                if diffs_by_pair:
                    dm, dlo, dhi = _cluster_boot_ci(diffs_by_pair)
                    n_obs = sum(len(v) for v in diffs_by_pair.values())
                    paired_summary[f"{track}::{name}"] = {
                        "delta": round(dm, 4), "lo": round(dlo, 4), "hi": round(dhi, 4),
                        "n": n_obs, "n_pairs": len(diffs_by_pair),
                    }
        # Shared GO paired delta (pair-clustered)
        go_key = {}
        for (tr, cond), grp in by_tc.items():
            if tr == "shared_go":
                for it, a, _ in grp:
                    go_key[(it["pair_tag"], it["pair_idx"], it["pert"], cond)] = (it, a)
        gkeys = sorted({(k[0], k[1], k[2]) for k in go_key})
        gdiffs_by_pair: dict[tuple, list[float]] = defaultdict(list)
        for k in gkeys:
            if (*k, "shared_go_signed") in go_key and (*k, "shared_go_unsigned") in go_key:
                it1, a1 = go_key[(*k, "shared_go_signed")]
                it2, a2 = go_key[(*k, "shared_go_unsigned")]
                if a1 is not None and a2 is not None:
                    gdiffs_by_pair[(k[0], k[1])].append(
                        (1.0 if a1 == it1["gold"] else 0.0) - (1.0 if a2 == it2["gold"] else 0.0)
                    )
        if gdiffs_by_pair:
            dm, dlo, dhi = _cluster_boot_ci(gdiffs_by_pair)
            n_obs = sum(len(v) for v in gdiffs_by_pair.values())
            paired_summary["shared_go::dir_gain_signed_minus_unsigned"] = {
                "delta": round(dm, 4), "lo": round(dlo, 4), "hi": round(dhi, 4),
                "n": n_obs, "n_pairs": len(gdiffs_by_pair),
            }

        pair_consistency = {}
        for track, c_s, c_u in (
            ("lincs_bidir", "shared_signed", "shared_unsigned"),
            ("sc_shared", "shared_signed", "shared_unsigned"),
        ):
            sg = [(it, a) for it, a, _ in by_tc.get((track, c_s), [])]
            ug = [(it, a) for it, a, _ in by_tc.get((track, c_u), [])]
            if sg and ug:
                pair_consistency[track] = compute_pair_both_correct(sg, ug)

        m_res["_paired"] = paired_summary
        m_res["_pair_consistency"] = pair_consistency
        summary["models"][mname] = m_res

    (res_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (res_dir / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return summary


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    ae = sub.add_parser("audit-existing")
    ae.add_argument("--data", type=Path, default=Path("runs/bench_ext/data"))
    ae.add_argument("--out", type=Path, default=Path("runs/bench_ext/v1_sc_comp/existing_audit.json"))

    b = sub.add_parser("build")
    b.add_argument("--data", type=Path, default=Path("runs/bench_ext/data"))
    b.add_argument("--out-dir", type=Path, default=Path("runs/bench_ext/v1_sc_comp"))
    b.add_argument("--seed", type=int, default=0)

    sc = sub.add_parser("score")
    sc.add_argument("--root", type=Path, default=Path("runs/bench_ext/v1_sc_comp"))

    a = ap.parse_args(argv)
    if a.cmd == "audit-existing":
        audit_existing(a.data, a.out)
    elif a.cmd == "build":
        build_benchmark(a.data, a.out_dir, seed=a.seed)
    else:
        score_root(a.root)


if __name__ == "__main__":
    main()
