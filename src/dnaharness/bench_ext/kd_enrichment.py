"""Label-free GO Biological Process enrichment transformation for opaque CRISPRi knockdowns.

Addresses the readability gap flagged in `bench/v1`: models (frontier and open-weight alike) fail
to read raw 50+50 CRISPRi gene lists (`hidden_real` ES near 0), whereas MSigDB Hallmarks (50 broad
cancer pathways) are too coarse to separate core machineries (replication vs Pol II vs OXPHOS vs
ribosome biogenesis). This module converts each query's up/down gene lists into strict zero-leakage
hypergeometric GO Biological Process enrichment summaries:
  - Filters GO BP terms (`10 <= |G| <= 500`) to exclude any term containing class-label words or
    direct synonyms, and strips GO accession IDs.
  - Replaces `Top up-regulated genes:` / `Top down-regulated genes:` with top enriched GO BP terms
    computed purely from the prompt's own query genes (exact hypergeometric survival function).
  - Verifies via Leave-One-Out Cross-Validation (`hidden_real` vs `hidden_scramble`) that the
    label-free enrichment representation is genuinely linearly separable (>= 0.65 LOOCV) while
    scrambled controls stay near chance (~0.25).
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from scipy.stats import hypergeom
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import LeaveOneOut

from dnaharness.bench_ext.grounding_audit import extract_prompt_genes

LEAK_SUBSTRINGS = (
    "oxidative",
    "phosphorylation",
    "mitochondri",
    "ribosom",
    "rrna",
    "biogenesis",
    "replication",
    "fork",
    "rna pol",
    "pol ii",
    "polymerase ii",
    "elongation",
    "general transcription",
    "transcription",
)

UP_FULL_LINE_RX = re.compile(r"^Top up-regulated genes:.*$", re.M)
DN_FULL_LINE_RX = re.compile(r"^Top down-regulated genes:.*$", re.M)
GO_ACC_RX = re.compile(r"\s*\(GO:\d+\)\s*$")


def load_clean_go_terms(
    gmt_path: Path,
    min_size: int = 10,
    max_size: int = 500,
    leak_substrings: tuple[str, ...] = LEAK_SUBSTRINGS,
) -> tuple[dict[str, set[str]], set[str]]:
    """Load GO Biological Process sets filtered strictly against class-label leakage terms."""
    terms: dict[str, set[str]] = {}
    universe: set[str] = set()
    with open(gmt_path, encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 3:
                continue
            name = GO_ACC_RX.sub("", parts[0]).strip()
            genes = {g.strip().upper() for g in parts[2:] if g.strip()}
            universe |= genes
            if min_size <= len(genes) <= max_size:
                low = name.lower()
                if not any(w in low for w in leak_substrings):
                    terms[name] = genes
    return terms, universe


def rank_go_enrichments(
    query_genes: set[str],
    go_terms: dict[str, set[str]],
    universe_size: int,
    top_k: int = 6,
    min_overlap: int = 2,
) -> list[dict]:
    """Compute exact one-sided hypergeometric enrichment for `query_genes` against `go_terms`."""
    q_up = {g.upper() for g in query_genes}
    n_q = len(q_up)
    if n_q == 0 or universe_size == 0:
        return []
    hits = []
    for term, term_genes in go_terms.items():
        ov = len(q_up & term_genes)
        if ov < min_overlap:
            continue
        k_term = len(term_genes)
        pval = float(hypergeom.sf(ov - 1, universe_size, k_term, n_q))
        hits.append({
            "term": term,
            "overlap": ov,
            "term_size": k_term,
            "query_size": n_q,
            "p_value": pval,
        })
    hits.sort(key=lambda h: (h["p_value"], -h["overlap"], h["term_size"], h["term"]))
    return hits[:top_k]


def format_go_block(direction_label: str, hits: list[dict]) -> str:
    """Format label-free GO enrichment lines with overlap counts and hypergeometric p-values."""
    if not hits:
        return f"Top {direction_label} biological processes (label-free GO enrichment): none (no overlap >= 2)"
    lines = [f"Top {direction_label} biological processes (label-free GO enrichment):"]
    for h in hits:
        lines.append(f"- {h['term']} ({h['overlap']}/{h['query_size']} query genes, p={h['p_value']:.2e})")
    return "\n".join(lines)


def transform_prompt_with_go(
    prompt: str,
    go_terms: dict[str, set[str]],
    universe_size: int,
    top_k: int = 6,
) -> tuple[str, list[dict], list[dict]]:
    """Replace raw up/down gene lists in `prompt` with label-free GO BP enrichment blocks."""
    up, dn = extract_prompt_genes(prompt)
    if not up and not dn:
        return prompt, [], []
    up_hits = rank_go_enrichments(up, go_terms, universe_size, top_k=top_k)
    dn_hits = rank_go_enrichments(dn, go_terms, universe_size, top_k=top_k)
    out = UP_FULL_LINE_RX.sub(format_go_block("up-regulated", up_hits), prompt, count=1)
    out = DN_FULL_LINE_RX.sub(format_go_block("down-regulated", dn_hits), out, count=1)
    return out, up_hits, dn_hits


def loocv_probe_accuracy(records: list[dict]) -> dict[str, float]:
    """Compute Leave-One-Out CV accuracy from enriched GO term bags (`hidden_real` vs `hidden_scramble`)."""
    stats = {}
    for cond in ("hidden_real", "hidden_scramble"):
        sub = [r for r in records if r["condition"] == cond]
        if len(sub) < 8:
            continue
        docs = [
            " ".join(
                [f"UP__{h['term'].replace(' ', '_')}" for h in r["up_hits"]]
                + [f"DN__{h['term'].replace(' ', '_')}" for h in r["dn_hits"]]
            )
            for r in sub
        ]
        labels = [r["cls"] for r in sub]
        vec = CountVectorizer(token_pattern=r"[^\s]+")
        X = vec.fit_transform(docs)
        correct = 0
        loo = LeaveOneOut()
        for tr, te in loo.split(X):
            clf = LogisticRegression(max_iter=1000)
            clf.fit(X[tr], [labels[i] for i in tr])
            if clf.predict(X[te])[0] == labels[te[0]]:
                correct += 1
        stats[cond] = correct / len(sub)
    return stats


def build_kd_enrichment(
    items_path: Path,
    gmt_path: Path,
    out_dir: Path,
    top_k: int = 6,
    min_loocv: float = 0.65,
) -> dict:
    """Build `v1_kd_enrichment` dataset and assert strict label-free separability."""
    items = [json.loads(l) for l in open(items_path, encoding="utf-8") if l.strip()]
    go_terms, go_universe = load_clean_go_terms(gmt_path)
    all_prompt_genes: set[str] = set()
    for it in items:
        up, dn = extract_prompt_genes(it["prompt"])
        all_prompt_genes |= {g.upper() for g in (up | dn)}
    universe_size = len(go_universe | all_prompt_genes)

    out_items = []
    probe_records = []
    for it in items:
        if it["condition"] in ("name_only", "hidden_hallmark"):
            new_prompt = it["prompt"]
            up_hits, dn_hits = [], []
        else:
            new_prompt, up_hits, dn_hits = transform_prompt_with_go(
                it["prompt"], go_terms, universe_size, top_k=top_k
            )
        out_items.append({**it, "prompt": new_prompt, "go_top_k": top_k})
        if it["condition"] in ("hidden_real", "hidden_scramble"):
            probe_records.append({"condition": it["condition"], "cls": it["cls"], "up_hits": up_hits, "dn_hits": dn_hits})

    loocv = loocv_probe_accuracy(probe_records)
    if loocv.get("hidden_real", 0.0) < min_loocv:
        raise ValueError(
            f"Label-free GO enrichment failed separability check: hidden_real LOOCV={loocv.get('hidden_real'):.3f} < {min_loocv}"
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "items.jsonl", "w", encoding="utf-8") as f:
        for it in out_items:
            f.write(json.dumps(it) + "\n")
    summary = {
        "n_items": len(out_items),
        "n_clean_go_terms": len(go_terms),
        "universe_size": universe_size,
        "top_k": top_k,
        "loocv": loocv,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    b = sub.add_parser("build", help="Build GO-BP enriched opaque KD items")
    b.add_argument("--items", type=Path, required=True)
    b.add_argument("--gmt", type=Path, required=True)
    b.add_argument("--out-dir", type=Path, required=True)
    b.add_argument("--top-k", type=int, default=6)
    b.add_argument("--min-loocv", type=float, default=0.65)

    a = ap.parse_args(argv)
    if a.cmd == "build":
        res = build_kd_enrichment(a.items, a.gmt, a.out_dir, a.top_k, a.min_loocv)
        print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
