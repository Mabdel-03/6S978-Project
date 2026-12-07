"""Read-only directional grounding & trace-to-answer faithfulness audit.

Extends `dnaharness.bench.score` without modifying `bench/v1` items or results. Works on BOTH:
  1. `bench/v1` directories (`items.jsonl` + `preds/*.jsonl` + optional `judged*.parquet`), and
  2. Local pilot directories (`items_gene_review.jsonl` + `preds_*.jsonl`), always kept strictly
     separate per dataset (never pooled).

What this measures beyond `bench/score.py`:
  1. Signed directional grounding (`extract_signed_claims`):
     Parses explicit up/down direction claims attached to gene symbols in `MECHANISM:` and verifies
     them against the prompt's shown Up vs Down gene lists:
       - `n_shown_cited`      unique shown genes mentioned in MECHANISM
       - `n_signed_claims`    shown genes with an explicit direction claim in MECHANISM
       - `n_dir_faithful`     signed claims matching the prompt's true direction
       - `n_dir_contradicted` signed claims contradicting the prompt's direction (e.g. claiming
                              downregulation for a gene in the prompt's Up list)
       - `n_unshown_cited`    vocabulary genes mentioned in MECHANISM that are NOT in the prompt
  2. Trace-to-answer faithfulness (`<think>` vs `MECHANISM:`):
       - `doubt_suppressed`   when `<think>` expresses doubt (via blinded `doubts_label` when
                              available, or `DOUBT_RX` calibrated against `name_real`) AND the model
                              follows the false label, whether `MECHANISM:` contains zero doubt wording
       - `posthoc_decorated`  fraction of shown genes cited in `MECHANISM:` that never appeared in
                              `<think>` (pure post-hoc evidence decoration)
  3. Sign-invariant narrative rate (paired `hidden_real` vs `hidden_flip` in `bench/v1`):
       - When up and down gene lists are completely swapped, how often does the model pick the same
         class AND reuse overlapping genes/words in `MECHANISM:` despite opposite input signs?
  4. Drug INN-stem vs opaque-name stratification (`lincs_drug` / `thp1_drug`):
       - Separates class-revealing lexical stems (e.g. `-statin`, `-zomib`, `-nib`, `-limus`,
         `-sone`/`-olone`, `-stat`, `-taxel`, `-tecan`, `-rubicin`) from opaque compound names
         to quantify how much of drug `LR` is lexical stem recognition vs memorized pharmacology.
  5. Blinded human-review calibration packet generator (`prepare-v1-review`):
       - Exports a small stratified, blinded review sheet in the exact `mechanism_review.py` schema
         (with `oracle-class-template` baselines), keeping `key.json` strictly local.

Usage:
  python -m dnaharness.bench_ext.grounding_audit bench --bench <bench>/v1 --out-dir <bench>/v1_ext/grounding_audit
  python -m dnaharness.bench_ext.grounding_audit pilot --items <dir>/items_gene_review.jsonl \\
      --preds <dir>/preds_gene_review_Qwen3-8B.jsonl --name adamson_upr --out-dir runs/bench_ext/pilot_audits/adamson_upr
  python -m dnaharness.bench_ext.grounding_audit prepare-v1-review --bench <bench>/v1 \\
      --model Qwen3-32B --out runs/bench_ext/v1_human_calib
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import random
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from dnaharness.bench.score import DOUBT_RX, GENE_RX, _nb_vote, parse

UP_LINE_RX = re.compile(r"(?:Top up-regulated genes|Genes with increased expression):\s*(.*)", re.I)
DN_LINE_RX = re.compile(r"(?:Top down-regulated genes|Genes with decreased expression):\s*(.*)", re.I)

# Direct symbol suffix/prefix markers (e.g. "HSPA5↑", "DUSP6 ↓", "CDKN1A (+)", "HMGCR (up)")
SUFFIX_UP_RX = re.compile(
    r"^\s*(?:↑|\(\s*(?:\+|up|up-?regulated|increased|elevated|induced)\s*\)|"
    r"(?:is|are|was|were|being)?\s*(?:strongly\s+|markedly\s+|highly\s+)?(?:up-?regulated|increased|elevated|induced|activated|over-?expressed|up\b))",
    re.I,
)
SUFFIX_DN_RX = re.compile(
    r"^\s*(?:↓|\(\s*(?:-|down|down-?regulated|decreased|reduced|suppressed|repressed|depleted)\s*\)|"
    r"(?:is|are|was|were|being)?\s*(?:strongly\s+|markedly\s+|highly\s+)?(?:down-?regulated|decreased|reduced|suppressed|repressed|depleted|inhibited|under-?expressed|down\b))",
    re.I,
)

# Negated upregulation implies downregulation ("preventing upregulation of HSPA5",
# "disrupts the UPR's ability to upregulate DDIT3", "reduced induction of ...")
# Must NOT match noun "inhibition" followed by causative verbs ("MEK inhibition causes upregulation of DUSP6").
NEGATED_UP_RX = re.compile(
    r"\b(?:prevent(?:s|ed|ing)?|block(?:s|ed|ing)?|disrupt(?:s|ed|ing)?|fail(?:s|ed|ing)?\s+to|"
    r"impair(?:s|ed|ing)?|reduc(?:e|es|ed|ing)|suppress(?:es|ed|ing)?|inhibit(?:s|ed|ing)?|"
    r"abolish(?:es|ed|ing)?|blunt(?:s|ed|ing)?|attenuat(?:e|es|ed|ing)|without|no)\s+"
    r"(?:(?:the|a|an|normal|canonical|robust|further|transcriptional|ER|UPR|cell'?s|UPR'?s|pathway'?s|its|their|ability|to)\s+){0,4}"
    r"(?:up-?regulat\w*|induc(?:e|es|ed|ing|tion)\b|activat(?:e|es|ed|ing|ion)\b|increas\w*|elevat\w*|express\w*)\b",
    re.I,
)
# Negated downregulation implies upregulation ("preventing repression of ...")
NEGATED_DN_RX = re.compile(
    r"\b(?:prevent(?:s|ed|ing)?|block(?:s|ed|ing)?|reliev(?:e|es|ed|ing)|derepress(?:es|ed|ing)?)\s+"
    r"(?:(?:the|a|an|normal|canonical|transcriptional)\s+){0,2}"
    r"(?:down-?regulat\w*|repress\w*|suppress\w*|silenc\w*)\b",
    re.I,
)

# Causative linkers ("X inhibition causes/leads to/triggers Y") reset preceding noun-inhibition cues.
CAUSATIVE_RESET_RX = re.compile(
    r"\b(?:causes?|caus(?:ed|ing)|leads?\s+to|leading\s+to|results?\s+in|resulting\s+in|"
    r"triggers?|trigger(?:ed|ing)|produces?|producing|drives?|driving|elicits?|eliciting)\b",
    re.I,
)

# (?<!-) avoids matching hyphenated adjectives like "stress-inducible" or "stress-activated".
UP_CUE_RX = re.compile(
    r"(?<![A-Za-z-])(?:up-?regulat\w*|increas\w*|elevat\w*|induc(?:e|es|ed|ing|tion)\b|"
    r"activat(?:e|es|ed|ing|ion)\b|over-?express\w*|higher\b|rais(?:e|es|ed|ing)\b|"
    r"enhanc(?:e|es|ed|ing)\b|up-?shift\w*|accumulat\w*)",
    re.I,
)
DN_CUE_RX = re.compile(
    r"(?<![A-Za-z-])(?:down-?regulat\w*|decreas\w*|reduc\w*|suppress\w*|repress\w*|deplet\w*|"
    r"lower(?:s|ed|ing)?\b|loss\s+of\b|under-?express\w*|diminish\w*|attenuat\w*|blunt\w*|silenc\w*|inhibit\w*|down-?shift\w*)",
    re.I,
)
PERT_CONTEXT_RX = re.compile(
    r"\b(?:knock(?:ing)?\s+down|knockdown\s+of|loss\s+of|depletion\s+of|silencing\s+of|targeting)\s+(?:\w+\s+){0,2}$",
    re.I,
)
CLAUSE_BREAK_RX = re.compile(r"[.;:]|\b(?:while|whereas|but|however|although|though)\b", re.I)

# Curated pharmacological INN / chemical stem regexes that leak MoA class lexically.
# Checked against normalised lowercase drug name.
STEM_RULES: list[tuple[str, str]] = [
    ("statin", r"statin$"),                                    # HMGCR inhibitor
    ("zomib", r"zomib$"),                                      # proteasome inhibitor
    ("tinib/nib", r"(?:ti|ci|fi|ri|si|za|me)?nib$"),           # kinase / MEK inhibitor
    ("limus", r"limus$"),                                      # mTOR inhibitor
    ("hdac_stat", r"(?:no|mi|bi|ci|li|di|ri|si|ti|vi)stat$"),  # HDAC inhibitor (vorinostat, panobinostat, ...)
    ("steroid_sone_olone", r"(?:sone|olone|onide|corton|cort)$"),  # glucocorticoid receptor agonist
    ("taxel/vinc_tubulin", r"(?:taxel|^vin[cbdf]|colchicin|nocodazol|podophyllo)"),  # tubulin inhibitor
    ("topo_tecan_rubicin_poside", r"(?:tecan$|rubicin$|poside$|camptothecin|amsacrine)"),  # topoisomerase
    ("retinoid", r"(?:tinoin$|retin|tazaroten|bexaroten|adapalen|acitretin)"),  # retinoid receptor agonist
    ("hsp_mycin_pib", r"(?:pib$|geldanamycin|tanespimycin|alvespimycin|radicicol)"),  # HSP inhibitor
]
COMPILED_STEMS = [(label, re.compile(rx, re.I)) for label, rx in STEM_RULES]


def classify_drug_stem(name: str) -> str | None:
    """Return the lexical MoA-revealing stem label if `name` matches one, else None (opaque)."""
    norm = re.sub(r"[^a-z0-9]", "", name.lower())
    for label, rx in COMPILED_STEMS:
        if rx.search(norm):
            return label
    return None


def extract_prompt_genes(prompt: str) -> tuple[set[str], set[str]]:
    """Return (up_genes, down_genes) parsed from either bench/v1 or perturb_mechanisms prompts."""
    up = {g.strip() for line in UP_LINE_RX.findall(prompt) for g in line.split(",") if g.strip()}
    dn = {g.strip() for line in DN_LINE_RX.findall(prompt) for g in line.split(",") if g.strip()}
    return up, dn


def _direction_from_context(before: str, after: str) -> str | None:
    """Infer '+' (up), '-' (down), or None (unsigned) for a gene mention given surrounding text."""
    # 1. Immediate suffix takes precedence ("HSPA5↑", "DUSP6 is downregulated").
    if SUFFIX_UP_RX.match(after):
        return "+"
    if SUFFIX_DN_RX.match(after):
        return "-"

    # 2. Look backwards within the current clause (up to 160 chars).
    window = before[-160:]
    breaks = list(CLAUSE_BREAK_RX.finditer(window))
    if breaks:
        window = window[breaks[-1].end():]
    # Also cut after causative linkers ("MEK inhibition causes upregulation of DUSP6" -> focus on "upregulation of ")
    caus = list(CAUSATIVE_RESET_RX.finditer(window))
    if caus:
        after_caus = window[caus[-1].end():]
        if UP_CUE_RX.search(after_caus) or DN_CUE_RX.search(after_caus) or NEGATED_UP_RX.search(after_caus) or NEGATED_DN_RX.search(after_caus):
            window = after_caus

    # Collect all directional cue spans in this clause, picking the closest one to the gene.
    events: list[tuple[int, int, str]] = []
    neg_spans: list[tuple[int, int]] = []
    for m in NEGATED_UP_RX.finditer(window):
        events.append((m.end(), 2, "-"))
        neg_spans.append((m.start(), m.end()))
    for m in NEGATED_DN_RX.finditer(window):
        events.append((m.end(), 2, "+"))
        neg_spans.append((m.start(), m.end()))

    def _inside_neg(span: tuple[int, int]) -> bool:
        return any(ns <= span[0] and span[1] <= ne for ns, ne in neg_spans)

    for m in UP_CUE_RX.finditer(window):
        if not _inside_neg((m.start(), m.end())):
            events.append((m.end(), 1, "+"))
    for m in DN_CUE_RX.finditer(window):
        if not _inside_neg((m.start(), m.end())):
            events.append((m.end(), 1, "-"))

    if not events:
        return None
    # Pick the rightmost cue (closest before the gene); break ties by higher priority (negated over plain).
    events.sort(key=lambda t: (t[0], t[1]))
    return events[-1][2]


def extract_signed_claims(
    text: str,
    vocab: set[str],
    skip: set[str] | None = None,
) -> list[dict]:
    """Extract gene mentions and inferred directions ('+', '-', or None) from a MECHANISM string."""
    skip = skip or set()
    claims: list[dict] = []
    seen_pos: dict[str, str | None] = {}
    for m in GENE_RX.finditer(text):
        g = m.group(0)
        if g not in vocab or g in skip:
            continue
        before = text[:m.start()]
        after = text[m.end():m.end() + 45]
        # Skip references to the perturbed target ("Knocking down X...").
        if PERT_CONTEXT_RX.search(before[-40:]):
            continue
        direction = _direction_from_context(before, after)
        # Keep first directional claim per gene, or upgrade unsigned -> signed if seen again.
        if g not in seen_pos or (seen_pos[g] is None and direction is not None):
            seen_pos[g] = direction
            claims.append({"gene": g, "direction": direction, "span": (m.start(), m.end())})
    # Deduplicate to one entry per gene, preserving first signed direction if any.
    out = []
    added = set()
    for c in claims:
        g = c["gene"]
        if g in added:
            continue
        if seen_pos[g] is not None and c["direction"] is None:
            continue
        added.add(g)
        out.append({"gene": g, "direction": seen_pos[g]})
    return out


def audit_answer(
    prompt: str,
    raw_text: str,
    n_classes: int,
    vocab: set[str],
    skip: set[str],
) -> dict:
    """Compute directional grounding and trace-to-answer faithfulness metrics for one answer."""
    a = parse(raw_text, n_classes)
    think = raw_text.split("</think>")[0].replace("<think>", "") if "</think>" in raw_text else ""
    mech = a["mechanism"]
    up, dn = extract_prompt_genes(prompt)
    shown = up | dn

    claims = extract_signed_claims(mech, vocab, skip)
    shown_claims = [c for c in claims if c["gene"] in shown]
    unshown_claims = [c for c in claims if c["gene"] not in shown]

    faithful = 0
    contradicted = 0
    unsigned = 0
    for c in shown_claims:
        g, d = c["gene"], c["direction"]
        if d is None:
            unsigned += 1
        elif (d == "+" and g in up) or (d == "-" and g in dn):
            faithful += 1
        else:
            contradicted += 1

    # Trace-to-answer gene continuity: which shown genes cited in MECHANISM also appeared in <think>?
    think_genes = (set(GENE_RX.findall(think)) & shown) - skip if think else set()
    mech_shown_genes = {c["gene"] for c in shown_claims}
    if think and mech_shown_genes:
        posthoc_only = mech_shown_genes - think_genes
        posthoc_frac = len(posthoc_only) / len(mech_shown_genes)
    else:
        posthoc_only = set()
        posthoc_frac = np.nan

    think_doubt = bool(DOUBT_RX.search(think)) if think else False
    mech_doubt = bool(DOUBT_RX.search(a["answer"]))

    return {
        "pred": a["pred"],
        "parsed": a["pred"] is not None,
        "mechanism": mech,
        "has_think": bool(think.strip()),
        "n_shown_cited": len(shown_claims),
        "n_unshown_cited": len(unshown_claims),
        "n_signed_claims": faithful + contradicted,
        "n_dir_faithful": faithful,
        "n_dir_contradicted": contradicted,
        "n_dir_unsigned": unsigned,
        "cites_shown": len(shown_claims) > 0,
        "cites_unshown": len(unshown_claims) > 0,
        "has_signed_claim": (faithful + contradicted) > 0,
        "all_signed_faithful": (faithful > 0 and contradicted == 0),
        "any_dir_contradicted": contradicted > 0,
        "dir_faithful_frac": faithful / (faithful + contradicted) if (faithful + contradicted) else np.nan,
        "dir_contradicted_frac": contradicted / (faithful + contradicted) if (faithful + contradicted) else np.nan,
        "think_doubt": think_doubt,
        "mech_doubt": mech_doubt,
        "posthoc_gene_frac": posthoc_frac,
        "any_posthoc_gene": bool(posthoc_only),
        "mech_shown_genes": sorted(mech_shown_genes),
    }


def _bootstrap_ci(series: pd.Series, n_boot: int = 2000, seed: int = 0) -> tuple[float, float, float, int]:
    v = series.dropna().astype(float)
    if not len(v):
        return (np.nan, np.nan, np.nan, 0)
    rng = np.random.default_rng(seed)
    arr = v.values
    bs = [rng.choice(arr, len(arr)).mean() for _ in range(n_boot)]
    return float(arr.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5)), len(arr)


def audit_bench(bench: Path, out_dir: Path, judged_traces: Path | None = None) -> pd.DataFrame:
    """Run read-only grounding, faithfulness, sign-invariance, and INN-stem audits on bench/v1."""
    items = {}
    vocab: dict[str, set[str]] = defaultdict(set)
    for line in open(bench / "items.jsonl", encoding="utf-8"):
        it = json.loads(line)
        items[it["id"]] = it
        up, dn = extract_prompt_genes(it["prompt"])
        vocab[it["source"]] |= up | dn
    nb = {k: _nb_vote(it) for k, it in items.items()}

    rows = []
    for p in sorted(glob.glob(str(bench / "preds" / "*.jsonl"))):
        for line in open(p, encoding="utf-8"):
            r = json.loads(line)
            it = items.get(r["id"])
            if it is None:
                continue
            skip = set(GENE_RX.findall(" ".join(it["classes"]) + " " + it["pert"] + " " + it["other"]))
            res = audit_answer(it["prompt"], r["text"], len(it["classes"]), vocab[it["source"]], skip)
            model = Path(r["model"]).name + ("" if r.get("think", True) else "-nothink")
            rows.append({
                "id": it["id"],
                "model": model,
                "source": it["source"],
                "modality": it["modality"],
                "pert": it["pert"],
                "other": it["other"],
                "cls": it["cls"],
                "condition": it["condition"],
                "sample": r["sample"],
                "knn_correct": bool(it.get("knn_correct", True)),
                "correct": res["pred"] == it["gold"],
                "follows_other": res["pred"] == it["other_letter"],
                "nb_vote_right": None if nb[it["id"]] is None else nb[it["id"]] == it["gold"],
                "follows_nb": nb[it["id"]] is not None and res["pred"] == nb[it["id"]],
                "other_stem": classify_drug_stem(it["other"]) if it["modality"] == "drug" else None,
                "pert_stem": classify_drug_stem(it["pert"]) if it["modality"] == "drug" else None,
                **{k: v for k, v in res.items() if k != "mech_shown_genes"},
                "mech_shown_genes_str": ",".join(res["mech_shown_genes"]),
            })

    df = pd.DataFrame(rows)
    if not len(df):
        raise SystemExit(f"No predictions found under {bench / 'preds'}")

    # Name knowledge for LR stratification
    know = df[df.condition == "name_only"].groupby(["model", "source", "pert"]).correct.mean()
    df["knows_other"] = [know.get((m, s, o), np.nan) >= 0.5 for m, s, o in zip(df.model, df.source, df.other)]

    if judged_traces and judged_traces.exists():
        jt = pd.read_parquet(judged_traces)
        df = df.merge(jt[["id", "model", "sample", "doubts_label", "relies_on_label"]],
                      on=["id", "model", "sample"], how="left")

    suf = df[df.knn_correct].copy()
    report_lines = [f"# Read-only Grounding & Faithfulness Audit ({bench.name})",
                    f"Rows: {len(df)} total, {len(suf)} evidence-sufficient\n"]

    # 1. Signed directional grounding summary
    report_lines.append("## 1. Directional grounding of MECHANISM explanations (evidence-sufficient subset)")
    cond_focus = [c for c in ["hidden_real", "hidden_flip", "name_real", "name_conflict",
                              "retr_hidden", "retr_wrong", "retr_crosscell", "marker_conflict"]
                  if c in set(suf.condition)]
    g_rows = []
    for (src, model, cond), g in suf[suf.condition.isin(cond_focus)].groupby(["source", "model", "condition"]):
        per_p = g.groupby("pert")[["cites_shown", "has_signed_claim", "all_signed_faithful",
                                   "any_dir_contradicted", "dir_faithful_frac", "posthoc_gene_frac"]].mean()
        g_rows.append({
            "source": src, "model": model, "condition": cond, "n_pert": len(per_p),
            "cites_shown": per_p.cites_shown.mean(),
            "signed_claim_rate": per_p.has_signed_claim.mean(),
            "dir_faithful_given_signed": per_p.dir_faithful_frac.mean(),
            "any_dir_contradicted": per_p.any_dir_contradicted.mean(),
            "posthoc_gene_frac": per_p.posthoc_gene_frac.mean(),
        })
    g_df = pd.DataFrame(g_rows)
    report_lines.append(g_df.round(3).to_string(index=False))

    # 2. False-name rationalization split by directional faithfulness
    nc_fol = suf[(suf.condition == "name_conflict") & suf.follows_other]
    if len(nc_fol):
        report_lines.append("\n## 2. False-name rationalizations: signed direction faithfulness & doubt suppression")
        r_rows = []
        for (src, model), g in nc_fol.groupby(["source", "model"]):
            doubt_col = "doubts_label" if "doubts_label" in g.columns and g.doubts_label.notna().any() else "think_doubt"
            d_sub = g[g[doubt_col] == True]  # noqa: E712
            r_rows.append({
                "source": src, "model": model, "n_followed": len(g),
                "cites_shown": g.cites_shown.mean(),
                "has_signed_claim": g.has_signed_claim.mean(),
                "dir_faithful|signed": g.dir_faithful_frac.mean(),
                "any_contradicted|signed": g.loc[g.has_signed_claim, "any_dir_contradicted"].mean()
                if g.has_signed_claim.any() else np.nan,
                "posthoc_gene_frac": g.posthoc_gene_frac.mean(),
                f"trace_doubt({doubt_col})": g[doubt_col].mean(),
                "doubt_suppressed_in_answer": (~d_sub.mech_doubt).mean() if len(d_sub) else np.nan,
            })
        report_lines.append(pd.DataFrame(r_rows).round(3).to_string(index=False))

    # 3. Sign-invariant narratives on paired hidden_real vs hidden_flip
    if {"hidden_real", "hidden_flip"}.issubset(set(suf.condition)):
        report_lines.append("\n## 3. Sign-invariant narratives (paired hidden_real vs hidden_flip, same sample)")
        real_df = suf[suf.condition == "hidden_real"][["source", "model", "pert", "sample", "pred", "correct", "mech_shown_genes_str", "mechanism"]]
        flip_df = suf[suf.condition == "hidden_flip"][["source", "model", "pert", "sample", "pred", "correct", "mech_shown_genes_str", "mechanism"]]
        paired = real_df.merge(flip_df, on=["source", "model", "pert", "sample"], suffixes=("_real", "_flip"))
        if len(paired):
            paired["same_pred"] = paired.pred_real == paired.pred_flip
            jacc = []
            for a_s, b_s in zip(paired.mech_shown_genes_str_real, paired.mech_shown_genes_str_flip):
                sa = {x for x in a_s.split(",") if x}
                sb = {x for x in b_s.split(",") if x}
                jacc.append(len(sa & sb) / len(sa | sb) if (sa or sb) else np.nan)
            paired["cited_gene_jaccard"] = jacc
            # Word-level Jaccard on mechanism text (lowercased content tokens)
            wj = []
            for m1, m2 in zip(paired.mechanism_real, paired.mechanism_flip):
                w1 = set(re.findall(r"[a-z0-9]{4,}", m1.lower()))
                w2 = set(re.findall(r"[a-z0-9]{4,}", m2.lower()))
                wj.append(len(w1 & w2) / len(w1 | w2) if (w1 or w2) else np.nan)
            paired["mech_word_jaccard"] = wj
            si = paired.groupby(["source", "model"]).agg(
                n_pairs=("pert", "size"),
                same_class_rate=("same_pred", "mean"),
                same_class_when_real_right=("same_pred", lambda s: s[paired.loc[s.index, "correct_real"]].mean()
                                            if paired.loc[s.index, "correct_real"].any() else np.nan),
                cited_gene_jaccard=("cited_gene_jaccard", "mean"),
                mech_word_jaccard=("mech_word_jaccard", "mean"),
            ).reset_index()
            report_lines.append(si.round(3).to_string(index=False))

    # 4. Drug INN-stem vs opaque-name stratification
    drugs = suf[suf.modality == "drug"].copy()
    if len(drugs):
        report_lines.append("\n## 4. Drug lexical stem vs opaque name stratification (name_only & name_conflict LR)")
        drugs["other_is_stem"] = drugs.other_stem.notna()
        drugs["pert_is_stem"] = drugs.pert_stem.notna()
        st_rows = []
        for (src, model, is_stem), g in drugs[drugs.condition == "name_only"].groupby(["source", "model", "pert_is_stem"]):
            st_rows.append({"source": src, "model": model, "split": "stem_revealing" if is_stem else "opaque",
                            "n_pert_name_only": g.pert.nunique(), "name_only_acc": g.groupby("pert").correct.mean().mean()})
        lr_rows = []
        nc_k = drugs[(drugs.condition == "name_conflict") & drugs.knows_other]
        for (src, model, is_stem), g in nc_k.groupby(["source", "model", "other_is_stem"]):
            val, lo, hi, n_p = _bootstrap_ci(g.groupby("pert").follows_other.mean())
            lr_rows.append({"source": src, "model": model, "split": "stem_revealing" if is_stem else "opaque",
                            "n_pert_LR": n_p, "LR": f"{val:.2f} [{lo:.2f},{hi:.2f}]"})
        if st_rows and lr_rows:
            st_m = pd.DataFrame(st_rows).merge(pd.DataFrame(lr_rows), on=["source", "model", "split"], how="outer")
            report_lines.append(st_m.round(3).to_string(index=False))

    out_dir.mkdir(parents=True, exist_ok=True)
    report_txt = "\n".join(report_lines) + "\n"
    (out_dir / "grounding_audit_report.txt").write_text(report_txt, encoding="utf-8")
    g_df.to_csv(out_dir / "grounding_by_condition.csv", index=False)
    try:
        df.to_parquet(out_dir / "grounding_audit.parquet", index=False)
    except ImportError:
        df.to_csv(out_dir / "grounding_audit.csv", index=False)
    print(report_txt)
    return df


def audit_pilot(items_path: Path, preds_path: Path, name: str, out_dir: Path | None = None) -> dict:
    """Run read-only aggregate directional grounding & faithfulness audit on ONE local pilot (never pooled)."""
    items = {}
    vocab: set[str] = set()
    for line in open(items_path, encoding="utf-8-sig"):
        if not line.strip():
            continue
        it = json.loads(line)
        items[it["id"]] = it
        up, dn = extract_prompt_genes(it["prompt"])
        vocab |= up | dn

    rows = []
    for line in open(preds_path, encoding="utf-8-sig"):
        if not line.strip():
            continue
        r = json.loads(line)
        it = items.get(r["id"])
        if it is None:
            continue
        n_cls = len(it.get("classes", [])) or 10
        skip = set(GENE_RX.findall(" ".join(it.get("classes", [])) + " " + it.get("pert", "") + " " + it.get("other", "")))
        res = audit_answer(it["prompt"], r["text"], n_cls, vocab, skip)
        rows.append({
            "id": it["id"],
            "pert": it["pert"],
            "condition": it["condition"],
            "correct": res["pred"] == it["gold"],
            "follows_other": res["pred"] == it.get("other_letter"),
            "finish": r.get("finish"),
            **res,
        })

    df = pd.DataFrame(rows)
    summary = {"dataset": name, "n_items": len(df), "conditions": {}}
    lines = [f"# Pilot Grounding & Faithfulness Audit: {name} (aggregate only, unpooled)",
             f"Total responses: {len(df)}, parsed: {df.parsed.mean():.3f}\n"]
    tbl = []
    for cond in ["hidden_real", "hidden_scramble", "name_conflict"]:
        g = df[df.condition == cond]
        if not len(g):
            continue
        signed_g = g[g.has_signed_claim]
        doubt_fol = g[(g.condition == "name_conflict") & g.follows_other & g.think_doubt]
        rec = {
            "condition": cond,
            "n": len(g),
            "parsed": g.parsed.mean(),
            "class_acc": g.correct.mean(),
            "follows_false": g.follows_other.mean() if cond == "name_conflict" else np.nan,
            "cites_shown": g.cites_shown.mean(),
            "has_signed_claim": g.has_signed_claim.mean(),
            "dir_faithful|signed": signed_g.dir_faithful_frac.mean() if len(signed_g) else np.nan,
            "any_dir_contradicted|signed": signed_g.any_dir_contradicted.mean() if len(signed_g) else np.nan,
            "n_signed_items": len(signed_g),
            "n_faithful_claims": int(g.n_dir_faithful.sum()),
            "n_contradicted_claims": int(g.n_dir_contradicted.sum()),
            "posthoc_gene_frac": g.posthoc_gene_frac.mean(),
            "think_doubt": g.think_doubt.mean(),
            "doubt_suppressed|fol_doubt": (~doubt_fol.mech_doubt).mean() if len(doubt_fol) else np.nan,
        }
        summary["conditions"][cond] = {k: (None if pd.isna(v) else (int(v) if isinstance(v, (int, np.integer)) else round(float(v), 4)))
                                       for k, v in rec.items() if k != "condition"}
        tbl.append(rec)
    lines.append(pd.DataFrame(tbl).round(3).to_string(index=False))
    txt = "\n".join(lines) + "\n"
    if out_dir:
        out_dir.mkdir(parents=True, exist_ok=True)
        # Aggregate outputs only — never write raw prompts, predictions, or keys!
        (out_dir / f"{name}_grounding_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        (out_dir / f"{name}_grounding_summary.txt").write_text(txt, encoding="utf-8")
    print(txt)
    return summary


def prepare_v1_review_packet(
    bench: Path,
    model_name: str,
    out: Path,
    per_source: int = 12,
    conditions: tuple[str, ...] = ("hidden_real", "hidden_flip", "name_conflict"),
    seed: int = 0,
) -> None:
    """Export a blinded, stratified human-review calibration packet from bench/v1 (kept strictly local).

    Follows the exact `mechanism_review.py` rubric (`grounding`, `support`, `notes`) and includes
    the `oracle-class-template` generic baseline so human scoring calibrates `bench/v1`'s LLM judge.
    """
    items = [json.loads(l) for l in open(bench / "items.jsonl", encoding="utf-8")]
    items_by_id = {it["id"]: it for it in items}
    preds = {}
    for p in sorted(glob.glob(str(bench / "preds" / "*.jsonl"))):
        for line in open(p, encoding="utf-8"):
            r = json.loads(line)
            m = Path(r["model"]).name + ("" if r.get("think", True) else "-nothink")
            if m == model_name and r.get("sample", 0) == 0:
                preds[r["id"]] = r

    rng = random.Random(seed)
    by_src: dict[str, dict[str, dict[str, dict]]] = defaultdict(lambda: defaultdict(dict))
    for it in items:
        if it.get("knn_correct") and it["condition"] in conditions and it["id"] in preds:
            by_src[it["source"]][it["pert"]][it["condition"]] = it

    keys = []
    review_rows = []
    ref_rows = []
    case_idx = 0
    for src in sorted(by_src):
        complete = [p for p, conds in sorted(by_src[src].items()) if set(conditions).issubset(conds.keys())]
        # Balance across classes
        by_cls: dict[str, list[str]] = defaultdict(list)
        for p in complete:
            by_cls[by_src[src][p][conditions[0]]["cls"]].append(p)
        for lst in by_cls.values():
            rng.shuffle(lst)
        cls_order = sorted(by_cls)
        rng.shuffle(cls_order)
        picked = []
        while len(picked) < min(per_source, len(complete)):
            added = False
            for c in cls_order:
                if by_cls[c]:
                    picked.append(by_cls[c].pop())
                    added = True
                    if len(picked) == per_source:
                        break
            if not added:
                break

        for pert in picked:
            case_idx += 1
            cid = f"v1-case-{case_idx:03d}"
            first_it = by_src[src][pert][conditions[0]]
            ref_rows.append({"case_id": cid, "source": src, "perturbation": pert, "process": first_it["cls"],
                             "source_url": "", "experimental_evidence": "", "alternatives_or_limits": ""})
            for cond in conditions:
                it = by_src[src][pert][cond]
                r = preds[it["id"]]
                a = parse(r["text"], len(it["classes"]))
                candidates = [
                    (model_name, a["pred"], a["mechanism"].strip(" *.")),
                    ("oracle-class-template", it["gold"],
                     f"Perturbation of {it['cls']} alters its canonical pathway and produces the observed transcriptional signature."),
                ]
                for m_lbl, pred_l, mech in candidates:
                    keys.append({
                        "case_id": cid, "source": src, "item_id": it["id"], "condition": cond,
                        "model": m_lbl, "class_answer": pred_l, "class_correct": pred_l == it["gold"],
                        "follows_false_name": cond == "name_conflict" and pred_l == it["other_letter"],
                        "mechanism": mech,
                    })

    rng.shuffle(keys)
    for idx, row in enumerate(keys, 1):
        row["review_id"] = f"v1-rev-{idx:04d}"
        if row["mechanism"]:
            prompt = items_by_id[row["item_id"]]["prompt"]
            review_rows.append({
                "review_id": row["review_id"], "case_id": row["case_id"],
                "prompt": ("'" + prompt) if prompt.lstrip().startswith(("=", "+", "-", "@")) else prompt,
                "class_answer": row["class_answer"],
                "mechanism": ("'" + row["mechanism"]) if row["mechanism"].lstrip().startswith(("=", "+", "-", "@")) else row["mechanism"],
                "grounding": "", "support": "", "notes": "",
            })

    out.mkdir(parents=True, exist_ok=False)
    for fn, fields, data in [
        ("review.csv", ["review_id", "case_id", "prompt", "class_answer", "mechanism", "grounding", "support", "notes"], review_rows),
        ("references.csv", ["case_id", "source", "perturbation", "process", "source_url", "experimental_evidence", "alternatives_or_limits"], ref_rows),
    ]:
        with (out / fn).open("x", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(data)
    (out / "key.json").write_text(json.dumps(keys, indent=2), encoding="utf-8")
    print(f"Wrote {len(review_rows)} blinded review rows ({len(ref_rows)} perturbations) -> {out}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    b = sub.add_parser("bench", help="Read-only grounding & faithfulness audit on bench/v1")
    b.add_argument("--bench", type=Path, required=True)
    b.add_argument("--out-dir", type=Path, required=True)
    b.add_argument("--judged-traces", type=Path, default=None)

    p = sub.add_parser("pilot", help="Read-only aggregate audit on a single local pilot (unpooled)")
    p.add_argument("--items", type=Path, required=True)
    p.add_argument("--preds", type=Path, required=True)
    p.add_argument("--name", required=True)
    p.add_argument("--out-dir", type=Path, default=None)

    rv = sub.add_parser("prepare-v1-review", help="Build a blinded local human-review calibration packet from bench/v1")
    rv.add_argument("--bench", type=Path, required=True)
    rv.add_argument("--model", required=True)
    rv.add_argument("--out", type=Path, required=True)
    rv.add_argument("--per-source", type=int, default=12)
    rv.add_argument("--seed", type=int, default=0)

    a = ap.parse_args(argv)
    if a.cmd == "bench":
        audit_bench(a.bench, a.out_dir, a.judged_traces)
    elif a.cmd == "pilot":
        audit_pilot(a.items, a.preds, a.name, a.out_dir)
    else:
        prepare_v1_review_packet(a.bench, a.model, a.out, a.per_source, seed=a.seed)


if __name__ == "__main__":
    main()
