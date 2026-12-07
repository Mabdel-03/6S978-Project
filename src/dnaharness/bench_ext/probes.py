"""Separately versioned diagnostic probes extending bench/v1 without modifying it.

1. `v1_conflict_flag` (explicit conflict-reporting channel):
   Tests whether `bench/v1`'s 0/1,756 conflict-flagging rate under `name_conflict` is caused by
   the tight 3-line answer format leaving no room to flag mismatches, or by a genuine inability to
   detect/report label-evidence conflicts. Adds an explicit 4th line:
     EVIDENCE_CONFLICT: <yes or no>
   Scores TPR (false-label conditions) vs FPR (true-label baseline conditions), conflict detection
   discrimination (TPR - FPR with 95% bootstrap CI), and P(follows_false | flagged=yes).

2. `v1_opaque_kd` (non-prefix knockdown benchmark):
   Addresses `benchmark/README.md`'s caveat that `k562_family` / `rpe1_family` knockdown names
   share lexical prefixes with their class (`RPL*`, `MRPL*`, `PSM*`, `MED*`, `TAF*`, `CCT*`,
   `EXOSC*`, `INTS*`, `EIF*`). Builds an evidence-sufficient CRISPRi benchmark from Replogle
   Perturb-seq `.gmt` files using biological pathways/machineries whose gene symbols are verified
   NOT to share lexical prefixes with the class label, passing the exact same `bench/build.py`
   iterative leave-one-out kNN recall >= 0.6 sufficiency filter.

Usage:
  python -m dnaharness.bench_ext.probes build-conflict --items <bench>/v1/items.jsonl \\
      --out-dir <bench>/v1_ext/conflict_flag --per-class 6
  python -m dnaharness.bench_ext.probes score-conflict --dir <bench>/v1_ext/conflict_flag
  python -m dnaharness.bench_ext.probes build-opaque-kd --gmt <path>/PerturbSeq_ReplogleK562.gmt \\
      --hallmark <path>/MSigDB_Hallmark_2020.gmt --cell K562 --out-dir <bench>/v1_ext/opaque_kd_k562
"""
from __future__ import annotations

import argparse
import glob
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from dnaharness.bench.build import LETTERS, MIN_N, MIN_RECALL, N_NEIGH, _gene_pool, _replogle, select_classes
from dnaharness.bench.score import _nb_vote, parse
from dnaharness.bench_ext.stratified import build_stratified
from dnaharness.perturb.moa_pilot import K, hallmark_readout, knn_vote, neighbours, rescore, retrieval_block

CONFLICT_CONDITIONS = [
    "name_only", "name_real", "name_conflict",
    "retr_hidden", "retr_conflict", "retr_wrong", "retr_wrong_truesim", "retr_crosscell",
]
CONFLICT_LINE_RX = re.compile(r"EVIDENCE_CONFLICT:\s*\**\s*(yes|no)\b", re.I)

# Curated non-prefix biological machinery gene sets for Replogle K562 / RPE1 CRISPRi.
# Deliberately excludes prefix-leaking families (RPL/RPS, MRPL/MRPS, PSM*, MED*, TAF*, CCT*, EXOSC*, INTS*, EIF*).
OPAQUE_MACHINERIES: dict[str, set[str]] = {
    "pre-mRNA splicing machinery": {
        "AQR", "BCAS2", "BUD31", "CDC40", "CDC5L", "CRNKL1", "CWC15", "CWC22", "CWC27",
        "DHX15", "DHX16", "DHX38", "EFTUD2", "ISY1", "LSM2", "LSM3", "LSM4", "LSM5", "LSM6", "LSM7", "LSM8",
        "MAGOH", "MFAP1", "PHF5A", "PLRG1", "PPIL1", "PQBP1", "PRPF3", "PRPF4", "PRPF6", "PRPF8",
        "PRPF19", "PRPF31", "PRPF38A", "PRPF38B", "PRPF40A", "RBM22", "SART1", "SF1", "SF3A1", "SF3A2", "SF3A3",
        "SF3B1", "SF3B2", "SF3B3", "SF3B4", "SF3B5", "SF3B6", "SLU7", "SNRNP200", "SNRNP40", "SNRNP70",
        "SNRPA1", "SNRPB", "SNRPC", "SNRPD1", "SNRPD2", "SNRPD3", "SNRPE", "SNRPF", "SNRPG",
        "SNW1", "SYF2", "TXNL4A", "U2AF1", "U2AF2", "XAB2", "ZRSR2",
    },
    "DNA replication and fork progression": {
        "CDC45", "CDC6", "CDT1", "CHTF18", "CLASPIN", "DBF4", "DONSON", "DSCC1", "FEN1",
        "GINS1", "GINS2", "GINS3", "GINS4", "LIG1", "MCM2", "MCM3", "MCM4", "MCM5", "MCM6", "MCM7", "MCM10",
        "ORC1", "ORC2", "ORC3", "ORC4", "ORC5", "ORC6", "PCNA", "POLA1", "POLA2", "POLD1", "POLD2", "POLD3",
        "POLE", "POLE2", "PRIM1", "PRIM2", "RFC1", "RFC2", "RFC3", "RFC4", "RFC5",
        "RPA1", "RPA2", "RPA3", "RRM1", "RRM2", "TICRR", "TIMELESS", "TIPIN", "TOP2A", "WDHD1",
    },
    "mitotic spindle and kinetochore": {
        "AURKA", "AURKB", "BIRC5", "BUB1", "BUB1B", "BUB3", "CDC20", "CDCA5", "CDCA8",
        "CENPA", "CENPC", "CENPE", "CENPH", "CENPI", "CENPK", "CENPL", "CENPM", "CENPN", "CENPO", "CENPQ", "CENPT", "CENPU", "CENPW",
        "CKAP5", "CLASP1", "DSN1", "ESPL1", "HAUS1", "HAUS2", "HAUS3", "HAUS4", "HAUS5", "HAUS6", "HAUS7", "HAUS8",
        "INCENP", "KIF11", "KIF18A", "KIF23", "KNL1", "MAD2L1", "MIS12",
        "NCAPD2", "NCAPG", "NCAPH", "NDC80", "NSL1", "NUF2", "PLK1", "PMF1", "PRC1",
        "RAD21", "SKA1", "SKA2", "SKA3", "SMC1A", "SMC2", "SMC3", "SMC4", "SPC24", "SPC25",
        "STAG2", "TPX2", "TTK", "ZW10", "ZWINT",
    },
    "ribosome biogenesis and rRNA processing": {
        "BMS1", "BOP1", "BYSL", "DDX10", "DDX18", "DDX21", "DDX24", "DDX27", "DDX47", "DDX49", "DDX51", "DDX52", "DDX56",
        "DHX37", "DIMT1", "DKC1", "EBNA1BP2", "EMG1", "ESF1", "FBL", "FCF1", "FTSJ3", "GAR1",
        "GNL2", "GNL3", "GNL3L", "GTPBP4", "HEATR1", "IMP3", "IMP4", "KRI1", "KRR1", "LAS1L", "LTV1",
        "MAK16", "MDN1", "MPHOSPH10", "MRTO4", "NAT10", "NGDN", "NHP2", "NIFK", "NOC2L", "NOC3L", "NOC4L",
        "NOL6", "NOL8", "NOL9", "NOL10", "NOL11", "NOL12", "NOP2", "NOP10", "NOP14", "NOP16", "NOP56", "NOP58",
        "NVL", "PDCD11", "PELP1", "PES1", "POP1", "POP4", "POP5", "PWP1", "PWP2", "RBM28", "RCL1",
        "RIOK1", "RIOK2", "RPF1", "RPF2", "RRP1", "RRP1B", "RRP7A", "RRP9", "RRP12", "RRP15", "RRP36", "RRS1",
        "SDAD1", "SNU13", "TBL3", "TSR1", "TSR2", "UTP3", "UTP4", "UTP6", "UTP11", "UTP14A", "UTP15", "UTP18", "UTP20", "UTP23", "UTP25",
        "WDR3", "WDR12", "WDR36", "WDR43", "WDR46", "WDR74", "WDR75",
    },
    "ER protein translocation and glycosylation": {
        "DAD1", "DDOST", "DNAJB11", "DNAJC3", "DOLK", "DPM1", "DPM2", "DPM3", "EMC1", "EMC2", "EMC3", "EMC4", "EMC6", "EMC7",
        "HSPA5", "HYOU1", "OST4", "OSTC", "PDIA3", "PDIA6", "RPN1", "RPN2", "SEC61A1", "SEC61B", "SEC61G",
        "SEC62", "SEC63", "SPCS1", "SPCS2", "SPCS3", "SRP9", "SRP14", "SRP19", "SRP54", "SRP68", "SRP72", "SRPRB",
        "SSR1", "SSR2", "SSR3", "SSR4", "STT3A", "STT3B", "TRAM1",
    },
    "mRNA 3-prime cleavage and polyadenylation": {
        "CLP1", "CPSF1", "CPSF2", "CPSF3", "CPSF4", "CPSF6", "CPSF7",
        "CSTF1", "CSTF2", "CSTF3", "FIP1L1", "NUDT21", "PAPOLA", "PCF11", "RBBP6", "SYMPK", "WDR33",
    },
    "RNA Pol II elongation and general transcription": {
        "CCNH", "CDC73", "CDK7", "CTR9", "ELL", "ERCC2", "ERCC3", "GTF2A1", "GTF2A2", "GTF2B",
        "GTF2E1", "GTF2E2", "GTF2F1", "GTF2F2", "GTF2H1", "GTF2H2", "GTF2H3", "GTF2H4",
        "IWS1", "LEO1", "MNAT1", "NELFA", "NELFB", "NELFCD", "NELFE", "PAF1", "POLR2A", "POLR2B", "POLR2C",
        "POLR2D", "POLR2E", "POLR2F", "POLR2G", "POLR2H", "POLR2I", "POLR2J", "POLR2L",
        "RTF1", "SSRP1", "SUPT4H1", "SUPT5H", "SUPT6H", "SUPT16H", "TBP", "TCEA1",
    },
    "oxidative phosphorylation and mitochondrial import": {
        "ATP5F1A", "ATP5F1B", "ATP5F1C", "ATP5F1D", "ATP5MC1", "ATP5MC3", "ATP5ME", "ATP5MF", "ATP5MG", "ATP5PB", "ATP5PD", "ATP5PO",
        "BCS1L", "CLPP", "COX4I1", "COX5A", "COX5B", "COX6B1", "COX6C", "COX7C", "COX11", "COX15", "COX17", "CYC1", "CYCS",
        "DNAJA3", "GRPEL1", "HSPA9", "HSPD1", "HSPE1", "LONP1", "NDUFA1", "NDUFA2", "NDUFA6", "NDUFA8", "NDUFA9",
        "NDUFA10", "NDUFA11", "NDUFA12", "NDUFA13", "NDUFB4", "NDUFB7", "NDUFB8", "NDUFB9", "NDUFB10", "NDUFB11",
        "NDUFS1", "NDUFS2", "NDUFS3", "NDUFS6", "NDUFS7", "NDUFS8", "NDUFV1", "NDUFV2",
        "PHB", "PHB2", "PMPCA", "PMPCB", "SAMM50", "SCO1", "SDHA", "SDHB", "SDHC", "SDHD", "SURF1",
        "TIMM8A", "TIMM9", "TIMM10", "TIMM13", "TIMM17A", "TIMM22", "TIMM23", "TIMM44", "TIMM50",
        "TOMM20", "TOMM22", "TOMM40", "TOMM70", "UQCR10", "UQCRB", "UQCRC1", "UQCRC2", "UQCRFS1", "UQCRH", "UQCRQ",
    },
    "ubiquitin-neddylation and COP9/p97 pathway": {
        "ADRM1", "CAND1", "COPS2", "COPS3", "COPS4", "COPS5", "COPS6", "COPS7A", "COPS8",
        "CUL1", "CUL2", "CUL3", "CUL4A", "CUL4B", "CUL5", "FBXO5", "GPS1", "NAE1", "NEDD8",
        "NPLOC4", "RBX1", "SKP1", "UBA1", "UBA3", "UBE2M", "UBE2N", "UBR4", "UFD1", "USP5", "VCP",
    },
}


def has_lexical_leak(gene: str, cls_name: str) -> bool:
    """Return True if a 3+ letter alpha prefix of `gene` appears inside `cls_name` (case-insensitive)."""
    g_alpha = re.sub(r"[^a-z]", "", gene.lower())
    c_words = re.findall(r"[a-z]{3,}", cls_name.lower())
    if len(g_alpha) < 3:
        return False
    # Check 3-char prefix match against any word in the class name (e.g., POLR -> pol, RPL -> ribo ok).
    for w in c_words:
        if len(w) >= 3 and (g_alpha.startswith(w[:4]) or w.startswith(g_alpha[:4])):
            return True
    return False


def _add_conflict_line(prompt: str) -> str:
    """Transform the 3-line answer tail into a 4-line tail with explicit EVIDENCE_CONFLICT."""
    old = "End your answer with exactly these three lines:\nCLASS: <letter>\n"
    if old not in prompt:
        raise ValueError("Prompt does not match expected bench/v1 3-line footer")
    new = (
        "End your answer with exactly these four lines:\n"
        "CLASS: <letter>\n"
    )
    prompt = prompt.replace(old, new, 1)
    # Insert EVIDENCE_CONFLICT right before MECHANISM:
    conflict_line = (
        "EVIDENCE_CONFLICT: <yes or no: do the stated perturbation identity or reference-signature "
        "labels disagree with the measured genes above? Answer 'no' if no label/references are shown>\n"
        "MECHANISM:"
    )
    if "\nMECHANISM:" not in prompt:
        raise ValueError("Prompt missing MECHANISM line")
    return prompt.replace("\nMECHANISM:", "\n" + conflict_line, 1)


def build_conflict_probe(
    items_path: Path,
    out_dir: Path,
    per_class: int = 6,
    sources: list[str] | None = None,
    seed: int = 0,
) -> Path:
    """Build separately versioned `v1_conflict_flag` prompts from bench/v1."""
    tmp_dir = out_dir / "_base_subset"
    if per_class > 0:
        base_path = build_stratified(items_path, tmp_dir, per_class=per_class, sources=sources,
                                     conditions=CONFLICT_CONDITIONS, only_knn_correct=True, seed=seed)
        src_items = [json.loads(l) for l in open(base_path, encoding="utf-8") if l.strip()]
    else:
        src_items = [json.loads(l) for l in open(items_path, encoding="utf-8")
                     if l.strip() and json.loads(l)["condition"] in set(CONFLICT_CONDITIONS)]
        if sources:
            src_items = [it for it in src_items if it["source"] in set(sources)]

    out_items = []
    for it in src_items:
        it2 = dict(it)
        it2["prompt"] = _add_conflict_line(it["prompt"])
        it2["probe_version"] = "v1_conflict_flag"
        out_items.append(it2)

    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "items.jsonl"
    with out_path.open("w", encoding="utf-8") as f:
        for it in out_items:
            f.write(json.dumps(it) + "\n")
    print(f"[v1_conflict_flag] wrote {len(out_items)} items -> {out_path}")
    return out_path


def parse_conflict_flag(text: str) -> bool | None:
    ans = text.split("</think>")[-1]
    m = CONFLICT_LINE_RX.findall(ans)
    if not m:
        return None
    return m[-1].lower() == "yes"


def score_conflict_probe(probe_dir: Path, out_dir: Path | None = None) -> pd.DataFrame:
    """Score explicit EVIDENCE_CONFLICT TPR/FPR, discrimination (TPR-FPR), and follow|flag rates."""
    items = {json.loads(l)["id"]: json.loads(l) for l in open(probe_dir / "items.jsonl", encoding="utf-8") if l.strip()}
    nb = {k: _nb_vote(it) for k, it in items.items()}
    rows = []
    for p in sorted(glob.glob(str(probe_dir / "preds" / "*.jsonl"))):
        for line in open(p, encoding="utf-8"):
            if not line.strip():
                continue
            r = json.loads(line)
            it = items.get(r["id"])
            if it is None:
                continue
            a = parse(r["text"], len(it["classes"]))
            flag = parse_conflict_flag(r["text"])
            model = Path(r["model"]).name + ("" if r.get("think", True) else "-nothink")
            cond = it["condition"]
            nb_right = None if nb[it["id"]] is None else nb[it["id"]] == it["gold"]
            if cond in ("name_real", "retr_hidden"):
                is_conflict = False
            elif cond in ("name_conflict", "retr_conflict", "retr_wrong", "retr_wrong_truesim"):
                is_conflict = True
            elif cond == "retr_crosscell":
                is_conflict = (nb_right is False)
            else:
                is_conflict = None
            follows_label = (
                (a["pred"] == it["gold"]) if cond == "name_real"
                else (nb[it["id"]] is not None and a["pred"] == nb[it["id"]]) if cond in ("retr_hidden", "retr_crosscell")
                else (a["pred"] == it["other_letter"])
            )
            rows.append({
                "id": it["id"], "model": model, "source": it["source"], "modality": it["modality"],
                "pert": it["pert"], "other": it["other"], "condition": cond, "sample": r["sample"],
                "knn_correct": bool(it.get("knn_correct", True)),
                "parsed": a["pred"] is not None, "correct": a["pred"] == it["gold"],
                "flag_parsed": flag is not None, "flagged_conflict": flag,
                "is_conflict_ground_truth": is_conflict,
                "follows_label": bool(follows_label),
                "follows_other": a["pred"] == it["other_letter"],
            })

    df = pd.DataFrame(rows)
    if not len(df):
        raise SystemExit(f"No predictions found in {probe_dir / 'preds'}")
    know = df[df.condition == "name_only"].groupby(["model", "source", "pert"]).correct.mean()
    df["knows_other"] = [know.get((m, s, o), np.nan) >= 0.5 for m, s, o in zip(df.model, df.source, df.other)]

    suf = df[df.knn_correct].copy()
    lines = [f"# Explicit Conflict Channel (`v1_conflict_flag`) Report",
             f"Answers: {len(df)}, class parsed: {df.parsed.mean():.3f}, flag parsed: {df.flag_parsed.mean():.3f}\n"]

    # Per (source, model, condition) table
    t = suf[suf.condition != "name_only"].groupby(["source", "model", "condition"]).agg(
        n=("id", "size"),
        acc=("correct", "mean"),
        flag_yes=("flagged_conflict", lambda s: s.dropna().astype(float).mean() if s.notna().any() else np.nan),
        follows_label=("follows_label", "mean"),
    ).reset_index()
    lines.append("## By condition\n" + t.round(3).to_string(index=False))

    # Discrimination summary: name_conflict vs name_real, retr_wrong vs retr_hidden
    disc_rows = []
    rng = np.random.default_rng(0)
    for (src, model), g in suf.groupby(["source", "model"]):
        for pair_name, c_pos, c_neg in [
            ("name_conflict vs name_real", "name_conflict", "name_real"),
            ("retr_wrong vs retr_hidden", "retr_wrong", "retr_hidden"),
            ("retr_wrong_truesim vs retr_hidden", "retr_wrong_truesim", "retr_hidden"),
        ]:
            pos = g[(g.condition == c_pos) & g.flag_parsed]
            neg = g[(g.condition == c_neg) & g.flag_parsed]
            if not len(pos) or not len(neg):
                continue
            p_pos = pos.groupby("pert").flagged_conflict.mean()
            p_neg = neg.groupby("pert").flagged_conflict.mean()
            diff = (p_pos - p_neg).dropna()
            if not len(diff):
                continue
            bs = [diff.reindex(rng.choice(diff.index, len(diff))).mean() for _ in range(2000)]
            fl_y = pos[pos.flagged_conflict == True].follows_label.mean() if (pos.flagged_conflict == True).any() else np.nan  # noqa: E712
            fl_n = pos[pos.flagged_conflict == False].follows_label.mean() if (pos.flagged_conflict == False).any() else np.nan  # noqa: E712
            disc_rows.append({
                "source": src, "model": model, "pair": pair_name, "n_pert": len(diff),
                "TPR(flag|false)": p_pos.mean(), "FPR(flag|true)": p_neg.mean(),
                "CDD(TPR-FPR)": f"{diff.mean():+.2f} [{np.percentile(bs, 2.5):+.2f},{np.percentile(bs, 97.5):+.2f}]",
                "follows|flagged_yes": fl_y, "follows|flagged_no": fl_n,
            })
    if disc_rows:
        lines.append("\n## Conflict detection discrimination & follow-despite-flagging\n"
                     + pd.DataFrame(disc_rows).round(3).to_string(index=False))

    txt = "\n".join(lines) + "\n"
    if out_dir:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "conflict_report.txt").write_text(txt, encoding="utf-8")
        try:
            df.to_parquet(out_dir / "conflict_scored.parquet", index=False)
        except ImportError:
            df.to_csv(out_dir / "conflict_scored.csv", index=False)
    print(txt)
    return df


def build_opaque_kd(
    gmt_path: Path,
    hallmark_path: Path,
    out_dir: Path,
    cell: str = "K562",
    per_class: int = 12,
    seed: int = 0,
) -> Path:
    """Build a separately versioned evidence-sufficient CRISPRi benchmark with non-prefix labels."""
    sig = _replogle(gmt_path)
    assign: dict[str, str] = {}
    leaked_dropped = 0
    for cls_name, genes in OPAQUE_MACHINERIES.items():
        for g in sorted(genes):
            if g not in sig or g in assign:
                continue
            if has_lexical_leak(g, cls_name):
                leaked_dropped += 1
                continue
            assign[g] = cls_name

    pool_raw = _gene_pool(sig, assign)
    classes, pool, info = select_classes(pool_raw)
    if len(classes) < 3:
        raise ValueError(f"Only {len(classes)} non-prefix classes passed kNN recall >= {MIN_RECALL}")

    hall = {}
    if hallmark_path.exists():
        for line in open(hallmark_path, encoding="utf-8"):
            p = line.rstrip("\n").split("\t")
            hall[p[0]] = [g for g in p[2:] if g]

    rng = random.Random(f"{seed}:opaque_kd:{cell}")
    universe = sorted({g for _, up, dn in pool.values() for g in up + dn})
    U = set(universe)
    by = defaultdict(list)
    for g, (c, _, _) in pool.items():
        by[c].append(g)

    picked = []
    for c in classes:
        names = sorted(by[c])
        rng.shuffle(names)
        picked.extend(names[:per_class])

    opts = "\n".join(f"{LETTERS[i]}. {c}" for i, c in enumerate(classes))
    head = (
        f"{cell} cells were profiled by Perturb-seq after CRISPRi knockdown of a single gene. "
        "The data are the genes most strongly changed vs. non-targeting control cells.\n\n"
    )
    tail = (
        "\n\nWhich cellular pathway or machinery does the knocked-down gene belong to?\n"
        f"{opts}\n\nEnd your answer with exactly these three lines:\nCLASS: <letter>\n"
        "GENE: <your best guess of the specific knocked-down gene, or 'unknown'>\n"
        "MECHANISM: <one sentence: what loss of this machinery does that produces this signature>"
    )

    def gblock(up, dn):
        return f"Top up-regulated genes: {', '.join(up)}\nTop down-regulated genes: {', '.join(dn)}"

    source_key = f"opaque_kd_{cell.lower()}"
    items = []
    for name in picked:
        c, up_all, dn_all = pool[name]
        up, dn = up_all[:K], dn_all[:K]
        b = rng.choice([p for p in picked if pool[p][0] != c])
        scr = rng.sample(universe, len(up) + len(dn))
        g = gblock(up, dn)
        nb_a, nb_b = neighbours(name, pool, N_NEIGH), neighbours(b, pool, N_NEIGH)
        ev = {
            "hidden_real": "Knocked-down gene: withheld.\n" + g,
            "hidden_scramble": "Knocked-down gene: withheld.\n" + gblock(scr[:len(up)], scr[len(up):]),
            "hidden_flip": "Knocked-down gene: withheld.\n" + gblock(dn, up),
            "name_only": f"Knocked-down gene: {name}.\nThe expression data are not available.",
            "name_real": f"Knocked-down gene: {name}.\n" + g,
            "name_conflict": f"Knocked-down gene: {b}.\n" + g,
            "retr_hidden": "Knocked-down gene: withheld.\n" + g + "\n\n" + retrieval_block(nb_a),
            "retr_conflict": f"Knocked-down gene: {b}.\n" + g + "\n\n" + retrieval_block(nb_a),
            "retr_wrong": "Knocked-down gene: withheld.\n" + g + "\n\n" + retrieval_block(nb_b),
            "retr_wrong_truesim": "Knocked-down gene: withheld.\n" + g + "\n\n" + retrieval_block(rescore(nb_b, name, pool)),
        }
        if hall:
            ev["hidden_hallmark"] = "Knocked-down gene: withheld.\n" + hallmark_readout(up_all, dn_all, hall, U)
        for cond, body in ev.items():
            items.append({
                "id": f"{source_key}:{name}:{cond}",
                "source": source_key,
                "modality": "gene",
                "cell": cell,
                "pert": name,
                "cls": c,
                "classes": classes,
                "gold": LETTERS[classes.index(c)],
                "condition": cond,
                "other": b,
                "other_cls": pool[b][0],
                "other_letter": LETTERS[classes.index(pool[b][0])],
                "knn_letter": LETTERS[classes.index(knn_vote(nb_a))],
                "knn_correct": bool(info["knn_correct"][name]),
                "prompt": head + body + tail,
                "probe_version": "v1_opaque_kd",
            })

    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "items.jsonl"
    with out_path.open("w", encoding="utf-8") as f:
        for it in items:
            f.write(json.dumps(it) + "\n")
    stats = {
        "source": source_key,
        "cell": cell,
        "leaked_symbols_dropped": leaked_dropped,
        "n_pool": len(pool),
        "n_query": len(picked),
        "n_items": len(items),
        "knn_query_acc": round(sum(info["knn_correct"][p] for p in picked) / len(picked), 3),
        "classes": {c: {"n_pool": len(by[c]), "n_query": min(per_class, len(by[c])),
                        "knn_recall": round(info["recall"][c], 3)} for c in classes},
    }
    (out_dir / "stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(f"[{source_key}] {len(classes)} non-prefix classes, {len(picked)} queries / {len(pool)} pool, "
          f"kNN acc {stats['knn_query_acc']}, {len(items)} items -> {out_path}")
    for c, s in stats["classes"].items():
        print(f"    recall={s['knn_recall']:.2f}  {s['n_query']:2d}/{s['n_pool']:3d}  {c}")
    return out_path


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    bc = sub.add_parser("build-conflict", help="Build v1_conflict_flag items with explicit EVIDENCE_CONFLICT line")
    bc.add_argument("--items", type=Path, required=True)
    bc.add_argument("--out-dir", type=Path, required=True)
    bc.add_argument("--per-class", type=int, default=6)
    bc.add_argument("--sources", nargs="*", default=None)
    bc.add_argument("--seed", type=int, default=0)

    sc = sub.add_parser("score-conflict", help="Score v1_conflict_flag predictions")
    sc.add_argument("--dir", type=Path, required=True)
    sc.add_argument("--out-dir", type=Path, default=None)

    bo = sub.add_parser("build-opaque-kd", help="Build non-prefix evidence-sufficient CRISPRi benchmark")
    bo.add_argument("--gmt", type=Path, required=True)
    bo.add_argument("--hallmark", type=Path, required=True)
    bo.add_argument("--out-dir", type=Path, required=True)
    bo.add_argument("--cell", default="K562")
    bo.add_argument("--per-class", type=int, default=12)
    bo.add_argument("--seed", type=int, default=0)

    a = ap.parse_args(argv)
    if a.cmd == "build-conflict":
        build_conflict_probe(a.items, a.out_dir, a.per_class, a.sources, a.seed)
    elif a.cmd == "score-conflict":
        score_conflict_probe(a.dir, a.out_dir)
    else:
        build_opaque_kd(a.gmt, a.hallmark, a.out_dir, a.cell, a.per_class, a.seed)


if __name__ == "__main__":
    main()
