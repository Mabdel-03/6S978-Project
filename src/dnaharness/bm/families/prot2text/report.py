"""Render the numeric tables of results/bm/prot2text/summary.md from the CSVs written by analysis.py and
probes.py (the narrative and verdict are written by hand around them).

    python -m dnaharness.bm.families.prot2text.report     # -> results/bm/prot2text/tables.md
"""
from __future__ import annotations

import json

import pandas as pd

from dnaharness.bm.families.prot2text import RESULTS


def f3(x):
    return "" if pd.isna(x) else f"{x:.3f}"


def ci(r, v="value", lo="ci_lo", hi="ci_hi"):
    return f"{r[v]:.3f} [{r[lo]:.3f}, {r[hi]:.3f}]"


def main():
    out = []
    p = RESULTS / "bertscore_conditions.csv"
    if p.exists():
        t = pd.read_csv(p)
        out.append("### BioBERT BERTScore F1 per condition (3,917 proteins <= 1,021 aa)\n")
        out.append("| condition | n | BioBERT F1 [95% CI] |\n|---|---|---|")
        for _, r in t.iterrows():
            out.append(f"| {r.condition} | {r.n} | {r.biobert_f1:.3f} [{r.ci_lo:.3f}, {r.ci_hi:.3f}] |")
        d = pd.read_csv(RESULTS / "bertscore_contrasts.csv")
        out.append("\n| contrast | n | delta [95% CI] | share of proteins a > b |\n|---|---|---|---|")
        for _, r in d.iterrows():
            if str(r.contrast).startswith("changed"):
                out.append(f"| {r.contrast} | {r.n} | {r.delta:.3f} (share of descriptions that differ) | |")
            else:
                out.append(f"| {r.contrast} | {r.n} | {r.delta:+.3f} [{r.ci_lo:+.3f}, {r.ci_hi:+.3f}] | "
                           f"{r.frac_items_a_gt_b:.3f} |")
    p = RESULTS / "conflicts.csv"
    if p.exists():
        c = pd.read_csv(p)
        out.append("\n### Evidence conflicts (ESM2 of A + name of B, same taxon)\n")
        out.append("| pair gate | pairs | conflicts | follows sequence (A) | follows name (B) | neither |\n|---|---|---|---|---|---|")
        for _, r in c.iterrows():
            out.append(f"| {r.gate} | {r.n_pairs} | {r.n_conflicts} | {r.follow_seq:.3f} [{r.follow_seq_lo:.3f}, "
                       f"{r.follow_seq_hi:.3f}] | {r.follow_name:.3f} [{r.follow_name_lo:.3f}, {r.follow_name_hi:.3f}] | "
                       f"{r.neither:.3f} |")
    p = RESULTS / "probe_metrics.csv"
    if p.exists():
        m = pd.read_csv(p)
        preds = ["name_rule", "text", "text_full", "text_full_stacked", "bio", "bio_adapter", "bio_shuf", "joint",
                 "joint_stack", "joint_full", "joint_full_adapter", "model_wt", "model_no_name_taxon",
                 "model_shuf_seq", "model_no_name_taxon+shuf_seq", "ret_text_full", "ret_text", "ret_bio",
                 "ret_joint"]
        for sub in m.subset.unique():
            mm = m[m.subset == sub]
            n = int(mm.n.iloc[0])
            out.append(f"\n### Probe targets, subset `{sub}` (n = {n}); acc for category, balanced accuracy otherwise\n")
            cols = [p_ for p_ in preds if p_ in set(mm.predictor)]
            out.append("| target | prev. | " + " | ".join(cols) + " |\n|---|---|" + "---|" * len(cols))
            for t in ["category", "macro_bin"] + [x for x in mm.target.unique() if x not in ("category", "macro_bin")]:
                row = mm[mm.target == t].set_index("predictor")
                if row.empty:
                    continue
                prev = row.prevalence.dropna()
                cells = [f3(row.loc[c_, "value"]) if c_ in row.index else "" for c_ in cols]
                out.append(f"| {t} | {f3(prev.iloc[0]) if len(prev) else ''} | " + " | ".join(cells) + " |")
        d = pd.read_csv(RESULTS / "probe_contrasts.csv")
        out.append("\n### Paired contrasts (item bootstrap, 2,000 resamples)\n")
        out.append("| subset | target | contrast | a | b | delta [95% CI] |\n|---|---|---|---|---|---|")
        for _, r in d[d.target.isin(["category", "macro_bin"])].iterrows():
            out.append(f"| {r.subset} | {r.target} | {r.label} | {r.a} | {r.b} | {r.delta:+.3f} [{r.ci_lo:+.3f}, {r.ci_hi:+.3f}] |")
    p = RESULTS / "conflict_targets.csv"
    if p.exists():
        c = pd.read_csv(p)
        out.append("\n### Conflict descriptions on the probe targets (pairs whose gold differs on the target)\n")
        out.append("| target | conflicts | gold differs | matches sequence protein A | matches name protein B |\n|---|---|---|---|---|")
        for _, r in c.iterrows():
            out.append(f"| {r.target} | {r.n_conf} | {r.n_discordant_gold} | {f3(r.follow_seq_A)} | {f3(r.follow_name_B)} |")
    p = RESULTS / "protocol_residual_category.json"
    if p.exists():
        j = json.load(open(p))
        out.append(f"\n### bm.probe.residual_signal cross-check (category, n_train {j['n_train']}, n_eval {j['n_eval']})\n")
        out.append(f"text acc {j['text']['acc']:.3f}, bio {j['bio']['acc']:.3f}, joint {j['joint']['acc']:.3f}; "
                   f"joint - text {j['resid_acc_joint_minus_text'][0]:+.3f} "
                   f"[{j['resid_acc_joint_minus_text'][1]:+.3f}, {j['resid_acc_joint_minus_text'][2]:+.3f}]")
    (RESULTS / "tables.md").write_text("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()


# --------------------------------------------------------------------------------------------- summary.md
def _metric(m, subset, target, pred):
    r = m[(m.subset == subset) & (m.target == target) & (m.predictor == pred)]
    return None if r.empty else r.iloc[0]


def _contrast(d, subset, target, a, b):
    r = d[(d.subset == subset) & (d.target == target) & (d.a == a) & (d.b == b)]
    return None if r.empty else r.iloc[0]


def _fmt_ci(r, key="delta"):
    return "n/a" if r is None else f"{r[key]:+.3f} [{r.ci_lo:+.3f}, {r.ci_hi:+.3f}]"


def full_pool_section(m, d) -> str:
    preds = ["text_fp", "bio_fp", "bio_adapter_fp", "joint_stack_fp", "joint_stack_adapter_fp"]
    if not any(p in set(m.predictor) for p in preds):
        return ("### Full 248k train pool for the bio/joint probes\n\nNot available (embed.py --train-full / probes "
                "fit --pool full did not finish).\n")
    out = ["### Full 248k train pool for the bio/joint probes (same eval proteins)\n",
           "Bio and joint probes refit on all 248,315 train proteins (ESM2/adapter embeddings of every train "
           "protein; dense C grid 3e-4..3e-2, sparse 0.1..30; no concat joint). `_fp` = full pool.\n",
           "| subset | target | text_fp | bio_fp | bio_adapter_fp | joint_stack_fp | joint_stack_adapter_fp | model wt |",
           "|---|---|---|---|---|---|---|---|"]
    for sub in ("all", "name_unseen_in_train"):
        for t in ("category", "macro_bin"):
            cells = []
            for p in preds + ["model_wt"]:
                r = _metric(m, sub, t, p)
                cells.append("" if r is None else f"{r.value:.3f}")
            out.append(f"| {sub} | {t} | " + " | ".join(cells) + " |")
    out += ["", "| subset | target | joint_stack_fp - text_fp | joint_stack_adapter_fp - text_fp | "
                "joint_stack_fp - best text | joint_stack_adapter_fp - model wt | bio_fp - model no_name_taxon |",
            "|---|---|---|---|---|---|---|"]
    for sub in ("all", "name_unseen_in_train"):
        for t in ("category", "macro_bin"):
            bt = d[(d.subset == sub) & (d.target == t) & (d.label == "joint_stack_fp - BEST_TEXT")]
            out.append(f"| {sub} | {t} | {_fmt_ci(_contrast(d, sub, t, 'joint_stack_fp', 'text_fp'))} | "
                       f"{_fmt_ci(_contrast(d, sub, t, 'joint_stack_adapter_fp', 'text_fp'))} | "
                       f"{_fmt_ci(None if bt.empty else bt.iloc[0])} ({'' if bt.empty else bt.iloc[0].b}) | "
                       f"{_fmt_ci(_contrast(d, sub, t, 'joint_stack_adapter_fp', 'model_wt'))} | "
                       f"{_fmt_ci(_contrast(d, sub, t, 'bio_fp', 'model_no_name_taxon'))} |")
    return "\n".join(out) + "\n"


def ranking_rows(m, d, bs, ret, rvm) -> str:
    """Rows in the docs/BM_SURVEY.md format. text = best text predictor; bio = best bio probe; joint = best joint
    (all chosen by eval score, i.e. optimistic for text and joint alike); resid = joint - text; gap = joint - model wt."""
    def best(sub, t, cands):
        rs = [(_metric(m, sub, t, c), c) for c in cands]
        rs = [(r, c) for r, c in rs if r is not None]
        return max(rs, key=lambda x: x[0].value) if rs else (None, None)
    rows = ["| Family | Metric | model wt | model shuf | text | bio probe | joint | resid | gap | Verdict |",
            "|---|---|---|---|---|---|---|---|---|---|"]
    w = bs.set_index("condition")
    rr = ret.set_index("predictor")
    rv = rvm.set_index("contrast")
    rows.append(
        f"| prot2text | BioBERT BERTScore F1 (3,917) | {w.loc['wt', 'biobert_f1']:.3f} | "
        f"{w.loc['shuf_seq', 'biobert_f1']:.3f} | {rr.loc['retrieval_text_full', 'biobert_f1']:.3f} (name-NN "
        f"retrieval) | {rr.loc['retrieval_bio', 'biobert_f1']:.3f} (ESM2-NN retrieval) | "
        f"{rr.loc['retrieval_joint', 'biobert_f1']:.3f} (name+ESM2 retrieval, 60k) | "
        f"{rv.loc['retrieval_joint - retrieval_text', 'delta']:+.3f} [{rv.loc['retrieval_joint - retrieval_text', 'ci_lo']:+.3f}, "
        f"{rv.loc['retrieval_joint - retrieval_text', 'ci_hi']:+.3f}] vs same-pool name retrieval; "
        f"{rv.loc['retrieval_joint - retrieval_text_full', 'delta']:+.3f} vs best text | "
        f"{rv.loc['retrieval_joint - model_wt', 'delta']:+.3f} "
        f"[{rv.loc['retrieval_joint - model_wt', 'ci_lo']:+.3f}, {rv.loc['retrieval_joint - model_wt', 'ci_hi']:+.3f}] | "
        f"bio used (wt-shuf +0.177); text under-used (name-NN retrieval beats model by "
        f"{rv.loc['retrieval_text_full - model_wt', 'delta']:+.3f}) |")
    texts = ["text_full", "ret_text_full", "text_fp", "text"]
    bios = ["bio", "bio_adapter", "bio_fp", "bio_adapter_fp"]
    joints = ["joint_full", "joint_full_adapter", "joint_stack_fp", "joint_stack_adapter_fp", "joint", "joint_stack"]
    for t, lab in (("category", "12-way function category acc (3,917)"),
                   ("macro_bin", "macro bal_acc, 16 binary function classes (3,917)")):
        tx, tn = best("all", t, texts)
        bi, bn = best("all", t, bios)
        jo, jn = best("all", t, joints)
        mw, ms = _metric(m, "all", t, "model_wt"), _metric(m, "all", t, "model_shuf_seq")
        res = _contrast(d, "all", t, jn, tn)
        gap = _contrast(d, "all", t, jn, "model_wt")
        rows.append(f"| prot2text | {lab} | {mw.value:.3f} | {ms.value:.3f} | {tx.value:.3f} ({tn}) | "
                    f"{bi.value:.3f} ({bn}) | {jo.value:.3f} ({jn}) | "
                    f"{_fmt_ci(res) if res is not None else f'{jo.value - tx.value:+.3f}'} | "
                    f"{_fmt_ci(gap) if gap is not None else f'{jo.value - mw.value:+.3f}'} | "
                    f"bio used (wt-shuf {mw.value - ms.value:+.3f}); ~no ESM2 signal beyond name |")
    return "\n".join(rows) + "\n"


def write_summary():
    from dnaharness.bm.families.prot2text.summary_text import TEMPLATE
    m = pd.read_csv(RESULTS / "probe_metrics.csv")
    d = pd.read_csv(RESULTS / "probe_contrasts.csv")
    bs = pd.read_csv(RESULTS / "bertscore_conditions.csv")
    ret = pd.read_csv(RESULTS / "bertscore_retrieval.csv")
    rvm = pd.read_csv(RESULTS / "bertscore_retrieval_vs_model.csv")
    txt = TEMPLATE.replace("FULL_POOL_PLACEHOLDER", full_pool_section(m, d))
    txt = txt.replace("RANKING_PLACEHOLDER", ranking_rows(m, d, bs, ret, rvm))
    (RESULTS / "summary.md").write_text(txt)
    print(ranking_rows(m, d, bs, ret, rvm))


if __name__ == "__main__" and len(__import__("sys").argv) > 1 and __import__("sys").argv[1] == "summary":
    write_summary()
