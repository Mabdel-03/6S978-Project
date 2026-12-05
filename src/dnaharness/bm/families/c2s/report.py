"""Helpers to print the c2s / cellwhisperer result tables as markdown (used to write results/bm/<family>/summary.md).

    python -m dnaharness.bm.families.c2s.report
"""
from __future__ import annotations

import pandas as pd

from dnaharness.bm.families.c2s import common as C


def f3(x):
    return "" if pd.isna(x) else f"{x:.3f}"


def ci3(v, lo, hi):
    return "" if pd.isna(v) else f"{v:.3f} [{lo:.3f}, {hi:.3f}]"


def c2s_tables():
    out = []
    res = C.results_dir()
    for m in ("c2s-27b", "c2s-2b"):
        p = res / f"{m}_accuracy.csv"
        if not p.exists():
            continue
        t = pd.read_csv(p)
        out.append(f"\n### {m}: accuracy (BioMirage parse_choice; 95% CI over cells)\n")
        conds = [c for c in ["wt", "shuf_order", "resample", "deg_strong_f1.0", "nondeg_matched_f1.0",
                             "deg_strong_f0.5", "nondeg_matched_f0.5"] if c in set(t.condition)]
        hdr = "| atlas | n | " + " | ".join(conds) + " |"
        out += [hdr, "|" + "---|" * (len(conds) + 2)]
        for at in C.ATLAS_ORDER + ["macro"]:
            g = t[t.atlas == at].set_index("condition")
            if g.empty:
                continue
            n = "" if at == "macro" else str(int(g.loc["wt", "n"])) if "wt" in g.index else ""
            cells = [ci3(g.loc[c, "acc"], g.loc[c, "ci_lo"], g.loc[c, "ci_hi"]) if c in g.index else "" for c in conds]
            out.append(f"| {at} | {n} | " + " | ".join(cells) + " |")
        out.append(f"\n{m}: paired contrasts (wt - condition; DEG-specific = matched non-DEG - strong DEG)\n")
        keys = [("wt-shuf_order", "wt - shuf_order"), ("wt-resample", "wt - resample"),
                ("wt-deg_strong_f1.0", "wt - deg_strong_f1.0"), ("wt-nondeg_matched_f1.0", "wt - nondeg_matched_f1.0"),
                ("degspec_f1.0", "DEG-specific f=1.0"), ("degspec_f0.5", "DEG-specific f=0.5")]
        out += ["| atlas | " + " | ".join(k[1] for k in keys) + " |", "|" + "---|" * (len(keys) + 1)]
        for at in C.ATLAS_ORDER + ["macro"]:
            g = t[t.atlas == at]
            cells = []
            for key, _ in keys:
                if at == "macro":
                    r = g[g.condition == key]
                    cells.append(ci3(r.acc.iat[0], r.ci_lo.iat[0], r.ci_hi.iat[0]) if len(r) else "")
                elif key.startswith("wt-"):
                    r = g[g.condition == key[3:]]
                    cells.append(ci3(r.delta_wt_minus.iat[0], r.d_lo.iat[0], r.d_hi.iat[0]) if len(r) else "")
                else:
                    lab = f"DEG-specific drop f={key.split('_f')[1]} (matched - strong)"
                    r = g[g.condition == lab]
                    cells.append(ci3(r.acc.iat[0], r.ci_lo.iat[0], r.ci_hi.iat[0]) if len(r) else "")
            out.append(f"| {at} | " + " | ".join(cells) + " |")
        cp = res / f"{m}_conflict.csv"
        if cp.exists():
            ct = pd.read_csv(cp)
            out.append(f"\n{m}: immune3 evidence conflict (cells the model annotates as A from the sentence alone)\n")
            out += ["| condition | n cells | pairs | follows cell sentence (A) | follows description (B) | neither |",
                    "|---|---|---|---|---|---|"]
            for r in ct.itertuples():
                out.append(f"| {r.condition} | {int(r.n)} | {'' if pd.isna(getattr(r, 'n_pairs', None)) else int(r.n_pairs)} | "
                           f"{ci3(r.follow_cell_A, getattr(r, 'A_lo', float('nan')), getattr(r, 'A_hi', float('nan')))} | "
                           f"{ci3(getattr(r, 'follow_text_B', float('nan')), getattr(r, 'B_lo', float('nan')), getattr(r, 'B_hi', float('nan')))} | "
                           f"{f3(getattr(r, 'neither', float('nan')))} |")
    pv = res / "probe_vs_model.csv"
    if pv.exists():
        p = pd.read_csv(pv)
        out.append("\n### Probes on the model's input vs the model, same eval cells (donor-disjoint probe)\n")
        out += ["| model | probe | scope | atlas | n | probe acc | model wt | model shuf_order | wt - shuf | probe - model |",
                "|---|---|---|---|---|---|---|---|---|---|"]
        for r in p[p.split == "donor-disjoint"].itertuples():
            out.append(f"| {r.model} | {r.feature} | {r.scope} | {r.atlas} | {r.n} | "
                       f"{ci3(r.probe_acc, r.probe_lo, r.probe_hi)} | {f3(r.model_wt)} | {f3(r.model_shuf)} | "
                       f"{ci3(r.wt_minus_shuf, r.ws_lo, r.ws_hi)} | {ci3(r.gap_probe_minus_model, r.gap_lo, r.gap_hi)} |")
    return "\n".join(out)


def cw_tables():
    res = C.results_dir("cellwhisperer")
    out = []
    p = res / "cellwhisperer_scores.csv"
    if p.exists():
        t = pd.read_csv(p)
        for metric, title in [("one_minus_ppl_quantile", "1 - perplexity quantile (representation-only prompt)"),
                              ("acc_ppl", "multiple-choice accuracy, lowest perplexity (paper's choice rule)"),
                              ("acc_sum", "multiple-choice accuracy, highest summed log-likelihood"),
                              ("acc_centred", "multiple-choice accuracy, per-label-centred per-token log-likelihood")]:
            g = t[t.metric == metric]
            if g.empty:
                continue
            conds = list(dict.fromkeys(g.condition))
            out.append(f"\n### {title}\n")
            out += ["| atlas | " + " | ".join(conds) + " |", "|" + "---|" * (len(conds) + 1)]
            for at in C.ATLAS_ORDER + ["macro"]:
                h = g[g.atlas == at].set_index("condition")
                if h.empty:
                    continue
                out.append(f"| {at} | " + " | ".join(ci3(h.loc[c, "value"], h.loc[c, "ci_lo"], h.loc[c, "ci_hi"])
                                                       if c in h.index else "" for c in conds) + " |")
    p = res / "cellwhisperer_conflict.csv"
    if p.exists():
        t = pd.read_csv(p)
        out.append("\n### Evidence conflicts: Z_CW of A + top-1,000 gene text of B (pairs passing the own-input gate)\n")
        out += ["| atlas | pairs (gated / formed) | conflicts | follows Z_CW | follows gene text | tie |", "|---|---|---|---|---|---|"]
        for r in t.itertuples():
            out.append(f"| {r.atlas} | {r.n_pairs_gated} / {r.n_pairs_total} | {r.n_conflicts} | "
                       f"{ci3(r.follow_cw, r.ci_lo, r.ci_hi)} | {f3(r.follow_text)} | {f3(r.tie)} |")
    p = res / "probe_vs_model.csv"
    if p.exists():
        t = pd.read_csv(p)
        out.append("\n### Probes (donor-disjoint) vs the chat model, same eval cells\n")
        cols = [c for c in ["model_wt_acc_sum", "model_wt_acc_centred", "model_wt_genes_acc_sum",
                            "model_wt_genes_acc_centred", "wt_minus_shuf_acc_centred", "wtg_minus_shufg_acc_centred"]
                if c in t.columns]
        out += ["| probe | atlas | n | probe acc | " + " | ".join(cols) + " |", "|" + "---|" * (len(cols) + 4)]
        for r in t.itertuples():
            out.append(f"| {r.feature} | {r.atlas} | {r.n} | {ci3(r.probe_donor, r.probe_lo, r.probe_hi)} | "
                       + " | ".join(f3(getattr(r, c)) for c in cols) + " |")
    return "\n".join(out)


if __name__ == "__main__":
    print(c2s_tables())
    print(cw_tables())
