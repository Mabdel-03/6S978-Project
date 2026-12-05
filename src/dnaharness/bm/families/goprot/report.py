"""Render the bm-goprot result tables (markdown) from results/bm/goprot/*.csv, for summary.md.

    python -m dnaharness.bm.families.goprot.report > results/bm/goprot/tables.md
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from dnaharness.bm.families.goprot import common as G  # noqa: E402

RES = G.RESULTS


def f3(x):
    return "" if pd.isna(x) else f"{x:.3f}"


def ci(lo, hi):
    return "" if pd.isna(lo) else f"[{lo:.3f}, {hi:.3f}]"


def sgn(x):
    return "" if pd.isna(x) else f"{x:+.3f}"


def fmax_md(model):
    p = RES / f"{model}.fmax.csv"
    if not p.exists():
        return ""
    t = pd.read_csv(p)
    out = [f"\n**{model}: IA-weighted F_max (cafaeval), protein bootstrap 95% CI; paired delta vs wt**\n",
           "| subset | condition | n | F_max (w) | 95% CI | delta vs wt | 95% CI | MF | BP | CC |",
           "|---|---|---|---|---|---|---|---|---|---|"]
    for r in t.itertuples():
        out.append(f"| {r.subset} | {r.condition} | {r.n} | {f3(r.fmax_w)} | {ci(r.ci_lo, r.ci_hi)} | "
                   f"{sgn(r.delta_vs_wt)} | {ci(r.delta_lo, r.delta_hi)} | {f3(getattr(r, 'fmax_w_MF', None))} | "
                   f"{f3(getattr(r, 'fmax_w_BP', None))} | {f3(getattr(r, 'fmax_w_CC', None))} |")
    return "\n".join(out)


def text_md():
    p = RES / "text_baselines.fmax.csv"
    if not p.exists():
        return ""
    t = pd.read_csv(p)
    out = ["\n**Text inputs used directly as the prediction (same scorer)**\n",
           "| subset | predictor | n | F_max (w) | 95% CI | MF | BP | CC |", "|---|---|---|---|---|---|---|---|"]
    for r in t.itertuples():
        out.append(f"| {r.subset} | {r.condition} | {r.n} | {f3(r.fmax_w)} | {ci(r.ci_lo, r.ci_hi)} | "
                   f"{f3(r.fmax_w_MF)} | {f3(r.fmax_w_BP)} | {f3(r.fmax_w_CC)} |")
    return "\n".join(out)


def change_md(model):
    p = RES / f"{model}.change.csv"
    if not p.exists():
        return ""
    t = pd.read_csv(p)
    out = [f"\n**{model}: share of proteins whose emitted GO set changes vs wt**\n",
           "| subset | condition | n | GO set changed | 95% CI | mean Jaccard |", "|---|---|---|---|---|---|"]
    for r in t.itertuples():
        out.append(f"| {r.subset} | {r.condition} | {r.n} | {f3(r.go_set_changed)} | {ci(r.changed_lo, r.changed_hi)} | "
                   f"{f3(r.mean_jaccard)} |")
    return "\n".join(out)


def property_md(models):
    pf = RES / "probe_family.csv"
    if not pf.exists():
        return ""
    t = pd.read_csv(pf)
    keep = ["text: InterPro2GO rule", "text: GO-GPT rule", "text probe", "bio raw_all_mean", "bio rl_all_mean",
            "bio raw_body_meanmax", "joint raw_all_mean", "joint rl_all_mean", "joint raw_body_meanmax",
            "text probe [inner-CV C]", "bio raw_all_mean [inner-CV C]", "joint raw_all_mean [inner-CV C]"]
    keep += [a for a in t.arm.unique() if ":" in a]
    out = ["\n**Within-family property AUROC (BioMirage B.3.2 protocol; families averaged, family-bootstrap CI)**\n",
           "| arm | enzyme activity | organelle targeting | DNA binding | pooled (3 properties) |",
           "|---|---|---|---|---|"]
    for arm in keep:
        s = t[t.arm == arm].set_index("property")
        if s.empty:
            continue
        cells = []
        for p in G.PROPERTY_CATS + ["ALL"]:
            cells.append(f"{f3(s.within_family_auroc.get(p))} {ci(s.ci_lo.get(p), s.ci_hi.get(p))}" if p in s.index
                         else "")
        out.append(f"| {arm} | " + " | ".join(cells) + " |")
    nfam = t[t.arm == "bio raw_all_mean"].set_index("property").n_families
    out.append("| (families with both labels) | " + " | ".join(str(nfam.get(p, "")) for p in G.PROPERTY_CATS + ["ALL"])
               + " |")
    d = RES / "probe_family_deltas.csv"
    if d.exists():
        dd = pd.read_csv(d)
        out += ["\n**Paired per-family differences (family bootstrap 95% CI)**\n",
                "| property | arm | minus | delta | 95% CI | families |", "|---|---|---|---|---|---|"]
        for r in dd.itertuples():
            out.append(f"| {r.property} | {r.arm} | {r.minus} | {sgn(r.delta)} | {ci(r.ci_lo, r.ci_hi)} | {r.n_families} |")
    return "\n".join(out)


def conflicts_md(model):
    p = RES / f"{model}.conflicts.csv"
    if not p.exists():
        return ""
    t = pd.read_csv(p)
    out = [f"\n**{model}: evidence conflicts on gated pairs (ESM3 + organism from A; text channel(s) from B)**\n",
           "| group | conflict | gated pairs / all | conflicts | follows ESM3 source (A) | follows text source (B) | neither |",
           "|---|---|---|---|---|---|---|"]
    for r in t.itertuples():
        out.append(f"| {r.group} | {r.condition} | {r.n_pairs}/{r.n_pairs_total} | {r.n_conflicts} | "
                   f"{f3(r.follow_esm3)} {ci(r.follow_esm3_lo, r.follow_esm3_hi)} | "
                   f"{f3(r.follow_text)} {ci(r.follow_text_lo, r.follow_text_hi)} | {f3(r.neither)} |")
    return "\n".join(out)


def go_probe_md():
    p = RES / "probe_go.csv"
    if not p.exists():
        return ""
    t = pd.read_csv(p)
    out = ["\n**Per-term GO probes (probed terms only; protein-centric IA-weighted F_max, protein bootstrap; "
           "macro AUROC over terms)**\n",
           "| set | protein subset | arm | n | F_max (w) | 95% CI | macro AUROC | MF | BP | CC |",
           "|---|---|---|---|---|---|---|---|---|---|"]
    for r in t.itertuples():
        out.append(f"| {r.set} | {r.subset} | {r.arm} | {r.n} | {f3(r.fmax_w) if ' - ' not in r.arm else sgn(r.fmax_w)} | "
                   f"{ci(r.fmax_lo, r.fmax_hi)} | {f3(r.macro_auroc) if ' - ' not in r.arm else sgn(r.macro_auroc)} | "
                   f"{f3(r.auroc_MF)} | {f3(r.auroc_BP)} | {f3(r.auroc_CC)} |")
    return "\n".join(out)


def main():
    models = [m for m in ("bioreason-pro-rl", "bioreason-pro-sft") if (RES / f"{m}.fmax.csv").exists()]
    parts = [text_md()]
    for m in models:
        parts += [fmax_md(m), change_md(m), conflicts_md(m)]
    parts += [property_md(models), go_probe_md()]
    print("\n".join(x for x in parts if x))


if __name__ == "__main__":
    main()
