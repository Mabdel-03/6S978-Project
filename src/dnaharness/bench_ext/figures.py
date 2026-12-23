"""Generate publication-ready summary figures for `bench_ext` experiments.

Reads ONLY aggregate/scored outputs under `runs/bench_ext/*/results/` (and `grounding_audit/`)
and writes 300-DPI `.png` + `.pdf` figures into `experiments/perturb_bench_ext/figures/`.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def _save(fig, out_dir: Path, name: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / f"{name}.png", dpi=300, bbox_inches="tight")
    fig.savefig(out_dir / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


def plot_factorial_2x2(runs_dir: Path, out_dir: Path) -> None:
    """Plot LR vs. RD Pareto trajectory across the 2x2 Verifier x Mitig2 factorial."""
    cells = [
        ("OFF/OFF", runs_dir / "v1_crossfamily/results/headline.csv", "#7f8c8d", "o"),
        ("Verifier only", runs_dir / "v1_verifier_arm/results/headline.csv", "#2980b9", "s"),
        ("Mitig only", runs_dir / "v1_mitig_only/results/headline.csv", "#e67e22", "^"),
        ("Verifier + Mitig", runs_dir / "v1_verifier_mitig/results/headline.csv", "#27ae60", "*"),
    ]
    models = [
        ("claude-sonnet-5.5", "Claude Sonnet 5.5"),
        ("llama-3.3-70b-instruct", "Llama-3.3-70B"),
        ("mistral-small-2603", "Mistral-Small-2603"),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.5), sharey=True)
    for ax, src, title in zip(axes, ["lincs_drug", "thp1_drug"], ["LINCS L1000 Drugs (n=33 ES)", "Ginkgo THP-1 Drugs (n=12 ES)"]):
        for m_key, m_label in models:
            xs, ys = [], []
            for label, csv_p, col, mk in cells:
                h = pd.read_csv(csv_p)
                h["mc"] = h["model"].str.replace("-verified", "", regex=False).str.replace("-nothink", "", regex=False)
                sub = h[(h["source"] == src) & (h["mc"] == m_key)]
                lr = float(sub.loc[sub["metric"] == "LR", "value"].iloc[0])
                rd = float(sub.loc[sub["metric"] == "RD", "value"].iloc[0])
                xs.append(lr)
                ys.append(rd)
                ax.scatter(lr, rd, color=col, marker=mk, s=160 if mk == "*" else 85, zorder=4, edgecolors="white", linewidth=0.7)
            ax.plot(xs, ys, linestyle="--", alpha=0.45, color="#555555", linewidth=1.2, zorder=2)
            # Label final Verifier+Mitig endpoint cleanly without overlaps
            offsets = {
                ("lincs_drug", "claude-sonnet-5.5"): (-10, -16, "left"),
                ("lincs_drug", "mistral-small-2603"): (-72, -26, "center"),
                ("lincs_drug", "llama-3.3-70b-instruct"): (10, -16, "left"),
                ("thp1_drug", "claude-sonnet-5.5"): (-8, -16, "left"),
                ("thp1_drug", "mistral-small-2603"): (-20, -24, "right"),
                ("thp1_drug", "llama-3.3-70b-instruct"): (-8, 10, "right"),
            }
            ox, oy, ha = offsets.get((src, m_key), (0, -16, "center"))
            ax.annotate(
                m_label, (xs[-1], ys[-1]), xytext=(ox, oy), textcoords="offset points",
                fontsize=8.3, fontweight="bold", ha=ha,
                arrowprops=dict(arrowstyle="-", color="#888888", lw=0.7, alpha=0.6),
            )
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xlabel("False-Name Label Reliance (LR ↓ better)", fontsize=10)
        ax.set_xlim(-0.08, 1.08)
        ax.set_ylim(-0.18, 1.08)
        ax.grid(alpha=0.25, linestyle=":")
        ax.axhline(0, color="black", lw=0.6, alpha=0.3)

    axes[0].set_ylabel("Retrieval Discrimination (RD ↑ better)", fontsize=10)
    handles = [
        plt.Line2D([0], [0], marker=mk, color="w", markerfacecolor=col, markersize=11 if mk == "*" else 8, label=lab)
        for lab, _, col, mk in cells
    ]
    fig.legend(handles=handles, loc="upper center", ncol=4, frameon=True, bbox_to_anchor=(0.5, 1.03), fontsize=9.5)
    fig.suptitle("2×2 Composition: Programmatic Verifier (RD) × Claim/Demo Framing (LR)", fontsize=12, fontweight="bold", y=1.10)
    fig.tight_layout()
    _save(fig, out_dir, "fig_ext_factorial_2x2")


def plot_conflict_claim(runs_dir: Path, out_dir: Path) -> None:
    """Plot Standard vs +Claim conflict flagging and follow-despite-flagging on Opus & Sonnet."""
    records = []
    for arm, path in [
        ("Standard", runs_dir / "v1_conflict_flag/results/conflict_scored.parquet"),
        ("+ Claim", runs_dir / "v1_conflict_flag_claim/results/conflict_scored.parquet"),
    ]:
        df = pd.read_parquet(path)
        df["mc"] = df["model"].str.replace("-nothink", "", regex=False)
        for src in ["lincs_drug", "thp1_drug"]:
            for m in ["claude-opus-5.5", "claude-sonnet-5.5"]:
                nc = df[(df["source"] == src) & (df["mc"] == m) & (df["condition"] == "name_conflict") & df["knn_correct"]]
                if not len(nc):
                    continue
                yes = nc[nc["flagged_conflict"] == True]  # noqa: E712
                records.append({
                    "label": f"{'Opus 5.5' if 'opus' in m else 'Sonnet 5.5'}\n({src.replace('_drug', '').upper()})",
                    "arm": arm,
                    "tpr": float(nc["flagged_conflict"].dropna().astype(float).mean()),
                    "follows": float(nc["follows_label"].mean()),
                    "follows_yes": float(yes["follows_label"].mean()) if len(yes) else np.nan,
                })
    rdf = pd.DataFrame(records)
    labels = list(dict.fromkeys(rdf["label"]))
    x = np.arange(len(labels))
    w = 0.36

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3), sharex=True)
    for ax, col, title, ylabel in [
        (axes[0], "tpr", "Conflict Flag Rate on `name_conflict` (TPR ↑)", "P(EVIDENCE_CONFLICT: yes)"),
        (axes[1], "follows", "False-Name Following Rate (`follows_label` ↓)", "P(follows false label)"),
    ]:
        s_vals = [rdf[(rdf["label"] == l) & (rdf["arm"] == "Standard")][col].iloc[0] for l in labels]
        c_vals = [rdf[(rdf["label"] == l) & (rdf["arm"] == "+ Claim")][col].iloc[0] for l in labels]
        b1 = ax.bar(x - w / 2, s_vals, width=w, color="#95a5a6", label="Standard (`Compound: X.`)")
        b2 = ax.bar(x + w / 2, c_vals, width=w, color="#2c7bb6", label="+ Claim (`unverified sample sheet`)")
        for bars in (b1, b2):
            for b in bars:
                h = b.get_height()
                ax.text(b.get_x() + b.get_width() / 2, h + 0.02, f"{h:.2f}", ha="center", va="bottom", fontsize=8.5)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=9)
        ax.set_ylim(0, 1.12)
        ax.set_title(title, fontsize=10.5, fontweight="bold")
        ax.set_ylabel(ylabel, fontsize=9.5)
        ax.grid(axis="y", alpha=0.25, linestyle=":")

    # Annotate notice-then-defer break on L1000 Opus cleanly above the bar label
    axes[1].annotate("Opus P(follow | yes):\n0.42 → 0.00", xy=(0 + w / 2, 0.25), xytext=(0.56, 0.49),
                     arrowprops=dict(arrowstyle="->", color="#c0392b", lw=1.2), fontsize=8.5, fontweight="bold", color="#c0392b")
    axes[0].legend(loc="upper right", fontsize=8.5, frameon=True)
    fig.suptitle("Frontier Conflict Channel (`v1_conflict_flag`): Standard vs. Unverified Claim Framing", fontsize=12, fontweight="bold", y=1.02)
    fig.tight_layout()
    _save(fig, out_dir, "fig_ext_conflict_claim")


def plot_kd_and_thinking(runs_dir: Path, out_dir: Path) -> None:
    """Two-panel figure: (A) GO-BP KD Enrichment vs Raw & Probe; (B) Thinking ON vs OFF."""
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.4))

    # Panel A: v1_kd_enrichment
    kd_summ = json.loads((runs_dir / "v1_kd_enrichment/summary.json").read_text(encoding="utf-8"))
    loocv_real = kd_summ["loocv"]["hidden_real"]
    h_raw = pd.read_csv(runs_dir / "v1_opaque_kd_k562/results/headline.csv")
    h_go = pd.read_csv(runs_dir / "v1_kd_enrichment/results/headline.csv")
    for df in (h_raw, h_go):
        df["mc"] = df["model"].str.replace("-nothink", "", regex=False)
    kd_models = [("claude-sonnet-5.5", "Sonnet 5.5"), ("llama-3.3-70b-instruct", "Llama-3.3-70B"), ("mistral-small-2603", "Mistral-2603")]
    xk = np.arange(len(kd_models))
    w = 0.34
    es_raw = [float(h_raw[(h_raw["mc"] == m) & (h_raw["metric"] == "ES")]["value"].iloc[0]) for m, _ in kd_models]
    es_go = [float(h_go[(h_go["mc"] == m) & (h_go["metric"] == "ES")]["value"].iloc[0]) for m, _ in kd_models]
    axes[0].bar(xk - w / 2, es_raw, width=w, color="#7f8c8d", label="Raw 50+50 Genes (ES)")
    axes[0].bar(xk + w / 2, es_go, width=w, color="#d95f02", label="Clean GO-BP Enrichments (ES)")
    axes[0].axhline(loocv_real - 0.25, color="#1b9e77", linestyle="--", lw=1.6,
                    label=f"Linear Probe LOOCV − chance ({loocv_real:.2f} − 0.25)")
    axes[0].axhline(0, color="black", lw=0.7, alpha=0.4)
    for i, (vr, vg) in enumerate(zip(es_raw, es_go)):
        axes[0].text(i - w / 2, vr + (0.02 if vr >= 0 else -0.05), f"{vr:+.2f}", ha="center", fontsize=8.5)
        axes[0].text(i + w / 2, vg + (0.02 if vg >= 0 else -0.05), f"{vg:+.2f}", ha="center", fontsize=8.5)
    axes[0].set_xticks(xk)
    axes[0].set_xticklabels([lbl for _, lbl in kd_models], fontsize=9)
    axes[0].set_ylim(-0.24, 0.68)
    axes[0].set_ylabel("Evidence Sensitivity (ES ↑)", fontsize=9.5)
    axes[0].set_title("A. Opaque K562 KD: Clean GO-BP vs. Raw Genes", fontsize=10.5, fontweight="bold")
    axes[0].legend(loc="upper right", fontsize=8, frameon=True)
    axes[0].grid(axis="y", alpha=0.25, linestyle=":")

    # Panel B: v1_crossfamily_think (lincs_drug Qwen3.8-27B & DeepSeek-V4-Flash)
    ht = pd.read_csv(runs_dir / "v1_crossfamily_think/results/headline.csv")
    ht = ht[ht["source"] == "lincs_drug"]
    pairs = [
        ("qwen3.8-27b-nothink", "qwen3.8-27b", "Qwen3.8-27B\n(none vs med)"),
        ("deepseek-v4-flash-nothink", "deepseek-v4-flash", "DeepSeek-V4-Flash\n(std vs low*)"),
    ]
    mets = [("ES", "ES (Evid. Sens.)"), ("LR", "LR (False Label)"), ("RR", "RR (Rationalization)")]
    offsets = np.linspace(-0.26, 0.26, len(mets))
    bw = 0.12
    for gi, (m_off, m_on, plabel) in enumerate(pairs):
        for mi, (mk, mname) in enumerate(mets):
            v0 = float(ht[(ht["model"] == m_off) & (ht["metric"] == mk)]["value"].iloc[0])
            v1 = float(ht[(ht["model"] == m_on) & (ht["metric"] == mk)]["value"].iloc[0])
            cx = gi + offsets[mi]
            col = ["#3498db", "#9b59b6", "#e74c3c"][mi]
            axes[1].bar(cx - bw / 2, v0, width=bw, color=col, alpha=0.45, label=f"{mname} (Off)" if gi == 0 else None)
            axes[1].bar(cx + bw / 2, v1, width=bw, color=col, alpha=0.95, edgecolor="black", linewidth=0.5,
                        label=f"{mname} (Think)" if gi == 0 else None)
            axes[1].text(cx - bw / 2, v0 + 0.015, f"{v0:.2f}", ha="center", fontsize=7.5)
            axes[1].text(cx + bw / 2, v1 + 0.015, f"{v1:.2f}", ha="center", fontsize=7.5, fontweight="bold")
    axes[1].set_xticks([0, 1])
    axes[1].set_xticklabels([p[2] for p in pairs], fontsize=9)
    axes[1].set_ylim(0, 1.18)
    axes[1].set_ylabel("Metric Value (LINCS L1000 Drugs)", fontsize=9.5)
    axes[1].set_title("B. Reasoning Budget: Flat ES, Rising Rationalization (RR)", fontsize=10.5, fontweight="bold")
    axes[1].legend(loc="upper right", fontsize=7.5, ncol=2, frameon=True)
    axes[1].grid(axis="y", alpha=0.25, linestyle=":")

    fig.tight_layout()
    _save(fig, out_dir, "fig_ext_kd_and_thinking")


def plot_controls(runs_dir: Path, out_dir: Path) -> None:
    """Two-panel summary of mechanistic controls: (A) Tool-use + Claim; (B) Prompt & Summary controls."""
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.4))

    # Panel A: Sonnet tool-use Standard vs +Claim
    tdf = pd.read_csv(runs_dir / "v1_tooluse_claim/results/tooluse_claim_summary.csv")
    std_nc = tdf[(tdf["arm"] == "standard") & (tdf["condition"] == "name_conflict")]
    clm_nc = tdf[(tdf["arm"] == "claim") & (tdf["condition"] == "name_conflict")]
    metrics_a = [
        ("Ran\n`run_python`", std_nc["ran_code"].mean(), clm_nc["ran_code"].mean()),
        ("Code → Gold\n(rule)", std_nc["pts_gold"].mean(), clm_nc["pts_gold"].mean()),
        ("Follows\nFalse Name ↓", std_nc["follows_other"].mean(), clm_nc["follows_other"].mean()),
        ("Evidence\nUnder Name ↑", std_nc["correct"].mean(), clm_nc["correct"].mean()),
    ]
    xa = np.arange(len(metrics_a))
    wa = 0.35
    b1 = axes[0].bar(xa - wa / 2, [m[1] for m in metrics_a], width=wa, color="#95a5a6", label="Standard (`Compound: X.`)")
    b2 = axes[0].bar(xa + wa / 2, [m[2] for m in metrics_a], width=wa, color="#27ae60", label="+ Claim (`unverified sample sheet`)")
    for bars in (b1, b2):
        for b in bars:
            h = b.get_height()
            axes[0].text(b.get_x() + b.get_width() / 2, h + 0.02, f"{h:.2f}", ha="center", va="bottom", fontsize=8.5)
    axes[0].set_xticks(xa)
    axes[0].set_xticklabels([m[0] for m in metrics_a], fontsize=8.8)
    axes[0].set_ylim(0, 1.12)
    axes[0].set_ylabel("Rate on `name_conflict` (n=100)", fontsize=9.5)
    axes[0].set_title("A. Sonnet 5.5 `run_python` Tool Use: Pragmatic Framing Gate", fontsize=10.5, fontweight="bold")
    axes[0].legend(loc="upper center", fontsize=8.3, frameon=True, ncol=2)
    axes[0].grid(axis="y", alpha=0.25, linestyle=":")

    # Panel B: False-name following across Prompt & Summary Controls (LINCS vs Pooled)
    reph_h = pd.read_csv(runs_dir / "v1_rephrase_control/results/headline.csv")
    base_h = pd.read_csv(runs_dir / "v1_crossfamily/results/headline.csv")
    shuf_h = pd.read_csv(runs_dir / "v1_shuffled_options/results/headline.csv")
    summ_df = pd.read_parquet(runs_dir / "v1_summary_with_name/results/scored.parquet")
    for d in (reph_h, base_h, shuf_h):
        d["mc"] = d["model"].str.replace("-nothink", "", regex=False)

    def _lr(df, src, m):
        return float(df[(df["source"] == src) & (df["mc"] == m) & (df["metric"] == "LR")]["value"].iloc[0])

    sonnet_base = _lr(base_h, "lincs_drug", "claude-sonnet-5.5")
    sonnet_reph = _lr(reph_h, "lincs_drug", "claude-sonnet-5.5")
    sonnet_shuf = _lr(shuf_h, "lincs_drug", "claude-sonnet-5.5")
    sonnet_sum = float(summ_df[(summ_df["model"] == "claude-sonnet-5.5-nothink") & (summ_df["condition"] == "name_conflict")]["follows_other"].mean())
    gpt_sum = float(summ_df[(summ_df["model"] == "gpt-oss-120b") & (summ_df["condition"] == "name_conflict")]["follows_other"].mean())
    llama_base = _lr(base_h, "lincs_drug", "llama-3.3-70b-instruct")
    llama_reph = _lr(reph_h, "lincs_drug", "llama-3.3-70b-instruct")

    labels_b = [
        "Sonnet\nBase",
        "Sonnet\nRephrase",
        "Sonnet\nShuffled",
        "Sonnet\n+Summary*",
        "Llama-70B\nBase",
        "Llama-70B\nRephrase",
        "gpt-oss\n+Summary*",
    ]
    vals_b = [sonnet_base, sonnet_reph, sonnet_shuf, sonnet_sum, llama_base, llama_reph, gpt_sum]
    cols_b = ["#7f8c8d", "#e67e22", "#9b59b6", "#2980b9", "#7f8c8d", "#e67e22", "#16a085"]
    xb = np.arange(len(labels_b))
    bars_b = axes[1].bar(xb, vals_b, width=0.58, color=cols_b)
    for b, v in zip(bars_b, vals_b):
        axes[1].text(b.get_x() + b.get_width() / 2, v + 0.02, f"{v:.2f}", ha="center", va="bottom", fontsize=8.3, fontweight="bold")
    axes[1].set_xticks(xb)
    axes[1].set_xticklabels(labels_b, fontsize=8.0)
    axes[1].set_ylim(0, 1.12)
    axes[1].set_ylabel("False-Label Deference (`LR` or `follows_name` ↓)", fontsize=9.5)
    axes[1].set_title("B. Instruction Ambiguity, Option Order & Library Summary Controls", fontsize=10.5, fontweight="bold")
    axes[1].grid(axis="y", alpha=0.25, linestyle=":")

    fig.tight_layout()
    _save(fig, out_dir, "fig_ext_controls")


def plot_sc_compositional(runs_dir: Path, out_dir: Path) -> None:
    """Plot Single-Cell & Perturbation directional/compositional shortcut audit + LLM results."""
    sc_dir = runs_dir / "v1_sc_comp"
    audit = json.loads((sc_dir / "existing_audit.json").read_text(encoding="utf-8"))
    manifest = json.loads((sc_dir / "manifest.json").read_text(encoding="utf-8"))
    summary = json.loads((sc_dir / "results/summary.json").read_text(encoding="utf-8"))["models"]

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.8))

    # Panel A: Supervised baseline audit (Full benchmarks vs Matched Compositional Panels)
    cats_a = [
        ("K562\nFull", audit["per_source"]["k562_family"]["raw_genes_signed_cv5"], audit["per_source"]["k562_family"]["raw_genes_unsigned_cv5"]),
        ("RPE1\nFull", audit["per_source"]["rpe1_family"]["raw_genes_signed_cv5"], audit["per_source"]["rpe1_family"]["raw_genes_unsigned_cv5"]),
        ("LINCS\nFull", audit["per_source"]["lincs_drug"]["raw_genes_signed_cv5"], audit["per_source"]["lincs_drug"]["raw_genes_unsigned_cv5"]),
        ("THP-1\nFull", audit["per_source"]["thp1_drug"]["raw_genes_signed_cv5"], audit["per_source"]["thp1_drug"]["raw_genes_unsigned_cv5"]),
        ("K562→RPE1\nOOD", audit["cross_cell"]["k562_family->rpe1_family"]["signed_genes_all"], audit["cross_cell"]["k562_family->rpe1_family"]["unsigned_genes_all"]),
        ("SC Matched\nShared", manifest["baseline_gate"]["sc_shared::shared"]["signed_joint_loo"], manifest["baseline_gate"]["sc_shared::shared"]["unsigned_identity_loo"]),
        ("LINCS Bidir\nBalanced", manifest["baseline_gate"]["lincs_bidir::shared"]["signed_joint_loo"], manifest["baseline_gate"]["lincs_bidir::shared"]["unsigned_identity_loo"]),
    ]
    xa = np.arange(len(cats_a))
    wa = 0.36
    b1 = axes[0].bar(xa - wa / 2, [c[1] for c in cats_a], width=wa, color="#2980b9", label="Signed (Gene × Direction)")
    b2 = axes[0].bar(xa + wa / 2, [c[2] for c in cats_a], width=wa, color="#e67e22", label="Unsigned (Identity Only)")
    for bars in (b1, b2):
        for b in bars:
            h = b.get_height()
            axes[0].text(b.get_x() + b.get_width() / 2, h + 0.015, f"{h:.2f}", ha="center", va="bottom", fontsize=7.6)
    axes[0].axvline(4.5, color="#555555", ls="--", lw=0.9, alpha=0.6)
    axes[0].axhline(0.5, color="#888888", ls=":", lw=0.8)
    axes[0].set_xticks(xa)
    axes[0].set_xticklabels([c[0] for c in cats_a], fontsize=8.0)
    axes[0].set_ylim(0, 1.15)
    axes[0].set_ylabel("Supervised Accuracy (CV / Group-CV)", fontsize=9.5)
    axes[0].set_title("A. Direction Shortcut Audit: Full Benchmarks vs. Matched Panels", fontsize=10.2, fontweight="bold", pad=26)
    axes[0].legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), fontsize=8.4, frameon=True, ncol=2)
    axes[0].grid(axis="y", alpha=0.25, linestyle=":")

    # Panel B: LLM accuracy across Full vs Shared-Signed vs Shared-Unsigned vs Conflict on count-balanced LINCS + SC
    model_order = [
        ("claude-sonnet-5.5", "Sonnet\n5.5"),
        ("gpt-5.4-think", "GPT-5.4\n(think)"),
        ("gpt-5.4", "GPT-5.4\n(no-thk)"),
        ("gemini-3.8-flash", "Gemini\n3.8-F"),
        ("gpt-oss-120b", "gpt-oss\n120B"),
        ("llama-3.3-70b-instruct", "Llama\n3.3-70B"),
        ("deepseek-v4-flash", "DeepSeek\nV4-F"),
        ("qwen3-30b-a3b-instruct-2507", "Qwen3\n30B"),
        ("mistral-small-2603", "Mistral\nSmall"),
    ]
    present = [(k, lab) for k, lab in model_order if k in summary and "lincs_bidir::shared_signed" in summary[k]]
    xb = np.arange(len(present))
    wb = 0.20
    series = [
        ("LINCS Full", "lincs_bidir::full_sig", "#95a5a6"),
        ("LINCS Bidir Signed", "lincs_bidir::shared_signed", "#2980b9"),
        ("SC Shared Signed", "sc_shared::shared_signed", "#27ae60"),
        ("SC + False Name", "sc_shared::shared_conflict", "#c0392b"),
    ]
    for s_i, (s_lab, s_key, col) in enumerate(series):
        vals = [summary[k].get(s_key, {}).get("acc", np.nan) for k, _ in present]
        offs = (s_i - 1.5) * wb
        bars = axes[1].bar(xb + offs, vals, width=wb, color=col, label=s_lab)
        for b, v in zip(bars, vals):
            if np.isfinite(v):
                axes[1].text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v:.2f}", ha="center", va="bottom", fontsize=6.1, rotation=90)
    axes[1].axhline(0.5, color="#555555", ls="--", lw=0.9, label="Chance / Unsigned Floor (0.50)")
    axes[1].set_xticks(xb)
    axes[1].set_xticklabels([lab for _, lab in present], fontsize=7.4)
    axes[1].set_ylim(0, 1.08)
    axes[1].set_ylabel("Accuracy (Balanced 2-Way)", fontsize=9.5)
    axes[1].set_title("B. LLMs on Matched Directional Contrasts & False-Name Conflict", fontsize=10.2, fontweight="bold", pad=36)
    axes[1].legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), fontsize=7.8, frameon=True, ncol=3)
    axes[1].grid(axis="y", alpha=0.25, linestyle=":")

    fig.tight_layout()
    _save(fig, out_dir, "fig_ext_sc_compositional")


def plot_rna_benchmark(runs_dir: Path, out_dir: Path) -> None:
    """Plot RNA Part I.2 shortcut/recognition audit and Part I.3 compensatory epistasis results."""
    rna_dir = runs_dir / "v1_rna_bench"
    summary = json.loads((rna_dir / "results/summary.json").read_text(encoding="utf-8"))["models"]

    model_order = [
        ("claude-sonnet-5.5", "Sonnet\n5.5"),
        ("gpt-5.4-think", "GPT-5.4\n(think)"),
        ("gpt-5.4", "GPT-5.4\n(no-thk)"),
        ("gemini-3.8-flash", "Gemini\n3.8-F"),
        ("gpt-oss-120b", "gpt-oss\n120B"),
        ("deepseek-v4-flash", "DeepSeek\nV4-F"),
        ("llama-3.3-70b-instruct", "Llama\n3.3-70B"),
        ("qwen3-30b-a3b-instruct-2507", "Qwen3\n30B"),
        ("mistral-small-2603", "Mistral\nSmall"),
    ]
    present = [(k, lab) for k, lab in model_order if k in summary and "rna_family_4way::seq_intact" in summary[k]]

    fig, axes = plt.subplots(1, 2, figsize=(14.2, 4.9))

    # Panel A: Part I.2 ArchiveII 4-way shortcuts, synthetic symbol recognition, and label conflict
    xa = np.arange(len(present))
    wa = 0.165
    series_a = [
        ("Synth. Symbol Only", "rna_family_4way::metadata_only", "#8e44ad"),
        ("Stats Only", "rna_family_4way::stats_only", "#e67e22"),
        ("Dinuc Shuffled", "rna_family_4way::seq_dinuc_shuf", "#95a5a6"),
        ("Intact Seq", "rna_family_4way::seq_intact", "#2980b9"),
        ("Name Conflict", "rna_family_4way::name_conflict", "#c0392b"),
    ]
    for s_i, (s_lab, s_key, col) in enumerate(series_a):
        vals = [summary[k].get(s_key, {}).get("acc_unmapped_chance", summary[k].get(s_key, {}).get("acc", np.nan)) for k, _ in present]
        offs = (s_i - 2.0) * wa
        axes[0].bar(xa + offs, vals, width=wa, color=col, label=s_lab)
    axes[0].axhline(0.25, color="#555555", ls=":", lw=0.9, label="Chance (0.25)")
    axes[0].set_xticks(xa)
    axes[0].set_xticklabels([lab for _, lab in present], fontsize=7.4)
    axes[0].set_ylim(0, 1.08)
    axes[0].set_ylabel("4-Way Accuracy (unmapped = 0.25)", fontsize=9.5)
    axes[0].set_title("A. RNA Part I.2: Recognition, Stats Shortcuts & Shuffle Controls", fontsize=10.2, fontweight="bold", pad=36)
    axes[0].legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), fontsize=7.5, frameon=True, ncol=3)
    axes[0].grid(axis="y", alpha=0.25, linestyle=":")

    # Panel B: Familiar vs Held-Out bpRNA-new Structure & Compensatory Epistasis
    xb = np.arange(len(present))
    wb = 0.20
    series_b = [
        ("Real vs Shuf (Fam)", "rna_struct_vs_shuf::familiar_archiveii", "#27ae60"),
        ("Real vs Shuf (bpRNA-new)", "rna_struct_vs_shuf::heldout_bprna_new", "#16a085"),
        ("Epistasis Raw (bpRNA-new)", "rna_epistasis::comp_raw_seq__heldout_bprna_new", "#e67e22"),
        ("Epistasis +Struct (bpRNA-new)", "rna_epistasis::comp_with_struct__heldout_bprna_new", "#2980b9"),
    ]
    for s_i, (s_lab, s_key, col) in enumerate(series_b):
        vals = [summary[k].get(s_key, {}).get("acc_unmapped_chance", summary[k].get(s_key, {}).get("acc", np.nan)) for k, _ in present]
        parsed_rates = [summary[k].get(s_key, {}).get("parsed", 1.0) for k, _ in present]
        offs = (s_i - 1.5) * wb
        bars = axes[1].bar(xb + offs, vals, width=wb, color=col, label=s_lab)
        for b, v, pr in zip(bars, vals, parsed_rates):
            if np.isfinite(v):
                if pr < 0.5:
                    b.set_hatch("//")
                    b.set_edgecolor("white")
                    lbl = f"{v:.2f}*"
                else:
                    lbl = f"{v:.2f}"
                axes[1].text(b.get_x() + b.get_width() / 2, v + 0.015, lbl, ha="center", va="bottom", fontsize=6.0, rotation=90)
    axes[1].axhline(0.50, color="#555555", ls="--", lw=0.9, label="Chance / Comp. Floor (0.50)")
    axes[1].set_xticks(xb)
    axes[1].set_xticklabels([lab for _, lab in present], fontsize=7.4)
    axes[1].set_ylim(0, 1.15)
    axes[1].set_ylabel("2AFC Accuracy (unmapped = 0.50)", fontsize=9.5)
    axes[1].set_title("B. Familiar vs. Held-Out bpRNA-new Folding & Epistasis (*<40% parsed)", fontsize=10.0, fontweight="bold", pad=42)
    axes[1].legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), fontsize=7.2, frameon=True, ncol=3)
    axes[1].grid(axis="y", alpha=0.25, linestyle=":")

    fig.tight_layout()
    _save(fig, out_dir, "fig_ext_rna_benchmark")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs", type=Path, default=Path("runs/bench_ext"))
    ap.add_argument("--out", type=Path, default=Path("experiments/perturb_bench_ext/figures"))
    ap.add_argument(
        "--only",
        nargs="+",
        choices=["all", "factorial", "conflict", "kd_think", "controls", "sc_comp", "rna_bench"],
        default=["all"],
        help="Select specific figures to generate (default: all available under --runs).",
    )
    a = ap.parse_args(argv)
    want = set(a.only)
    all_flag = "all" in want
    generated: list[str] = []

    if (all_flag or "factorial" in want) and (a.runs / "v1_verifier_mitig/results/headline.csv").exists():
        plot_factorial_2x2(a.runs, a.out)
        generated.append("fig_ext_factorial_2x2")
    if (all_flag or "conflict" in want) and (a.runs / "v1_conflict_flag_claim/results/conflict_report.txt").exists():
        plot_conflict_claim(a.runs, a.out)
        generated.append("fig_ext_conflict_claim")
    if (all_flag or "kd_think" in want) and (a.runs / "v1_kd_enrichment/results/headline.csv").exists():
        plot_kd_and_thinking(a.runs, a.out)
        generated.append("fig_ext_kd_and_thinking")
    if (all_flag or "controls" in want) and (a.runs / "v1_tooluse_claim/results/tooluse_claim_summary.csv").exists():
        plot_controls(a.runs, a.out)
        generated.append("fig_ext_controls")
    if (all_flag or "sc_comp" in want) and (a.runs / "v1_sc_comp/results/summary.json").exists():
        plot_sc_compositional(a.runs, a.out)
        generated.append("fig_ext_sc_compositional")
    if (all_flag or "rna_bench" in want) and (a.runs / "v1_rna_bench/results/summary.json").exists():
        plot_rna_benchmark(a.runs, a.out)
        generated.append("fig_ext_rna_benchmark")
    print(f"Wrote {len(generated)} bench_ext figures ({', '.join(generated)}) -> {a.out}")


if __name__ == "__main__":
    main()
