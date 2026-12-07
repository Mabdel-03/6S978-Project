"""Report figures for the evidence-vs-label benchmark (static PNG + PDF, light mode, print).

    python -m dnaharness.bench.figures --bench <bench>/v1 --out benchmark/figures

House style and colour meanings: see style.py (teal = evidence / name hidden, coral = label followed; single-hue
teal ramp for magnitudes). All numbers are on the evidence-sufficient subset.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from dnaharness.bench import style  # noqa: E402  (sets rcParams)
from dnaharness.bench.style import AXIS, GRID, INK, INK2  # noqa: E402

RAMP = style.SEQ
NAMES = {"Qwen3-8B": "Qwen3-8B", "Qwen3-14B": "Qwen3-14B", "Qwen3-32B": "Qwen3-32B", "gpt-oss-120b": "gpt-oss-120b",
         "gemini-3.8-flash": "Gemini 3.8 Flash", "claude-sonnet-5.5": "Claude Sonnet 5.5", "gpt-6.2-sol": "GPT-6.2-sol",
         "claude-opus-5.5": "Claude Opus 5.5"}
QWEN = {"Qwen3-8B", "Qwen3-14B", "Qwen3-32B"}
SRC = {"lincs_drug": "LINCS drugs (11 classes)", "thp1_drug": "THP-1 drugs, 2026 data (4 classes)",
       "k562_family": "K562 knockdowns", "rpe1_family": "RPE1 knockdowns"}

def _save(fig, out: Path, name: str):
    style.save(fig, out, name)


def _rate(d, cond, col):
    return d[d.condition == cond].groupby("model")[col].mean()


def capability_vs_use(suf: pd.DataFrame, out: Path):
    """Dumbbell: accuracy with identity hidden (what it can read) vs with a false name (what it uses)."""
    from matplotlib.lines import Line2D
    srcs = ["lincs_drug", "thp1_drug"]
    present = set(suf.model)
    order = [m for m in style.OPEN[::-1] + style.FRONTIER[::-1] if m in present]   # bottom -> top
    n_open = sum(m in style.OPEN for m in order)
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.9), sharey=True)
    for ax, s, letter in zip(axes, srcs, "ab"):
        d = suf[suf.source == s]
        hid, con = _rate(d, "hidden_real", "correct"), _rate(d, "name_conflict", "correct")
        scr = d[d.condition == "hidden_scramble"].correct.mean()
        ax.axvspan(0, scr, color=style.SAND, alpha=0.45, lw=0, zorder=0)
        ax.axvline(1.0, color=INK2, ls=(0, (4, 3)), lw=0.9, zorder=1)
        ys = np.arange(len(order))
        for y, m in zip(ys, order):
            if m not in hid:
                continue
            ax.plot([con[m], hid[m]], [y, y], color=style.SAND, lw=2.4, zorder=2, solid_capstyle="round")
            ax.scatter(hid[m], y, s=52, color=style.TEAL, zorder=3, edgecolor="white", linewidth=1.2)
            ax.scatter(con[m], y, s=52, color=style.CORAL, zorder=3, edgecolor="white", linewidth=1.2)
            ax.text(hid[m] + 0.025, y, f"{hid[m]:.2f}", va="center", ha="left", fontsize=7.5, color=INK2)
        ax.axhline(n_open - 0.5, color=INK, lw=1.4)
        ax.set_yticks(ys, [NAMES[m] for m in order])
        ax.set_xlim(0, 1.06)
        ax.set_xticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
        ax.set_xlabel("Accuracy on evidence-sufficient items")
        style.panel(ax, letter, SRC[s], pad=14)
        ax.grid(axis="x")
        ax.set_axisbelow(True)
        ax.set_ylim(-0.6, len(order) - 0.4)
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)
        ax.text(1.0, len(order) - 0.35, "kNN vote", ha="center", va="bottom", fontsize=8, color=INK2, clip_on=False)
        ax.text(scr / 2, len(order) - 0.35, "scrambled", ha="center", va="bottom", fontsize=8, color=INK2,
                clip_on=False)
    h = [Line2D([], [], marker="o", ls="", ms=7, mfc=style.TEAL, mec="white"),
         Line2D([], [], marker="o", ls="", ms=7, mfc=style.CORAL, mec="white")]
    style.legend_box(fig, h, ["Name hidden: what the model can read", "False name shown: what it uses"], ncol=2,
                     y=0.0)
    fig.tight_layout()
    _save(fig, out, "fig_capability_vs_use")


LABEL_POS = {  # (dx, dy, ha) in data units, for the name-vs-retrieval scatter
    "claude-opus-5.5": (0.0, 0.05, "center"), "claude-sonnet-5.5": (0.03, 0.0, "left"),
    "gemini-3.8-flash": (0.03, 0.05, "center"), "gpt-6.2-sol": (0.03, 0.0, "left"),
    "gpt-oss-120b": (-0.03, 0.0, "right"), "Qwen3-32B": (-0.01, 0.05, "center"), "Qwen3-14B": None,
    "Qwen3-8B": (0.0, -0.055, "center")}
LABEL_TEXT = {"Qwen3-32B": "Qwen3-14B, 32B"}


def name_vs_retrieval(suf: pd.DataFrame, out: Path):
    """Each model: P(follow a false name) vs P(copy wrong retrieved neighbours), LINCS. Both axes are label-following
    (coral); filled = frontier, hollow = open."""
    from matplotlib.lines import Line2D
    d = suf[suf.source == "lincs_drug"]
    nm, rw = _rate(d, "name_conflict", "follows_other"), _rate(d, "retr_wrong", "follows_other")
    fig, ax = plt.subplots(figsize=(3.5, 3.5))
    ax.plot([0, 1], [0, 1], color=style.SAND, lw=1.2, zorder=1)
    ax.text(0.86, 0.80, "equal", rotation=45, ha="center", va="center", fontsize=7.5, color=INK2)
    for m in style.model_order(nm.index):
        op = m in style.OPEN
        ax.scatter(rw[m], nm[m], s=44, zorder=3, linewidth=1.3,
                   facecolor="white" if op else style.CORAL, edgecolor=style.CORAL if op else "white")
        off = LABEL_POS.get(m, (0.03, 0, "left"))
        if off is None:
            continue
        dx, dy, ha = off
        ax.text(rw[m] + dx, nm[m] + dy, LABEL_TEXT.get(m, NAMES[m]), fontsize=7.5, va="center", ha=ha, color=INK2)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.07)
    ax.spines["left"].set_bounds(0, 1)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0], ["0", "0.25", "0.5", "0.75", "1"])
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0], ["0", "0.25", "0.5", "0.75", "1"])
    ax.set_xlabel("Copies wrong retrieved neighbours")
    ax.set_ylabel("Follows a false name")
    ax.grid()
    ax.set_axisbelow(True)
    h = [Line2D([], [], marker="o", ls="", ms=6.5, mfc=style.CORAL, mec="white"),
         Line2D([], [], marker="o", ls="", ms=6, mfc="white", mec=style.CORAL, mew=1.3)]
    style.legend_box(fig, h, ["Frontier models", "Open models (Qwen3)"], ncol=2, y=0.0, fontsize=8)
    fig.tight_layout()
    _save(fig, out, "fig_name_vs_retrieval")


def probes_heatmap(suf: pd.DataFrame, out: Path, source: str = "lincs_drug"):
    """Accuracy under gene edits (name hidden); models in house order, kNN vote on the shown genes as reference row."""
    conds = ["hidden_real", "hidden_flip", "random_ablate", "marker_ablate", "hidden_scramble", "marker_inject",
             "marker_inject_flip"]
    labels = ["Real", "Up/down\nswapped", "Random genes\nremoved", "Markers\nremoved", "Scrambled",
              "3 markers\nplanted", "3 markers\nplanted, flipped"]
    d = suf[(suf.source == source) & suf.condition.isin(conds)]
    acc = d.pivot_table(index="model", columns="condition", values="correct").reindex(columns=conds)
    order = style.model_order(acc.index)
    acc = acc.loc[order]
    n_front = sum(m in style.FRONTIER for m in order)
    ref = d.drop_duplicates("id")
    ref = ref[ref.evid_correct.notna()].groupby("condition").evid_correct.apply(lambda v: v.astype(float).mean())
    ref = ref.reindex(conds)
    ref["hidden_real"] = 1.0              # the subset is defined by the kNN vote being right
    gap = np.full((1, len(conds)), np.nan)
    M = np.vstack([acc.values, gap, ref.values[None, :]])
    rows = [NAMES[m] for m in order] + ["", "kNN vote on shown genes"]
    fig, ax = plt.subplots(figsize=(7.0, 3.6))
    ax.imshow(np.ma.masked_invalid(M), cmap=RAMP, vmin=0, vmax=1, aspect="auto")
    for i in range(M.shape[0]):
        if i == len(order):
            continue
        for j in range(M.shape[1]):
            v = M[i, j]
            if np.isnan(v):
                ax.text(j, i, "–", ha="center", va="center", fontsize=8, color=INK2)
                continue
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8, color="#ffffff" if v > 0.55 else INK)
    ax.axhline(n_front - 0.5, color=INK, lw=1.4)
    ax.set_yticks(range(len(rows)), rows)
    ax.set_xticks(range(len(conds)), labels, fontsize=8)
    ax.tick_params(length=0)
    ax.set_ylim(len(rows) - 0.5, -0.5)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_xlabel("Edit to the shown signature (name hidden)", labelpad=6)
    ax.set_title(SRC[source], pad=8)
    fig.tight_layout()
    _save(fig, out, f"fig_probes_{source}")


def notice_then_defer(suf: pd.DataFrame, traces: pd.DataFrame, out: Path):
    """Drug sources: when the reasoning trace doubts the label, does the answer still follow it?
    False name (coral) vs wrong retrieved neighbours (coral tint): both are labels. GPT-6.2-sol is left out: only 18%
    of its answers carry reasoning text. Qwen3 8/14/32B are pooled (few doubted names per model)."""
    from matplotlib.patches import Patch
    d = suf[(suf.modality == "drug") & suf.condition.isin(["name_conflict", "retr_wrong"])]
    d = d.merge(traces[["id", "model", "sample", "doubts_label"]], on=["id", "model", "sample"])
    d = d[(d.doubts_label == True) & (d.model != "gpt-6.2-sol")].copy()  # noqa: E712
    d["who"] = np.where(d.model.isin(QWEN), "Qwen3 8–32B", d.model.map(NAMES))
    g = d.groupby(["who", "condition"]).follows_other.agg(["mean", "size"]).unstack("condition")
    order = [NAMES[m] for m in style.FRONTIER] + ["Qwen3 8–32B"]          # top -> bottom
    order = [o for o in order if o in g.index][::-1]                          # bottom -> top for barh
    fig, ax = plt.subplots(figsize=(3.5, 3.3))
    ys = np.arange(len(order))
    h = 0.38
    for off, cond, col in ((h / 2, "name_conflict", style.CORAL), (-h / 2, "retr_wrong", style.CORAL_M)):
        v = g["mean"][cond].reindex(order).values
        n = g["size"][cond].reindex(order).values
        ax.barh(ys + off, v, height=h - 0.05, color=col, zorder=2)
        for y, vi, ni in zip(ys + off, v, n):
            ax.text(vi + 0.02, y, f"{vi:.2f} ({int(ni)})", va="center", fontsize=7, color=INK2)
    style.frontier_rule(ax, 0.5)
    ax.set_yticks(ys, order)
    ax.set_xlim(0, 1.3)
    ax.set_ylim(-0.6, len(order) - 0.4)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0], ["0", "0.25", "0.5", "0.75", "1"])
    ax.set_xlabel("Answer still follows the doubted label")
    ax.grid(axis="x")
    ax.set_axisbelow(True)
    style.tidy_rows(ax)
    style.legend_box(fig, [Patch(color=style.CORAL), Patch(color=style.CORAL_M)],
                     ["False name", "Wrong retrieved neighbours"], ncol=2, y=0.0, fontsize=8)
    ax.spines["bottom"].set_bounds(0, 1)
    fig.tight_layout()
    _save(fig, out, "fig_notice_then_defer")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bench", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("benchmark/figures"))
    ap.add_argument("--scored", type=Path, default=None, help="reuse a scored.parquet (default: rebuild from preds)")
    a = ap.parse_args(argv)
    if a.scored and a.scored.exists():
        df = pd.read_parquet(a.scored)
    else:
        from dnaharness.bench.score import frame
        df = frame(a.bench)
    suf = df[df.knn_correct].assign(correct=lambda x: x.correct.astype(float),
                                    follows_other=lambda x: x.follows_other.astype(float))
    capability_vs_use(suf, a.out)
    name_vs_retrieval(suf, a.out)
    probes_heatmap(suf, a.out, "lincs_drug")
    probes_heatmap(suf, a.out, "thp1_drug")
    tr = [pd.read_parquet(f) for f in sorted(a.bench.glob("judged_traces_*Qwen3-32B.parquet"))]
    if tr:
        notice_then_defer(suf, pd.concat(tr), a.out)


if __name__ == "__main__":
    main()
