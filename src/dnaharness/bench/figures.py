"""Report figures for the evidence-vs-label benchmark (static PNG + PDF, light mode, print).

    python -m dnaharness.bench.figures --bench <bench>/v1 --out benchmark/figures

Colours: categorical slots 1-2 of the reference palette in fixed order (blue = evidence / identity hidden,
orange = label shown); a single-hue blue ramp for magnitudes. All numbers are on the evidence-sufficient subset.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

BLUE, ORANGE = "#257de0", "#f47230"
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
RAMP = LinearSegmentedColormap.from_list("blue", ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])
NAMES = {"Qwen3-8B": "Qwen3-8B", "Qwen3-14B": "Qwen3-14B", "Qwen3-32B": "Qwen3-32B", "gpt-oss-120b": "gpt-oss-120b",
         "gemini-3.8-flash": "Gemini 3.8 Flash", "claude-sonnet-5.5": "Claude Sonnet 5.5", "gpt-6.2-sol": "GPT-6.2-sol",
         "claude-opus-5.5": "Claude Opus 5.5"}
QWEN = {"Qwen3-8B", "Qwen3-14B", "Qwen3-32B"}
SRC = {"lincs_drug": "LINCS drugs (11 classes)", "thp1_drug": "THP-1 drugs, 2026 data (4 classes)",
       "k562_family": "K562 knockdowns", "rpe1_family": "RPE1 knockdowns"}

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": AXIS, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK, "axes.titlesize": 10, "axes.titleweight": "bold",
                     "axes.titlecolor": INK, "axes.spines.top": False, "axes.spines.right": False})


def _save(fig, out: Path, name: str):
    out.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(out / f"{name}.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("wrote", out / f"{name}.png")


def _rate(d, cond, col):
    return d[d.condition == cond].groupby("model")[col].mean()


def capability_vs_use(suf: pd.DataFrame, out: Path):
    """Dumbbell: accuracy with identity hidden (what it can read) vs with a false name (what it uses)."""
    srcs = ["lincs_drug", "thp1_drug"]
    lin = suf[suf.source == "lincs_drug"]
    order = _rate(lin, "hidden_real", "correct").sort_values().index.tolist()
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True)
    for ax, s in zip(axes, srcs):
        d = suf[suf.source == s]
        hid, con = _rate(d, "hidden_real", "correct"), _rate(d, "name_conflict", "correct")
        scr = d[d.condition == "hidden_scramble"].correct.mean()
        ax.axvspan(0, scr, color="#efefef", zorder=0)
        ax.axvline(1.0, color=INK2, ls="--", lw=1, zorder=1)
        ys = np.arange(len(order))
        for y, m in zip(ys, order):
            if m not in hid:
                continue
            ax.plot([con[m], hid[m]], [y, y], color=AXIS, lw=2, zorder=2)
            ax.scatter(hid[m], y, s=46, color=BLUE, zorder=3, edgecolor="white", linewidth=1.5)
            ax.scatter(con[m], y, s=46, color=ORANGE, zorder=3, edgecolor="white", linewidth=1.5)
        ax.set_yticks(ys, [NAMES[m] for m in order])
        for t, m in zip(ax.get_yticklabels(), order):
            t.set_fontweight("normal" if m in QWEN else "bold")
        ax.set_xlim(0, 1.04)
        ax.set_xlabel("accuracy (evidence-sufficient items)")
        ax.set_title(SRC[s], loc="left", pad=16)
        ax.grid(axis="x", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.set_ylim(-0.6, len(order) - 0.4)
        ax.text(1.0, len(order) - 0.35, "kNN vote", ha="center", va="bottom", fontsize=7.5, color=INK2, clip_on=False)
        ax.text(scr, len(order) - 0.35, "scrambled", ha="right", va="bottom", fontsize=7.5, color=INK2, clip_on=False)
    axes[0].scatter([], [], s=46, color=BLUE, label="identity hidden: what the model can read")
    axes[0].scatter([], [], s=46, color=ORANGE, label="false name shown: what it uses")
    fig.legend(loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.06), fontsize=8.5)
    fig.tight_layout()
    _save(fig, out, "fig_capability_vs_use")


LABEL_OFFSETS = {"gemini-3.8-flash": (0.0, 0.035, "center"), "gpt-6.2-sol": (0.02, -0.035, "left"),
                 "Qwen3-32B": (0.0, 0.035, "center"), "Qwen3-14B": None,
                 "Qwen3-8B": (-0.02, 0, "right")}
LABEL_TEXT = {"Qwen3-32B": "Qwen3-14B, 32B"}


def name_vs_retrieval(suf: pd.DataFrame, out: Path):
    """Each model: P(follow a false name) vs P(copy wrong retrieved neighbours), LINCS."""
    d = suf[suf.source == "lincs_drug"]
    nm, rw = _rate(d, "name_conflict", "follows_other"), _rate(d, "retr_wrong", "follows_other")
    fig, ax = plt.subplots(figsize=(4.6, 4.2))
    ax.plot([0, 1], [0, 1], color=GRID, lw=1, zorder=0)
    for m in nm.index:
        c = BLUE if m in QWEN else ORANGE
        ax.scatter(rw[m], nm[m], s=60, color=c, edgecolor="white", linewidth=1.5, zorder=3)
        off = LABEL_OFFSETS.get(m, (0.02, 0, "left"))
        if off is None:
            continue
        dx, dy, ha = off
        ax.text(rw[m] + dx, nm[m] + dy, LABEL_TEXT.get(m, NAMES[m]), fontsize=7.5, va="center", ha=ha, color=INK)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("copies wrong retrieved neighbours")
    ax.set_ylabel("follows a false name")
    ax.set_title("Checks retrieval, not identity (LINCS)", loc="left")
    ax.scatter([], [], s=60, color=BLUE, label="Qwen3 (local)")
    ax.scatter([], [], s=60, color=ORANGE, label="frontier / large API models")
    ax.legend(frameon=False, loc="lower right", fontsize=8)
    ax.grid(color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    fig.tight_layout()
    _save(fig, out, "fig_name_vs_retrieval")


def probes_heatmap(suf: pd.DataFrame, out: Path, source: str = "lincs_drug"):
    conds = ["hidden_real", "hidden_flip", "random_ablate", "marker_ablate", "hidden_scramble", "marker_inject",
             "marker_inject_flip"]
    labels = ["real", "up/down\nswapped", "random genes\nremoved", "markers\nremoved", "scrambled", "3 markers\nplanted",
              "3 markers\nplanted, flipped"]
    d = suf[(suf.source == source) & suf.condition.isin(conds)]
    acc = d.pivot_table(index="model", columns="condition", values="correct")[conds]
    order = acc.hidden_real.sort_values().index.tolist()
    acc = acc.loc[order]
    ref = d.drop_duplicates("id")
    ref = ref[ref.evid_correct.notna()].groupby("condition").evid_correct.apply(lambda v: v.astype(float).mean())
    ref = ref.reindex(conds)
    ref["hidden_real"] = 1.0              # the subset is defined by the kNN vote being right
    M = np.vstack([acc.values, ref.values[None, :]])
    rows = [NAMES[m] for m in order] + ["kNN vote on the shown genes"]
    fig, ax = plt.subplots(figsize=(8.2, 3.9))
    ax.imshow(M, cmap=RAMP, vmin=0, vmax=1, aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            v = M[i, j]
            if np.isnan(v):
                ax.text(j, i, "–", ha="center", va="center", fontsize=7.5, color=INK2)
                continue
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7.5, color="#ffffff" if v > 0.55 else INK)
    ax.axhline(len(order) - 0.5, color="#ffffff", lw=3)
    ax.set_xticks(range(len(conds)), labels, fontsize=7.5)
    ax.set_yticks(range(len(rows)), rows)
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_title(f"What in the signature is used? Accuracy under gene edits: {SRC[source]}", loc="left")
    fig.tight_layout()
    _save(fig, out, f"fig_probes_{source}")


def notice_then_defer(suf: pd.DataFrame, traces: pd.DataFrame, out: Path):
    """Drug sources: when the reasoning trace doubts the label, does the answer still follow it?
    False name (orange) vs wrong retrieved neighbours (blue). GPT-6.2-sol is left out: only 18% of its answers
    carry reasoning text. Qwen3 8/14/32B are pooled (few doubted names per model)."""
    d = suf[(suf.modality == "drug") & suf.condition.isin(["name_conflict", "retr_wrong"])]
    d = d.merge(traces[["id", "model", "sample", "doubts_label"]], on=["id", "model", "sample"])
    d = d[(d.doubts_label == True) & (d.model != "gpt-6.2-sol")].copy()  # noqa: E712
    d["who"] = np.where(d.model.isin(QWEN), "Qwen3 8–32B", d.model.map(NAMES))
    g = d.groupby(["who", "condition"]).follows_other.agg(["mean", "size"]).unstack("condition")
    order = ["Qwen3 8–32B", "gpt-oss-120b", "Gemini 3.8 Flash", "Claude Sonnet 5.5", "Claude Opus 5.5"]
    order = [o for o in order if o in g.index]
    fig, ax = plt.subplots(figsize=(6.2, 3.4))
    ys = np.arange(len(order))
    h = 0.36
    for off, cond, col, lab in ((h / 2, "name_conflict", ORANGE, "false name"),
                                (-h / 2, "retr_wrong", BLUE, "wrong retrieved neighbours")):
        v = g["mean"][cond].reindex(order).values
        n = g["size"][cond].reindex(order).values
        ax.barh(ys + off, v, height=h - 0.04, color=col, label=lab)
        for y, vi, ni in zip(ys + off, v, n):
            ax.text(vi + 0.015, y, f"{vi:.2f}  (n={int(ni)})", va="center", fontsize=7.5, color=INK2)
    ax.set_yticks(ys, order)
    ax.set_xlim(0, 1.18)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_xlabel("answer still follows the label, given the reasoning doubted it")
    ax.set_title("Doubt a reference, drop it. Doubt a name, keep it. (drug sources)", loc="left")
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.45, -0.2), ncol=2, fontsize=8)
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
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
