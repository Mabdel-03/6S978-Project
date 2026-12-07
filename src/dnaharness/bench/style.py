"""One house style for every report figure (import this before plotting).

Look: serif text (STIX, Times-like, matches a LaTeX body), bold "(a) ..." panel titles, light grid, no top/right
spines, legends in a dashed square-cornered box under the panels, thick rule separating frontier from open models.

Colour has one job per hue, used the same way in every figure:
  TEAL  = evidence / what the model can read (name hidden, true class from the data)
  CORAL = label / what the model uses (follows the false name, copies wrong references)
  light tints of each for secondary series of the same meaning; warm grey for neutral reference marks.
Heatmaps use the diverging CORAL -> white -> TEAL map (low = label wins, high = evidence wins) or the single-hue
TEAL ramp for plain magnitudes.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

TEAL, TEAL_M, TEAL_L = "#2f8f84", "#6cbfb4", "#b9e1db"
CORAL, CORAL_M, CORAL_L = "#d4614a", "#ee9479", "#f6c9ba"
SAND = "#d9d1c7"                       # neutral reference (scrambled floor, chance)
BLUE_X, LILAC_X, GOLD_X = "#7ea9dc", "#b49fd8", "#e2b45c"   # extra categorical slots, in this order only
INK, INK2, GRID, AXIS = "#1f1f1f", "#5c5c5c", "#e6e6e6", "#bdbdbd"

DIVERGING = LinearSegmentedColormap.from_list("coral_teal", [CORAL, CORAL_L, "#ffffff", TEAL_L, TEAL])
SEQ = LinearSegmentedColormap.from_list("teal", ["#ffffff", TEAL_L, TEAL_M, TEAL, "#1d5f57"])

FRONTIER = ["claude-opus-5.5", "gpt-6.2-sol", "gemini-3.8-flash", "claude-sonnet-5.5", "gpt-oss-120b"]
OPEN = ["Qwen3-32B", "Qwen3-14B", "Qwen3-8B"]

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["STIXGeneral", "DejaVu Serif"], "mathtext.fontset": "stix",
    "font.size": 9.5, "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlecolor": INK,
    "axes.labelsize": 9.5, "axes.labelcolor": INK, "axes.edgecolor": AXIS, "axes.linewidth": 0.8,
    "xtick.color": INK2, "ytick.color": INK, "xtick.labelsize": 8.5, "ytick.labelsize": 9,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": False,
    "grid.color": GRID, "grid.linewidth": 0.8, "legend.frameon": False, "legend.fontsize": 9,
    "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 250,
})


def panel(ax, letter: str, title: str, **kw):
    """Bold centred '(a) Title' panel heading."""
    ax.set_title(f"({letter}) {title}", **kw)


def legend_box(fig, handles, labels, ncol: int, y: float = -0.02, title: str | None = None, fontsize: float = 9):
    """Legend under the panels inside a dashed, square-cornered grey box."""
    leg = fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, y), ncol=ncol, frameon=True,
                     fontsize=fontsize, title=title, handletextpad=0.5, columnspacing=1.6, borderpad=0.7)
    fr = leg.get_frame()
    fr.set_boxstyle("square,pad=0.2")
    fr.set_edgecolor("#9a9a9a")
    fr.set_linestyle((0, (4, 3)))
    fr.set_linewidth(1.0)
    fr.set_facecolor("white")
    return leg


def model_order(present, top_down: bool = True) -> list:
    """Models in the house order (FRONTIER then OPEN), restricted to `present`; bottom-up if top_down is False."""
    order = [m for m in FRONTIER + OPEN if m in set(present)]
    return order if top_down else order[::-1]


def frontier_rule(ax, y: float, horizontal: bool = True):
    """Heavy rule between the frontier and the open models (y = boundary in data coordinates)."""
    (ax.axhline if horizontal else ax.axvline)(y, color=INK, lw=1.4, zorder=5)


def tidy_rows(ax):
    """Row-label axes (models as rows): no y ticks, no left spine."""
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)


def save(fig, out: Path, name: str):
    out.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(out / f"{name}.{ext}", bbox_inches="tight")
    plt.close(fig)
    print("wrote", out / f"{name}.png")
