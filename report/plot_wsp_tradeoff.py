"""Render the measured harness versus native disease accuracy trade-off."""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot(results, output, candidate_dir=None):
    native = results["native"]
    harness = results["harness"]["conditions"]
    labels = {"base": "BioReason", "adapter": "Synthetic LoRA"}
    colors = {"base": "#0F766E", "adapter": "#A55215"}
    candidate_data = {}
    if candidate_dir is not None:
        for arm in ("target", "uniform", "random"):
            candidate_data[arm] = json.loads(
                (candidate_dir / f"{arm}_summary.json").read_text(encoding="utf-8")
            )
    figure, axes = plt.subplots(figsize=(8.2, 5.5), layout="constrained")
    points = {}
    for arm in labels:
        harness_correct = sum(row["correct"] for row in harness[arm].values())
        harness_total = sum(row["n"] for row in harness[arm].values())
        disease_correct, disease_total = native[arm]["correct"], native[arm]["n"]
        points[arm] = (100 * harness_correct / harness_total, 100 * disease_correct / disease_total)
        point = points[arm]
        left = point[0] <= 50
        offset = (10 if left else -10, 14 if arm == "base" else -14)
        axes.scatter(*point, color=colors[arm], s=90, zorder=3,
                     label=f"{labels[arm]} · {harness_correct}/{harness_total} harness · "
                           f"{disease_correct}/{disease_total} intact")
        axes.annotate(
            f"{labels[arm]}\n{harness_correct}/{harness_total} harness · {disease_correct}/{disease_total} disease",
            xy=point, xytext=offset, textcoords="offset points", color=colors[arm],
            fontweight="medium", ha="left" if left else "right",
            va="bottom" if arm == "base" else "top",
        )
    axes.plot(*zip(points["base"], points["adapter"], strict=True), color="#9CA3AF",
              linestyle="--", linewidth=1.1, zorder=2)
    if candidate_dir is not None:
        candidate_styles = {
            "target": ("#B42318", "*", "Astra target"),
            "uniform": ("#175CD3", "D", "Uniform half-scale"),
            "random": ("#667085", "^", "Random control"),
        }
        for arm, (color, marker, name) in candidate_styles.items():
            summary = candidate_data[arm]
            harness_correct = summary["harness"]["correct"]
            harness_total = summary["harness"]["n"]
            disease_correct = summary["native"]["correct"]
            disease_total = summary["native"]["n"]
            point = (100 * harness_correct / harness_total,
                     100 * disease_correct / disease_total)
            # The target exactly overlaps the full adapter and the random arm
            # is within one answer. Distinct outline markers keep these scores
            # visible without moving the measured coordinates.
            axes.scatter(*point, facecolors="none", edgecolors=color, marker=marker,
                         linewidths=1.8 if marker == "*" else 1.4,
                         s=190 if marker == "*" else 105, zorder=4,
                         label=f"{name} · {harness_correct}/{harness_total} · "
                               f"{disease_correct}/{disease_total}")
        axes.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2,
                    frameon=False, fontsize=8, title="Correct harness / intact disease")
    axes.set(title="Harness skill and disease prediction", xlabel="Correct harness execution (%)",
             ylabel="Intact disease accuracy (%)", xlim=(-5, 105), ylim=(-5, 105))
    axes.set_yticks(range(0, 101, 20))
    axes.set_xticks(range(0, 101, 20))
    axes.grid(axis="y", color="#E2E8F0", linewidth=0.8)
    axes.spines[["top", "right"]].set_visible(False)
    axes.set_axisbelow(True)
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=300, facecolor="white")
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summary", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--candidate-dir", type=Path,
                        help="Directory containing target_summary.json, uniform_summary.json, random_summary.json")
    args = parser.parse_args()
    plot(json.loads(args.summary.read_text(encoding="utf-8")), args.output,
         args.candidate_dir)


if __name__ == "__main__":
    main()
