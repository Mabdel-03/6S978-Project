"""Standalone scientific plots of aggregate fixed-fold diagnostic probes."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline-dir", required=True)
    parser.add_argument("--intact-summary")
    parser.add_argument("--label", required=True)
    parser.add_argument("--output-prefix", required=True)
    args = parser.parse_args()
    root, prefix = Path(args.baseline_dir), Path(args.output_prefix)
    prefix.parent.mkdir(parents=True, exist_ok=True)
    reports = {name: json.loads((root / f"{name}_probes.json").read_text()) for name in ("dev", "held_out", "all")}
    generation = json.loads(Path(args.intact_summary).read_text())["populations"] if args.intact_summary else {}
    table = []
    for minority in (False, True):
        metric = "minority_accuracy" if minority else "accuracy"
        interval = "minority_bootstrap_95" if minority else "bootstrap_95"
        fig, axes = plt.subplots(1, 3, figsize=(13.5, 4), sharey=True)
        for ax, population in zip(axes, ("dev", "held_out", "all")):
            probes = reports[population]["probes"]
            keys = sorted((key for key in probes if key.startswith("residual_after_block_")), key=lambda key: int(key.rsplit("_", 1)[1]))
            layers = [int(key.rsplit("_", 1)[1]) for key in keys]
            score = [probes[key][metric] for key in keys]
            low, high = [probes[key][interval][0] for key in keys], [probes[key][interval][1] for key in keys]
            ax.plot(layers, score, color="#0072B2", lw=1.8, label="Residual probe")
            ax.fill_between(layers, low, high, color="#0072B2", alpha=.13, linewidth=0)
            projected = probes["projected_dna_ref_var_concatenated"]
            ax.axhline(projected[metric], color="#D55E00", ls="--", lw=1.4, label="Projected DNA probe")
            if population in generation:
                ax.axhline(generation[population]["minority_accuracy" if minority else "intact_accuracy"],
                           color="#4A4A4A", ls=":", lw=1.5, label="Generated answers")
            ax.set(title=f"{population.replace('_', ' ').title()} (n={projected['n']})", xlabel="Decoder block (0 = input embedding)", ylim=(0, 1.02), xlim=(0, max(layers)))
            ax.grid(alpha=.18)
            if not minority:
                for key in ("projected_dna_ref_var_concatenated", *keys):
                    record = probes[key]
                    table.append({"population": population, "feature": key,
                                  "accuracy": record["accuracy"], "accuracy_ci_low": record["bootstrap_95"][0],
                                  "accuracy_ci_high": record["bootstrap_95"][1], "minority_accuracy": record["minority_accuracy"],
                                  "minority_ci_low": record["minority_bootstrap_95"][0], "minority_ci_high": record["minority_bootstrap_95"][1]})
        axes[0].set_ylabel("Minority-label accuracy" if minority else "Accuracy")
        fig.suptitle(args.label, fontsize=12)
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="lower center", ncol=3, bbox_to_anchor=(.5, .075), frameon=False)
        fig.text(.5, .015, "Label-fitted diagnostic probes; coefficients excluded from edits. Five genome-grouped folds, seed 0, C=0.1.\nShading: 95% genome bootstrap conditional on fixed out-of-fold predictions; minority draws require a nonzero denominator.",
                 ha="center", va="bottom", fontsize=8)
        fig.subplots_adjust(top=.80, bottom=.30, left=.055, right=.99, wspace=.10)
        suffix = "minority" if minority else "accuracy"
        for extension in ("svg", "png"):
            fig.savefig(prefix.with_name(prefix.name + "_" + suffix).with_suffix("." + extension), dpi=170)
        plt.close(fig)
    with prefix.with_suffix(".csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)
    print(f"Saved probe plots and aggregate CSV under {prefix.parent}.")


if __name__ == "__main__":
    main()
