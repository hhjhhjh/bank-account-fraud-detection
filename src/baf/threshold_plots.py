"""Plot Validation operating-point sensitivity from saved aggregate metrics."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from baf.cli import sha256_file


def make_figures(directory):
    directory = Path(directory)
    manifest = json.loads((directory / "manifest.json").read_text())
    for name, digest in manifest["artifact_sha256"].items():
        if sha256_file(directory / name) != digest:
            raise ValueError(f"Sensitivity artifact changed: {name}")
    report = json.loads((directory / "summary.json").read_text())
    table = pd.read_csv(directory / "operating_points.csv")
    increments = pd.read_csv(directory / "marginal_summary.csv")
    seeds = pd.read_csv(directory / "marginal_by_seed.csv")
    figures = directory / "figures"
    figures.mkdir(exist_ok=True)

    def save(fig, name):
        fig.tight_layout()
        for extension in ("png", "svg"):
            path = figures / f"{name}.{extension}"
            fig.savefig(path, dpi=160)
            if extension == "svg":
                path.write_text("\n".join(s.rstrip() for s in path.read_text().splitlines()) + "\n")
        plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(10, 7))
    for ax, metric, scale, label in zip(axes.flat, ("recall", "precision", "tp", "fp"), (100, 100, 1, 1),
                                      ("Recall (%)", "Precision (%)", "Detected fraud count", "False positive count"), strict=True):
        ax.errorbar(table.fpr_cap * 100, table[f"{metric}_mean"] * scale,
                    yerr=table[f"{metric}_std"] * scale, marker="o", capsize=4, color="#007c83")
        ax.set(xlabel="Validation FPR cap (%)", ylabel=label, xticks=table.fpr_cap * 100, ylim=(0, None))
        ax.grid(alpha=.25)
    fig.suptitle(f"{report['model']}: Validation mean and sample SD across three seeds")
    save(fig, "operating_points")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    labels = [f"{a:.0%} to {b:.0%}" for a, b in zip(increments.from_fpr_cap, increments.to_fpr_cap, strict=True)]
    positions = np.arange(len(labels))
    axes[0].bar(positions, increments.fp_per_added_tp_pooled, color="#007c83", alpha=.8, label="Ratio of summed counts")
    for i, row in increments.iterrows():
        values = seeds[(seeds.from_fpr_cap == row.from_fpr_cap) & (seeds.to_fpr_cap == row.to_fpr_cap)].fp_per_added_tp
        axes[0].scatter(i + np.linspace(-.08, .08, len(values)), values, color="#b06a12", s=20,
                        label="Individual seeds" if i == 0 else None)
    axes[0].set(ylabel="Additional false positives per additional detected fraud")
    axes[0].legend(fontsize=8)
    axes[1].bar(positions, increments.incremental_precision_pooled * 100, color="#b06a12")
    axes[1].set(ylabel="Precision among additional alerts (%)")
    for ax in axes:
        ax.set(xticks=positions, xticklabels=labels, xlabel="Increase in Validation FPR cap", ylim=(0, None))
        ax.grid(axis="y", alpha=.25)
    fig.suptitle("Marginal tradeoffs — pooled counts from three Validation runs")
    save(fig, "marginal_tradeoffs")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=Path("results/reference/threshold-sensitivity"))
    args = parser.parse_args()
    make_figures(args.directory)


if __name__ == "__main__":
    main()
