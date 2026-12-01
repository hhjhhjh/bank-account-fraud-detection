"""Plot saved Test metrics without choosing models or thresholds."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve

from baf.cli import sha256_file
from baf.final_test import relative_file


def make_figures(directory):
    directory = Path(directory)
    manifest = json.loads((directory / "manifest.json").read_text())
    for name, digest in manifest["artifact_sha256"].items():
        if sha256_file(relative_file(directory, name)) != digest:
            raise ValueError(f"Test artifact changed: {name}")
    report = json.loads((directory / "test.json").read_text())
    summary = pd.read_csv(directory / "test_summary.csv")
    comparison = pd.read_csv(directory / "validation_vs_test.csv")
    models = sorted(summary.model.unique())
    colors = plt.get_cmap("tab10")(np.arange(len(models)))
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

    fig, ax = plt.subplots(figsize=(8, 4))
    x = np.arange(len(models))
    subset = comparison[comparison.validation_fpr_cap == 0.01]
    for offset, split, color in ((-0.18, "validation", "steelblue"), (0.18, "test", "darkorange")):
        grouped = subset.groupby("model")[f"ap_{split}"].agg(["mean", "std"]).loc[models]
        ax.bar(x + offset, grouped["mean"], width=0.34, yerr=grouped["std"], color=color, capsize=3, label=split.capitalize())
    ax.set(xticks=x, xticklabels=models, ylabel="AP — mean and sample SD", title="Frozen checkpoints: Validation vs Test")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    save(fig, "validation_vs_test_ap")

    fig, axes = plt.subplots(2, 2, figsize=(10, 7))
    for column, cap in enumerate((0.01, 0.05)):
        subset = summary[summary.validation_fpr_cap == cap].set_index("model").loc[models]
        for row, metric, label in ((0, "fpr", "Actual Test FPR (%)"), (1, "recall", "Test Recall (%)")):
            ax = axes[row, column]
            ax.bar(models, subset[f"{metric}_mean"] * 100, yerr=subset[f"{metric}_std"] * 100, color=colors, capsize=3)
            ax.set(ylabel=label, title=f"Thresholds from Validation FPR <= {cap:.0%}")
            ax.grid(axis="y", alpha=0.25)
            if metric == "fpr":
                ax.axhline(cap * 100, color="red", linestyle="--", label="Validation cap")
                ax.legend(fontsize=8)
    save(fig, "test_operating_points")

    fig, ax = plt.subplots(figsize=(7, 4.5))
    seed = report["frozen_selection"]["seed"]
    for model, color in zip(models, colors, strict=True):
        run = next(r for r in report["runs"] if r["model"] == model and r["seed"] == seed)
        with np.load(directory / "predictions" / f"{run['run_name']}.npz", allow_pickle=False) as data:
            precision, recall, _ = precision_recall_curve(data["labels"], data["scores"])
        ax.step(recall, precision, where="post", color=color, label=f"{model}: AP {run['ap']:.4f}")
    ax.axhline(report["fraud_count"] / report["rows"], color="gray", linestyle=":", label="Test fraud prevalence")
    ax.set(xlabel="Recall", ylabel="Precision", title=f"Test PR curves — predeclared seed {seed}", xlim=(0, 1), ylim=(0, 1))
    ax.legend(fontsize=8)
    save(fig, "test_pr_seed42")

    chosen = report["frozen_selection"]["model"]
    run = next(r for r in report["runs"] if r["model"] == chosen and r["seed"] == seed)
    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    for ax, point in zip(axes, run["operating_points"], strict=True):
        matrix = np.asarray(point["confusion_matrix"])
        ax.imshow(matrix, cmap="Blues")
        for row in (0, 1):
            for column in (0, 1):
                ax.text(column, row, f"{matrix[row, column]:,}", ha="center", va="center",
                        color="white" if matrix[row, column] > matrix.max() / 2 else "black")
        ax.set(xticks=[0, 1], xticklabels=["Normal", "Fraud"], yticks=[0, 1], yticklabels=["Normal", "Fraud"],
               xlabel="Predicted", ylabel="Actual",
               title=f"{chosen}, seed {seed}: Validation cap {point['validation_fpr_cap']:.0%}")
    save(fig, "selected_model_confusion")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=Path("results/reference/final-test"))
    args = parser.parse_args()
    make_figures(args.directory)


if __name__ == "__main__":
    main()
