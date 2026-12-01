"""Plot final error profiles and attribution summaries without model selection."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd

from baf.cli import sha256_file
from baf.final_test import relative_file


def make_figures(directory):
    directory = Path(directory)
    manifest = json.loads((directory / "manifest.json").read_text())
    for name, digest in manifest["artifact_sha256"].items():
        if sha256_file(relative_file(directory, name)) != digest:
            raise ValueError(f"Analysis artifact changed: {name}")
    summary = json.loads((directory / "summary.json").read_text())
    importance = pd.read_csv(directory / "global_importance.csv")
    cohort = pd.read_csv(directory / "cohort_importance.csv")
    cohort = cohort[cohort.sample_size == summary["settings"]["cohort_rows"]]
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

    selected = importance.iloc[:12].iloc[::-1]
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.barh(selected.feature, selected.mean_absolute_grouped_attribution, color="#007c83")
    ax.set(xlabel="Mean absolute grouped contribution to fraud logit",
           title=f"FT-Transformer: population sample n={summary['population']['rows']} ({summary['population']['fraud_rows']} fraud)")
    save(fig, "global_importance")

    for kind, metric in (("absolute", "mean_absolute_attribution"), ("signed", "mean_signed_attribution")):
        fig, axes = plt.subplots(1, 2, figsize=(13, 6))
        for ax, pair in zip(axes, (("TP", "FN"), ("FP", "TN")), strict=True):
            first, second = [cohort[cohort.group == name].set_index("feature") for name in pair]
            rank = first[metric] + second[metric] if kind == "absolute" else (first[metric] - second[metric]).abs()
            top = rank.nlargest(10).iloc[::-1].index
            y = np.arange(len(top))
            for offset, name, values, color in ((-.18, pair[0], first, "#007c83"), (.18, pair[1], second, "#b06a12")):
                ax.barh(y + offset, values.loc[top, metric], height=.34, label=f"{name}, n={summary['settings']['cohort_rows']}", color=color)
            ax.set(yticks=y, yticklabels=top, xlabel=f"Mean {kind} grouped logit contribution", title=f"{pair[0]} vs {pair[1]} — outcome samples")
            ax.axvline(0, color="gray", linewidth=.8)
            ax.legend()
        save(fig, f"cohort_{kind}")

    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    for ax, (outcome, case) in zip(axes.flat, summary["cases"].items(), strict=True):
        values = pd.Series(case["attributions"])
        top = values.abs().nlargest(8).iloc[::-1].index
        ax.barh(top, values.loc[top], color=["#b44335" if value > 0 else "#2e6a9e" for value in values.loc[top]])
        ax.axvline(0, color="gray", linewidth=.8)
        ax.set(xlabel="Contribution relative to transformed Train mean",
               title=f"{outcome}: logit {case['logit']:.2f}, threshold {case['threshold']:.2f}")
    save(fig, "local_cases")

    numeric = pd.read_csv(directory / "numeric_error_profiles.csv")
    top = [name for name in importance.feature if name in set(numeric.feature)][:6]
    fig, axes = plt.subplots(2, 3, figsize=(13, 7))
    for ax, name in zip(axes.flat, top, strict=False):
        values = numeric[numeric.feature == name].set_index("outcome").loc[["TP", "FN", "FP", "TN"]]
        y = np.arange(4)
        ax.errorbar(values["median"], y, xerr=np.vstack([values["median"] - values.q25, values.q75 - values["median"]]), fmt="o", color="#007c83", capsize=4)
        ax.set(yticks=y, yticklabels=values.index, xlabel="Non-missing raw median and interquartile range", title=name)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
        ax.xaxis.label.set_fontsize(8)
        ax.grid(axis="x", alpha=.25)
    for ax in list(axes.flat)[len(top):]:
        ax.set_visible(False)
    save(fig, "numeric_error_profiles")

    sensitivity = pd.read_csv(directory / "baseline_sensitivity.csv")
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.scatter(sensitivity.train_mean_importance, sensitivity.actual_train_row_importance, color="#007c83")
    maximum = max(sensitivity.train_mean_importance.max(), sensitivity.actual_train_row_importance.max()) * 1.05
    ax.plot([0, maximum], [0, maximum], linestyle="--", color="gray")
    ax.set(xlabel="Mean absolute IG: Train mean baseline", ylabel="Mean absolute IG: actual Train row baseline",
           title=f"Baseline sensitivity — outcome-balanced n={summary['baseline_sensitivity']['sample_rows']}")
    save(fig, "baseline_sensitivity")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=Path("results/reference/final-analysis"))
    args = parser.parse_args()
    make_figures(args.directory)


if __name__ == "__main__":
    main()
