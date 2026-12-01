"""Post-hoc Validation-only operating-point analysis from frozen predictions."""

import argparse
import json
import math
import tomllib
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import average_precision_score

from baf.cli import sha256_file, write_json
from baf.evaluation import select_threshold, validate_scores
from baf.selected_validation import evaluate_selected, load_selected_config


def load_config(path):
    path = Path(path).resolve()
    config = tomllib.loads(path.read_text())
    config["validation_config"] = load_selected_config(path.parent.parent / config["validation_config"])
    config["output_dir"] = str(path.parent.parent / config["output_dir"])
    return config


def validate_caps(caps):
    if (len(caps) < 2 or any(isinstance(c, bool) or not isinstance(c, (int, float))
                            or not math.isfinite(c) or not 0 < c < 1 for c in caps)
            or any(b <= a for a, b in zip(caps, caps[1:]))):
        raise ValueError("FPR caps must be finite, strictly increasing numbers between zero and one")


def sweep_scores(labels, scores, seed, caps):
    validate_caps(caps)
    labels, scores = validate_scores(labels, scores)
    rows = []
    for cap in caps:
        point = select_threshold(labels, scores, cap)
        rows.append({"seed": seed, "fpr_cap": cap,
                     **{k: v for k, v in point.items() if k != "confusion_matrix"},
                     "flagged": point["tp"] + point["fp"],
                     "flagged_fraction": (point["tp"] + point["fp"]) / len(labels)})
    table = pd.DataFrame(rows)
    if np.any(np.diff(table.tp) < 0) or np.any(np.diff(table.fp) < 0) or np.any(np.diff(table.threshold) > 0):
        raise ValueError("Operating points must be nested as FPR cap increases")
    return table


def marginal_tradeoffs(table):
    rows = []
    for seed, points in table.groupby("seed"):
        records = points.sort_values("fpr_cap").to_dict("records")
        for before, after in zip(records, records[1:]):
            tp, fp = int(after["tp"] - before["tp"]), int(after["fp"] - before["fp"])
            if min(tp, fp) < 0:
                raise ValueError("Marginal counts must be nonnegative")
            rows.append({"seed": int(seed), "from_fpr_cap": before["fpr_cap"], "to_fpr_cap": after["fpr_cap"],
                         "added_tp": tp, "added_fp": fp, "added_alerts": tp + fp,
                         "recall_gain_pp": 100 * (after["recall"] - before["recall"]),
                         "fpr_gain_pp": 100 * (after["fpr"] - before["fpr"]),
                         "fp_per_added_tp": fp / tp if tp else np.nan,
                         "incremental_precision": tp / (tp + fp) if tp + fp else np.nan})
    return pd.DataFrame(rows)


def summarize_marginals(table):
    keys = ["from_fpr_cap", "to_fpr_cap"]
    metrics = ["added_tp", "added_fp", "added_alerts", "recall_gain_pp", "fpr_gain_pp",
               "fp_per_added_tp", "incremental_precision"]
    summary = table.groupby(keys)[metrics].agg(["mean", "std"])
    summary.columns = ["_".join(c) for c in summary.columns]
    summary["defined_ratio_seeds"] = table.groupby(keys).fp_per_added_tp.count()
    totals = table.groupby(keys)[["added_tp", "added_fp"]].sum()
    summary["fp_per_added_tp_pooled"] = totals.added_fp / totals.added_tp.replace(0, np.nan)
    summary["incremental_precision_pooled"] = totals.added_tp / (totals.added_tp + totals.added_fp).replace(0, np.nan)
    return summary.reset_index()


def records_with_nulls(table):
    return table.astype(object).where(pd.notna(table), None).to_dict("records")


def run_sensitivity(config):
    caps = config["fpr_caps"]
    validate_caps(caps)
    validation_config = config["validation_config"]
    source = Path(validation_config["output_dir"])
    source_manifest = source / "manifest.json"
    if not source_manifest.is_file():
        raise ValueError("Complete the frozen Validation evaluation before this analysis")
    # An existing manifest makes the original evaluator verify and reuse its cache.
    validation = evaluate_selected(validation_config)
    frozen = json.loads(source_manifest.read_text())
    if validation["split"] != "validation" or frozen["stage"] != "post_search_validation":
        raise ValueError("Sensitivity analysis requires frozen Validation predictions")
    model = frozen["xai_selection"]["model"]
    runs = sorted((r for r in validation["runs"] if r["model"] == model), key=lambda r: r["seed"])
    if [r["seed"] for r in runs] != [42, 43, 44]:
        raise ValueError("Use the preselected model with all three original seeds")
    prediction_names = [f"predictions/{r['run_name']}.npz" for r in runs]
    inputs = {
        "validation_manifest_sha256": sha256_file(source_manifest),
        "validation_report_sha256": sha256_file(source / "validation.json"),
        "prediction_sha256": {n: frozen["artifact_sha256"][n] for n in prediction_names},
        "model": model, "seeds": [42, 43, 44], "fpr_caps": caps,
        "numpy_version": np.__version__, "scikit_learn_version": sklearn.__version__,
        "code_sha256": {n: sha256_file(Path(__file__).parent / n) for n in ("threshold_sensitivity.py", "evaluation.py")},
    }
    output = Path(config["output_dir"])
    if output.resolve() == source.resolve() or output.resolve().is_relative_to(source.resolve()):
        raise ValueError("Keep supplementary outputs separate from frozen Validation results")
    if output.exists():
        if not (output / "manifest.json").is_file():
            raise FileExistsError("Incomplete sensitivity analysis preserved; use a new output directory")
        manifest = json.loads((output / "manifest.json").read_text())
        if manifest["inputs"] != inputs:
            raise ValueError("Sensitivity inputs or settings changed")
        for name, digest in manifest["artifact_sha256"].items():
            if not (output / name).is_file() or sha256_file(output / name) != digest:
                raise ValueError(f"Sensitivity artifact changed or missing: {name}")
        return json.loads((output / "summary.json").read_text())

    tables, labels_reference = [], None
    for run, name in zip(runs, prediction_names, strict=True):
        with np.load(source / name, allow_pickle=False) as data:
            labels, scores = validate_scores(data["labels"], data["scores"])
        if len(labels) != validation["rows"] or int(labels.sum()) != validation["fraud_count"]:
            raise ValueError("Prediction population differs from the frozen Validation report")
        if labels_reference is not None and not np.array_equal(labels, labels_reference):
            raise ValueError("Validation labels differ across seeds")
        labels_reference = labels
        if not math.isclose(average_precision_score(labels, scores), run["ap"], abs_tol=1e-12, rel_tol=0):
            raise ValueError("Cached Validation AP differs from the frozen report")
        table = sweep_scores(labels, scores, run["seed"], caps)
        for original in run["operating_points"]:
            if original["fpr_cap"] in caps:
                point = table[table.fpr_cap == original["fpr_cap"]].iloc[0]
                if any(point[k] != original[k] for k in ("threshold", "tp", "fp", "tn", "fn")):
                    raise ValueError("Existing frozen operating point differs")
        tables.append(table)
    table = pd.concat(tables, ignore_index=True)
    metrics = ["threshold", "fpr", "recall", "precision", "f1", "tp", "fp", "tn", "fn", "flagged", "flagged_fraction"]
    summary = table.groupby("fpr_cap")[metrics].agg(["mean", "std"])
    summary.columns = ["_".join(c) for c in summary.columns]
    summary = summary.reset_index()
    marginals = marginal_tradeoffs(table)
    marginal_summary = summarize_marginals(marginals)
    report = {
        "stage": "supplementary_posthoc_validation_sensitivity", "split": "validation", "month": 6,
        "model": model, "seeds": [42, 43, 44], "rows": validation["rows"], "fraud_count": validation["fraud_count"],
        "fpr_caps": caps, "test_used": False, "refit": False, "inference_executed": False,
        "selected_fpr_cap": None,
        "scope": "Exploratory operating-point analysis added after the original Test evaluation; original choices stay frozen",
        "decision": "fraud_logit >= threshold",
        "threshold_selection": validation["threshold_selection"],
        "cost_interpretation": "Added FP per added TP is the break-even missed-fraud/false-positive cost ratio for each adjacent interval, assuming constant additive costs",
        "selection_note": "No unique optimal cap is selected without a cost or review-capacity criterion",
        "aggregation": "Mean and sample SD across three seeds; pooled marginal ratios divide summed counts, not averaged ratios",
        "undefined_ratios": "No additional detected fraud gives an undefined FP-per-added-TP ratio; stored as null/blank, not zero",
        "operating_points": records_with_nulls(summary), "marginal_tradeoffs": records_with_nulls(marginal_summary),
    }
    output.mkdir(parents=True)
    table.to_csv(output / "by_seed.csv", index=False)
    summary.to_csv(output / "operating_points.csv", index=False)
    marginals.to_csv(output / "marginal_by_seed.csv", index=False)
    marginal_summary.to_csv(output / "marginal_summary.csv", index=False)
    write_json(output / "summary.json", report)
    write_json(output / "manifest.json", {"inputs": inputs, "artifact_sha256": {
        p.name: sha256_file(p) for p in sorted(output.iterdir()) if p.is_file()}})
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/threshold-sensitivity.toml"))
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    try:
        config = load_config(args.config)
        if args.output_dir is not None:
            config["output_dir"] = str(args.output_dir.resolve())
        result = run_sensitivity(config)
        print(json.dumps({k: result[k] for k in ("model", "fpr_caps", "test_used", "selected_fpr_cap")}, indent=2))
    except (ValueError, KeyError, OSError) as error:
        parser.exit(2, f"error: {error}\n")


if __name__ == "__main__":
    main()
