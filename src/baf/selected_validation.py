"""Evaluate the selected learning rates on Validation without changing search code."""

import argparse
import json
import platform
import shutil
import time
import tomllib
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

from baf.cli import sha256_file, write_json
from baf.evaluation import load_frozen_model, predict_logits, select_threshold, validate_scores
from baf.lr_search import (
    _read_run, candidate_jobs, load_search_config, prepare_search, repetition_jobs, write_run_tables,
)
from baf.runtime import resolve_device
from baf.train import load_training_data


def load_selected_config(path):
    path = Path(path).resolve()
    config = tomllib.loads(path.read_text())
    for key in ("search_config", "output_dir", "fixed_dir"):
        if key in config:
            config[key] = str(path.parent.parent / config[key])
    return config


def frozen_decisions(report, config):
    runs = report["runs"]
    averages = pd.DataFrame([{"model": r["model"], "ap": r["ap"]} for r in runs]).groupby("model")["ap"].mean()
    winner = sorted(averages.index, key=lambda model: (-averages[model], model))[0]
    return {
        "thresholds": [{k: run[k] for k in ("model", "seed", "checkpoint", "checkpoint_sha256", "operating_points")} for run in runs],
        "xai_selection": {"model": winner, "criterion": "maximum three-seed mean Validation AP; exact ties by model ID",
                          "seed": config["xai_seed"], "fpr_cap": config["xai_fpr_cap"],
                          "output": "fraud_logit", "baseline": "transformed Train mean"},
    }


def evaluate_selected(config):
    context = prepare_search(load_search_config(config["search_config"]))
    records = [_read_run(j, context["epochs"]) for j in repetition_jobs(context)]
    selection_path = Path(context["output_dir"]) / "selection.json"
    arrays, fingerprints = load_training_data(Path(context["processed_dir"]))
    features, labels = arrays["validation"]
    device = resolve_device(config["device"], torch)
    caps = config["fpr_caps"]
    if caps != [0.01, 0.05] or config["xai_fpr_cap"] not in caps or config["xai_seed"] not in context["seeds"]:
        raise ValueError("Use the predeclared FPR caps and a configured XAI seed")
    environment = {"device": device, "torch": str(torch.__version__), "numpy": np.__version__,
                   "scikit_learn": sklearn.__version__, "python": platform.python_version()}
    checkpoints = [
        {"model": r["model"].upper(), "seed": r["seed"],
         "checkpoint": str((Path(r["run_dir"]) / "best.pt").relative_to(context["checkpoint_dir"])),
         "files_sha256": r["files_sha256"], "signature": r["signature"],
         "epoch": r["metrics"]["best_epoch"]}
        for r in records
    ]
    inputs = {
        "search_protocol_sha256": context["protocol_sha256"],
        "selection_sha256": sha256_file(selection_path), "data": fingerprints,
        "checkpoints": checkpoints, "environment": environment, "batch_size": config["batch_size"],
        "fpr_caps": caps, "xai_seed": config["xai_seed"], "xai_fpr_cap": config["xai_fpr_cap"],
        "evaluation_code_sha256": {n: sha256_file(Path(__file__).parent / n) for n in
                                   ("selected_validation.py", "evaluation.py", "train.py")},
    }
    if "fixed_dir" in config:
        fixed = Path(config["fixed_dir"])
        old = json.loads((fixed / "validation.json").read_text())
        if old["data"] != fingerprints or old["split"] != "validation":
            raise ValueError("Fixed comparison dataset differs")
        inputs["fixed_comparison_sha256"] = {n: sha256_file(fixed / n) for n in
                                            ("validation.json", "validation_summary.csv", "training_summary.csv")}
    output = Path(config["output_dir"])
    if output.exists():
        manifest_path = output / "manifest.json"
        if not manifest_path.is_file():
            raise FileExistsError(f"Incomplete evaluation preserved: {output}; choose a new output directory")
        manifest = json.loads(manifest_path.read_text())
        if manifest["inputs"] != inputs:
            raise ValueError("Evaluation inputs or settings changed; choose a new output directory")
        for name, digest in manifest["artifact_sha256"].items():
            path = output / name
            if not path.is_file() or sha256_file(path) != digest:
                raise ValueError(f"Evaluation artifact changed or missing: {name}")
        report = json.loads((output / "validation.json").read_text())
        if any(manifest[key] != value for key, value in frozen_decisions(report, config).items()):
            raise ValueError("Frozen decisions differ from verified Validation results")
        return report

    output.mkdir(parents=True)
    predictions = output / "predictions"
    predictions.mkdir()
    results, rows = [], []
    for record, checkpoint in zip(records, checkpoints, strict=True):
        model, state = load_frozen_model(Path(context["checkpoint_dir"]) / checkpoint["checkpoint"], fingerprints, device)
        started = time.perf_counter()
        checked, scores = validate_scores(labels, predict_logits(model, features, config["batch_size"], device))
        ap = float(average_precision_score(checked, scores))
        if abs(ap - state["validation_ap"]) > 0.0001:
            raise ValueError(f"Validation AP differs from saved checkpoint: {checkpoint['checkpoint']}")
        name = f"{record['model']}-{Path(record['run_dir']).name}"
        np.savez_compressed(predictions / f"{name}.npz", scores=scores, labels=labels)
        result = {
            "run_name": name, "model": record["model"].upper(), "seed": record["seed"],
            "checkpoint": checkpoint["checkpoint"], "checkpoint_sha256": record["files_sha256"]["best.pt"],
            "checkpoint_epoch": state["epoch"], "signature": state["signature"], "ap": ap,
            "training_validation_ap": state["validation_ap"], "ap_difference_from_training": ap - state["validation_ap"],
            "roc_auc": float(roc_auc_score(labels, scores)), "inference_seconds": time.perf_counter() - started,
            "trainable_parameters": record["trainable_parameters"], "operating_points": [],
        }
        for cap in caps:
            metrics = select_threshold(labels, scores, cap)
            result["operating_points"].append({"fpr_cap": cap, **metrics})
            rows.append({"model": result["model"], "seed": result["seed"], "learning_rate": record["learning_rate"],
                         "fpr_cap": cap, "ap": ap, "roc_auc": result["roc_auc"],
                         **{k: v for k, v in metrics.items() if k != "confusion_matrix"}})
        results.append(result)
        print(f"{name}: AP={ap:.6f}, Recall={[(p['fpr_cap'], round(p['recall'], 6)) for p in result['operating_points']]}", flush=True)

    table = pd.DataFrame(rows)
    table.to_csv(output / "validation_by_seed.csv", index=False)
    metrics = ["ap", "roc_auc", "threshold", "fpr", "precision", "recall", "f1", "tp", "tn", "fp", "fn"]
    summary = table.groupby(["model", "fpr_cap"])[metrics].agg(["mean", "std"])
    summary.columns = ["_".join(c) for c in summary.columns]
    summary.reset_index().to_csv(output / "validation_summary.csv", index=False)
    report = {
        "split": "validation", "month": 6, "rows": len(labels), "fraud_count": int(labels.sum()),
        "score": "fraud_logit", "decision": "score >= threshold",
        "threshold_selection": "maximize recall, minimize FPR, then maximize threshold; whole score ties",
        "evaluation_environment": environment, "data": fingerprints, "runs": results,
        "search_protocol_sha256": context["protocol_sha256"], "selection_sha256": inputs["selection_sha256"],
    }
    write_json(output / "validation.json", report)
    write_run_tables(records, output)
    write_json(output / "training_runs.json", {"protocol_sha256": context["protocol_sha256"], "runs": records})
    shutil.copyfile(selection_path, output / "learning_rate_selection.json")
    candidates = [_read_run(j, context["epochs"]) for j in candidate_jobs(context)]
    pd.DataFrame([{
        "model": r["model"].upper(), "seed": r["seed"], "learning_rate": r["learning_rate"],
        "validation_ap": r["metrics"]["best_validation_ap"], "best_epoch": r["metrics"]["best_epoch"],
        "completed_epochs": len(r["metrics"]["history"]), "stop_reason": r["metrics"]["stop_reason"],
        "seconds": r["metrics"]["total_epoch_seconds"],
    } for r in candidates]).to_csv(output / "candidate_by_seed.csv", index=False)
    if "fixed_dir" in config:
        fixed = pd.read_csv(Path(config["fixed_dir"]) / "validation_summary.csv")
        current = summary.reset_index()
        comparison = fixed.merge(current, on=["model", "fpr_cap"], suffixes=("_fixed", "_selected"), validate="one_to_one")
        if len(comparison) != len(current):
            raise ValueError("Fixed and selected comparison rows differ")
        comparison["ap_delta"] = comparison.ap_mean_selected - comparison.ap_mean_fixed
        comparison["recall_delta"] = comparison.recall_mean_selected - comparison.recall_mean_fixed
        comparison.to_csv(output / "fixed_vs_selected.csv", index=False)
    artifacts = {str(p.relative_to(output)): sha256_file(p) for p in sorted(output.rglob("*")) if p.is_file()}
    manifest = {
        "stage": "post_search_validation", "inputs": inputs, "artifact_sha256": artifacts,
        **frozen_decisions(report, config),
        "test_evaluation_in_this_run": False,
        "limitation": "Learning rate selected with seed 42, which is also included in the three-seed report.",
    }
    write_json(output / "manifest.json", manifest)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/selected-lr-validation.toml"))
    parser.add_argument("--output-dir", type=Path, help="Use a fresh directory to preserve existing evaluations")
    args = parser.parse_args()
    try:
        config = load_selected_config(args.config)
        if args.output_dir is not None:
            config["output_dir"] = str(args.output_dir.resolve())
        evaluate_selected(config)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(2, f"error: {error}\n")


if __name__ == "__main__":
    main()
