"""Evaluate Test month 7 with checkpoints and thresholds frozen on Validation."""

import argparse
import json
import platform
import time
import tomllib
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

from baf.cli import sha256_file, write_json
from baf.evaluation import load_frozen_model, predict_logits, threshold_metrics, validate_scores
from baf.lr_search import load_search_config
from baf.runtime import resolve_device
from baf.selected_validation import evaluate_selected, load_selected_config


def load_config(path):
    path = Path(path).resolve()
    config = tomllib.loads(path.read_text())
    for key in ("validation_config", "output_dir"):
        config[key] = str(path.parent.parent / config[key])
    return config


def relative_file(directory, name):
    path = Path(name)
    if path.is_absolute() or ".." in path.parts:
        raise ValueError("Expected a relative artifact or checkpoint path")
    return Path(directory) / path


def load_test_data(directory, expected_data):
    directory = Path(directory)
    manifest = json.loads((directory / "manifest.json").read_text())
    mapping = json.loads((directory / "feature_mapping.json").read_text())
    if manifest.get("mode") != "full" or manifest["source_sha256"] != expected_data["source_sha256"]:
        raise ValueError("Test must use the full frozen source dataset")
    rows = manifest["prepared_rows"]["test"]
    features = np.load(directory / "test_X.npy", mmap_mode="r", allow_pickle=False)
    labels = np.load(directory / "test_y.npy", mmap_mode="r", allow_pickle=False)
    if features.dtype != np.float32 or features.shape != (rows, len(mapping)) or not np.isfinite(features).all():
        raise ValueError("Test features must have the frozen input dimension, float32 dtype and finite values")
    if labels.dtype != np.int64 or labels.shape != (rows,) or not np.array_equal(np.unique(labels), [0, 1]):
        raise ValueError("Test labels must have both binary classes as int64 and match Test rows")
    ids = {}
    for split in ("train", "validation", "test"):
        values = np.load(directory / f"{split}_row_ids.npy", mmap_mode="r", allow_pickle=False)
        if (values.dtype != np.int64 or values.shape != (manifest["prepared_rows"][split],)
                or not len(values) or values[0] < 0 or np.any(values[1:] <= values[:-1])):
            raise ValueError(f"Invalid or duplicated source row IDs: {split}")
        ids[split] = values
    for first, second in (("train", "validation"), ("train", "test"), ("validation", "test")):
        if np.intersect1d(ids[first], ids[second], assume_unique=True).size:
            raise ValueError(f"Source row IDs overlap: {first}, {second}")
    if "audit" in manifest:
        source_rows = manifest["audit"]["rows"]
        if sum(len(x) for x in ids.values()) != source_rows or max(int(x[-1]) for x in ids.values()) >= source_rows:
            raise ValueError("Source row IDs must cover the complete source file")
    files = ["manifest.json", "test_X.npy", "test_y.npy", "feature_mapping.json"]
    files += [f"{split}_row_ids.npy" for split in ids]
    return features, labels, ids["test"], {name: sha256_file(directory / name) for name in files}


def evaluate_test(config):
    validation_config = load_selected_config(config["validation_config"])
    validation_dir = Path(validation_config["output_dir"])
    validation_manifest = validation_dir / "manifest.json"
    if not validation_manifest.is_file():
        raise ValueError("A completed, frozen Validation evaluation is required before Test")
    # Existing Validation artifacts are verified and reused; no selection or inference occurs.
    validation = evaluate_selected(validation_config)
    frozen = json.loads(validation_manifest.read_text())
    if frozen["stage"] != "post_search_validation" or frozen["test_evaluation_in_this_run"] is not False:
        raise ValueError("Unexpected Validation freeze stage")
    search = load_search_config(validation_config["search_config"])
    device = resolve_device(config["device"], torch)
    if type(config["batch_size"]) is not int or config["batch_size"] < 1:
        raise ValueError("batch_size must be a positive integer")
    environment = {"device": device, "torch": str(torch.__version__), "numpy": np.__version__,
                   "scikit_learn": sklearn.__version__, "python": platform.python_version()}
    freeze = {
        "validation_manifest_sha256": sha256_file(validation_manifest),
        "validation_report_sha256": sha256_file(validation_dir / "validation.json"),
        "search_protocol_sha256": frozen["inputs"]["search_protocol_sha256"],
        "validation_data": validation["data"], "thresholds": frozen["thresholds"],
        "frozen_selection": frozen["xai_selection"], "environment": environment,
        "batch_size": config["batch_size"],
        "evaluation_code_sha256": {name: sha256_file(Path(__file__).parent / name) for name in
                                   ("final_test.py", "selected_validation.py", "evaluation.py", "train.py")},
        "rule": "Reuse every Validation checkpoint and threshold; never select with Test",
    }
    output = Path(config["output_dir"])
    if output.exists():
        if not (output / "manifest.json").is_file():
            raise FileExistsError(f"Incomplete Test evaluation preserved: {output}; choose a new output directory")
        if json.loads((output / "freeze.json").read_text()) != freeze:
            raise ValueError("Frozen Test inputs or settings changed")
    else:
        output.mkdir(parents=True)
        # Persist all decisions before opening Test arrays for the first time.
        write_json(output / "freeze.json", freeze)
    features, labels, row_ids, test_files = load_test_data(search["processed_dir"], validation["data"])
    inputs = {"freeze_sha256": sha256_file(output / "freeze.json"), "test_files_sha256": test_files}
    if (output / "manifest.json").is_file():
        manifest = json.loads((output / "manifest.json").read_text())
        if manifest["inputs"] != inputs:
            raise ValueError("Test inputs or settings changed")
        for name, digest in manifest["artifact_sha256"].items():
            path = relative_file(output, name)
            if not path.is_file() or sha256_file(path) != digest:
                raise ValueError(f"Test artifact changed or missing: {name}")
        return json.loads((output / "test.json").read_text())

    predictions = output / "predictions"
    predictions.mkdir()
    runs, rows = [], []
    for source in validation["runs"]:
        checkpoint = relative_file(search["checkpoint_dir"], source["checkpoint"])
        if sha256_file(checkpoint) != source["checkpoint_sha256"]:
            raise ValueError(f"Frozen checkpoint changed: {checkpoint}")
        model, state = load_frozen_model(checkpoint, validation["data"], device)
        if state["signature"] != source["signature"] or state["epoch"] != source["checkpoint_epoch"]:
            raise ValueError("Frozen checkpoint signature or epoch differs")
        started = time.perf_counter()
        _, scores = validate_scores(labels, predict_logits(model, features, config["batch_size"], device))
        seconds = time.perf_counter() - started
        run = {k: source[k] for k in ("run_name", "model", "seed", "checkpoint", "checkpoint_sha256", "checkpoint_epoch", "signature", "trainable_parameters")}
        run.update(ap=float(average_precision_score(labels, scores)), roc_auc=float(roc_auc_score(labels, scores)),
                   inference_seconds=seconds, operating_points=[])
        for original in source["operating_points"]:
            cap = original["fpr_cap"]
            metrics = threshold_metrics(labels, scores, original["threshold"])
            point = {"validation_fpr_cap": cap, "fpr_cap_exceeded": metrics["fpr"] > cap, **metrics}
            run["operating_points"].append(point)
            rows.append({"model": run["model"], "seed": run["seed"],
                         "learning_rate": run["signature"]["learning_rate"], "ap": run["ap"], "roc_auc": run["roc_auc"],
                         **{k: v for k, v in point.items() if k != "confusion_matrix"}})
        np.savez_compressed(predictions / f"{run['run_name']}.npz", scores=scores, labels=labels, row_ids=row_ids)
        runs.append(run)
        print(f"{run['run_name']}: Test AP={run['ap']:.6f}; "
              f"FPR/Recall={[(round(p['fpr'], 6), round(p['recall'], 6)) for p in run['operating_points']]}", flush=True)
    table = pd.DataFrame(rows)
    table.to_csv(output / "test_by_seed.csv", index=False)
    metrics = ["ap", "roc_auc", "threshold", "fpr", "precision", "recall", "f1", "tp", "tn", "fp", "fn"]
    keys = ["model", "validation_fpr_cap"]
    summary = table.groupby(keys)[metrics].agg(["mean", "std"])
    summary.columns = ["_".join(c) for c in summary.columns]
    summary["fpr_cap_exceeded_count"] = table.groupby(keys)["fpr_cap_exceeded"].sum()
    summary.reset_index().to_csv(output / "test_summary.csv", index=False)
    original = pd.read_csv(validation_dir / "validation_by_seed.csv").rename(columns={"fpr_cap": "validation_fpr_cap"})
    comparison = original.merge(table, on=[*keys, "seed", "learning_rate"], suffixes=("_validation", "_test"), validate="one_to_one")
    if len(comparison) != len(table):
        raise ValueError("Validation/Test model and seed rows differ")
    for metric in ("ap", "roc_auc", "fpr", "precision", "recall", "f1"):
        comparison[f"{metric}_delta"] = comparison[f"{metric}_test"] - comparison[f"{metric}_validation"]
    comparison.to_csv(output / "validation_vs_test.csv", index=False)
    report = {
        "split": "test", "month": 7, "rows": len(labels), "fraud_count": int(labels.sum()),
        "score": "fraud_logit", "decision": "score >= threshold", "threshold_source": "Validation month 6 only",
        "model_selection_source": "Validation only; Test does not change the selected model",
        "frozen_selection": freeze["frozen_selection"], "validation_manifest_sha256": freeze["validation_manifest_sha256"],
        "data": {"validation_data": validation["data"], "test_files_sha256": test_files},
        "evaluation_environment": environment, "runs": runs,
    }
    write_json(output / "test.json", report)
    artifacts = {str(p.relative_to(output)): sha256_file(p) for p in sorted(output.rglob("*")) if p.is_file()}
    write_json(output / "manifest.json", {"stage": "frozen_test_evaluation", "inputs": inputs, "artifact_sha256": artifacts})
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/final-test.toml"))
    parser.add_argument("--output-dir", type=Path, help="Use a fresh directory; preserve previous Test results")
    args = parser.parse_args()
    try:
        config = load_config(args.config)
        if args.output_dir is not None:
            config["output_dir"] = str(args.output_dir.resolve())
        evaluate_test(config)
    except (ValueError, KeyError, OSError) as error:
        parser.exit(2, f"error: {error}\n")


if __name__ == "__main__":
    main()
