"""Error profiles and Integrated Gradients for the predeclared final model."""

import argparse
import json
import time
import tomllib
from pathlib import Path

import captum
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split

from baf.cli import sha256_file, write_json
from baf.data import iter_base_csv
from baf.evaluation import load_frozen_model, predict_logits, validate_scores
from baf.final_test import evaluate_test, load_config as load_test_config, relative_file
from baf.lr_search import load_search_config
from baf.runtime import resolve_device
from baf.schema import BINARY_FEATURES, CATEGORICAL_FEATURES, NUMERIC_FEATURES, normalize_missing
from baf.selected_validation import load_selected_config
from baf.train import load_training_data
from baf.xai import explain_inputs, group_attributions, train_mean_baseline
from baf.xai_cohorts import importance_agreement, summarize_cohorts


def load_config(path):
    path = Path(path).resolve()
    config = tomllib.loads(path.read_text())
    for key in ("test_config", "raw_csv", "output_dir"):
        config[key] = str(path.parent.parent / config[key])
    return config


def outcome_groups(labels, scores, threshold):
    labels, scores = validate_scores(labels, scores)
    predicted = scores >= threshold
    return {name: np.flatnonzero((labels == label) & (predicted == positive))
            for name, label, positive in (("TP", 1, True), ("TN", 0, False), ("FP", 0, True), ("FN", 1, False))}


def select_samples(labels, scores, threshold, population_count, cohort_count, seed):
    if type(population_count) is not int or not 2 <= population_count <= len(labels):
        raise ValueError("global_rows must fit the evaluation population")
    if type(cohort_count) is not int or cohort_count < 4 or cohort_count % 2:
        raise ValueError("cohort_rows must be even and at least four")
    if population_count == len(labels):
        population = np.arange(len(labels))
    else:
        population, _ = train_test_split(np.arange(len(labels)), train_size=population_count,
                                         stratify=labels, random_state=seed)
    population.sort()
    rng = np.random.default_rng(seed)
    cohorts, cases = {}, {}
    for name, available in outcome_groups(labels, scores, threshold).items():
        if len(available) < cohort_count:
            raise ValueError(f"{name} available={len(available)}; requested={cohort_count}")
        cohorts[name] = rng.choice(available, cohort_count, replace=False)
        cases[name] = int(available[np.argmin(np.abs(scores[available] - np.median(scores[available])))])
    return population, cohorts, cases


def load_raw_test(path, source_sha256, row_ids, labels):
    if sha256_file(Path(path)) != source_sha256:
        raise ValueError("Raw Base.csv differs from the frozen source dataset")
    parts = []
    for chunk in iter_base_csv(path):
        start, end = np.searchsorted(row_ids, [chunk.index[0], chunk.index[-1] + 1])
        if end > start:
            parts.append(chunk.loc[row_ids[start:end]])
    raw = pd.concat(parts) if parts else pd.DataFrame()
    if (len(raw) != len(labels) or not np.array_equal(raw.index, row_ids)
            or not raw.month.eq(7).all() or not np.array_equal(raw.fraud_bool, labels)):
        raise ValueError("Raw Test month, source row IDs or labels differ")
    return raw.reset_index(drop=True)


def profile_features(raw, groups):
    clean = normalize_missing(raw)
    numeric, categorical = [], []
    for outcome, rows in groups.items():
        frame = clean.iloc[rows]
        for name in NUMERIC_FEATURES:
            values = frame[name]
            numeric.append({"outcome": outcome, "feature": name, "rows": len(rows),
                            "missing_rate": values.isna().mean(), "mean": values.mean(),
                            "q25": values.quantile(.25), "median": values.median(), "q75": values.quantile(.75)})
        for name in (*BINARY_FEATURES, *CATEGORICAL_FEATURES):
            counts = frame[name].fillna("__MISSING__").astype(str).value_counts()
            categorical.extend({"outcome": outcome, "feature": name, "category": value,
                                "count": int(count), "fraction": count / len(rows)} for value, count in counts.items())
    return pd.DataFrame(numeric), pd.DataFrame(categorical)


def nearest_train_baseline(features, mean):
    best_distance, best_row = np.inf, None
    for start in range(0, len(features), 16384):
        distance = np.square(np.asarray(features[start:start + 16384], dtype=np.float64) - mean).sum(axis=1)
        candidate = int(np.argmin(distance))
        if distance[candidate] < best_distance:
            best_distance, best_row = distance[candidate], start + candidate
    return np.array(features[best_row], copy=True), best_row


def load_analysis_bundle(config):
    test_config = load_test_config(config["test_config"])
    root = Path(test_config["output_dir"])
    if not (root / "manifest.json").is_file():
        raise ValueError("Complete frozen Test evaluation before final analysis")
    report = evaluate_test(test_config)
    chosen = report["frozen_selection"]
    validation_config = load_selected_config(test_config["validation_config"])
    search = load_search_config(validation_config["search_config"])
    data = Path(search["processed_dir"])
    arrays, fingerprints = load_training_data(data)
    run = next(r for r in report["runs"] if r["model"] == chosen["model"] and r["seed"] == chosen["seed"])
    if run["signature"].get("architecture") != "ft_transformer" or chosen["output"] != "fraud_logit" or chosen["baseline"] != "transformed Train mean":
        raise ValueError("Analysis must use the predeclared FT-Transformer, output and baseline")
    point = next(p for p in run["operating_points"] if p["validation_fpr_cap"] == chosen["fpr_cap"])
    device = resolve_device(config["device"], torch)
    checkpoint = relative_file(search["checkpoint_dir"], run["checkpoint"])
    model, _ = load_frozen_model(checkpoint, fingerprints, device)
    features = np.load(data / "test_X.npy", mmap_mode="r", allow_pickle=False)
    labels = np.load(data / "test_y.npy", mmap_mode="r", allow_pickle=False)
    row_ids = np.load(data / "test_row_ids.npy", mmap_mode="r", allow_pickle=False)
    with np.load(root / "predictions" / f"{run['run_name']}.npz", allow_pickle=False) as predictions:
        if not np.array_equal(predictions["labels"], labels) or not np.array_equal(predictions["row_ids"], row_ids):
            raise ValueError("Cached Test prediction row alignment differs")
        scores = predictions["scores"].copy()
    raw = load_raw_test(config["raw_csv"], fingerprints["source_sha256"], row_ids, labels)
    return {
        "model": model, "features": features, "labels": labels, "scores": scores, "row_ids": row_ids,
        "train": arrays["train"][0], "train_row_ids": np.load(data / "train_row_ids.npy", mmap_mode="r", allow_pickle=False),
        "raw": raw, "device": device, "mapping": json.loads((data / "feature_mapping.json").read_text()),
        "point": point, "run": run,
        "inputs": {"test_manifest_sha256": sha256_file(root / "manifest.json"),
                   "test_report_sha256": sha256_file(root / "test.json"), "checkpoint_sha256": sha256_file(checkpoint),
                   "source_sha256": fingerprints["source_sha256"], "device": device,
                   "torch_version": str(torch.__version__), "captum_version": captum.__version__,
                   "code_sha256": {n: sha256_file(Path(__file__).parent / n) for n in
                                   ("final_analysis.py", "xai.py", "xai_cohorts.py")}},
    }


def explain_batches(model, features, baseline, rows, settings, device):
    count = settings["explain_batch_size"]
    if type(count) is not int or count < 1:
        raise ValueError("explain_batch_size must be positive")
    attrs, residuals, steps = [], [], []
    baseline_tensor = torch.tensor(baseline[None], device=device)
    for start in range(0, len(rows), count):
        inputs = torch.tensor(np.array(features[rows[start:start + count]]), device=device)
        attr, residual, used_steps = explain_inputs(model, inputs, baseline_tensor, settings)
        attrs.append(attr)
        residuals.append(residual)
        steps.append(used_steps)
        if start % (8 * count) == 0 or start + count >= len(rows):
            print(f"IG explained {min(start + count, len(rows))}/{len(rows)} rows", flush=True)
    return np.concatenate(attrs), np.concatenate(residuals), np.concatenate(steps)


def run_analysis(config):
    bundle = load_analysis_bundle(config)
    settings, output = config["xai"], Path(config["output_dir"])
    sensitivity_count = settings["sensitivity_per_group"]
    if type(sensitivity_count) is not int or not 2 <= sensitivity_count <= settings["cohort_rows"]:
        raise ValueError("sensitivity_per_group must fit each cohort and be at least two")
    inputs = {**bundle["inputs"], "settings": settings}
    if output.exists():
        if not (output / "manifest.json").is_file():
            raise FileExistsError("Incomplete final analysis preserved; use a new output directory")
        manifest = json.loads((output / "manifest.json").read_text())
        if manifest["inputs"] != inputs:
            raise ValueError("Analysis inputs or settings changed")
        for name, digest in manifest["artifact_sha256"].items():
            path = relative_file(output, name)
            if not path.is_file() or sha256_file(path) != digest:
                raise ValueError(f"Analysis artifact changed or missing: {name}")
        return json.loads((output / "summary.json").read_text())

    model, features, labels, scores = (bundle[k] for k in ("model", "features", "labels", "scores"))
    threshold = bundle["point"]["threshold"]
    groups = outcome_groups(labels, scores, threshold)
    population, cohorts, cases = select_samples(labels, scores, threshold, settings["global_rows"], settings["cohort_rows"], settings["sampling_seed"])
    rows = np.unique(np.concatenate([population, *cohorts.values(), np.array(list(cases.values()))]))
    checked = predict_logits(model, features[rows], 256, bundle["device"])
    if not np.allclose(checked, scores[rows], atol=1e-5, rtol=1e-5):
        raise ValueError("XAI model logits differ from the frozen Test evaluation")
    output.mkdir(parents=True)
    write_json(output / "analysis_settings.json", inputs)
    numeric, categorical = profile_features(bundle["raw"], groups)
    numeric.to_csv(output / "numeric_error_profiles.csv", index=False)
    categorical.to_csv(output / "categorical_error_profiles.csv", index=False)
    baseline = train_mean_baseline(bundle["train"])
    started = time.perf_counter()
    attrs, residual, steps = explain_batches(model, features, baseline, rows, settings, bundle["device"])
    grouped, names = group_attributions(attrs, bundle["mapping"])
    positions = np.searchsorted(rows, population)
    pd.DataFrame({"feature": names, "mean_absolute_grouped_attribution": np.abs(grouped[positions]).mean(axis=0)}).sort_values(
        "mean_absolute_grouped_attribution", ascending=False).to_csv(output / "global_importance.csv", index=False)
    pd.DataFrame({"feature": [r["transformed_feature"] for r in bundle["mapping"]],
                  "original_feature": [r["original_feature"] for r in bundle["mapping"]],
                  "mean_absolute_attribution": np.abs(attrs[positions]).mean(axis=0)}).to_csv(output / "transformed_importance.csv", index=False)
    cohort_values = {name: grouped[np.searchsorted(rows, indices)] for name, indices in cohorts.items()}
    table, stability = summarize_cohorts(cohort_values, names, settings["cohort_rows"] // 2)
    table.to_csv(output / "cohort_importance.csv", index=False)
    baseline_logit = float(predict_logits(model, baseline[None], 1, bundle["device"])[0])
    tolerance = settings["completeness_atol"] + settings["completeness_rtol"] * np.abs(scores[rows] - baseline_logit)
    records = {}
    for name, row in cases.items():
        position = int(np.searchsorted(rows, row))
        records[name] = {"test_row": row, "source_row_id": int(bundle["row_ids"][row]), "label": int(labels[row]),
                         "logit": float(scores[row]), "threshold": threshold, "baseline_logit": baseline_logit,
                         "attribution_sum": float(grouped[position].sum()), "residual": float(residual[position]),
                         "steps": int(steps[position]), "attributions": dict(zip(names, grouped[position].tolist(), strict=True))}
    alternative, train_row = nearest_train_baseline(bundle["train"], baseline)
    sensitivity_rows = np.concatenate([indices[:sensitivity_count] for indices in cohorts.values()])
    alternative_attrs, alternative_residual, alternative_steps = explain_batches(
        model, features, alternative, sensitivity_rows, settings, bundle["device"])
    alternative_grouped, _ = group_attributions(alternative_attrs, bundle["mapping"])
    original_grouped = grouped[np.searchsorted(rows, sensitivity_rows)]
    alternative_logit = float(predict_logits(model, alternative[None], 1, bundle["device"])[0])
    alternative_tolerance = settings["completeness_atol"] + settings["completeness_rtol"] * np.abs(scores[sensitivity_rows] - alternative_logit)
    sensitivity = {"sample_rows": len(sensitivity_rows), "per_outcome_rows": sensitivity_count,
                   "selection": "first fixed-seed random draw rows from each outcome cohort",
                   "alternative_baseline": "actual Train row with smallest squared Euclidean distance to transformed Train mean; earliest row breaks ties",
                   "train_source_row_id": int(bundle["train_row_ids"][train_row]), "alternative_baseline_logit": alternative_logit,
                   **importance_agreement(original_grouped, alternative_grouped),
                   "max_abs_completeness_residual": float(np.abs(alternative_residual).max()),
                   "samples_exceeding_tolerance": int(np.count_nonzero(np.abs(alternative_residual) > alternative_tolerance))}
    pd.DataFrame({"feature": names, "train_mean_importance": np.abs(original_grouped).mean(axis=0),
                  "actual_train_row_importance": np.abs(alternative_grouped).mean(axis=0)}).to_csv(output / "baseline_sensitivity.csv", index=False)
    np.savez_compressed(output / "attributions.npz", rows=rows, source_row_ids=bundle["row_ids"][rows],
                        population_rows=population, **{f"{n.lower()}_rows": indices for n, indices in cohorts.items()},
                        attributions=attrs, baseline=baseline, completeness_residual=residual, steps=steps,
                        alternative_baseline=alternative, sensitivity_rows=sensitivity_rows,
                        alternative_attributions=alternative_attrs, alternative_residual=alternative_residual,
                        alternative_steps=alternative_steps)
    report = {
        "split": "test", "run_name": bundle["run"]["run_name"], "checkpoint_sha256": bundle["run"]["checkpoint_sha256"],
        "operating_point": bundle["point"], "output_explained": "fraud_logit", "baseline": "transformed Train mean",
        "baseline_logit": baseline_logit, "grouping": "sum signed encoded columns within original feature, then summarize",
        "population": {"rows": len(population), "fraud_rows": int(labels[population].sum()),
                       "sampling": "fixed-seed label-stratified sample; original class proportions retained approximately"},
        "cohorts": {n: {"available_rows": len(groups[n]), "sampled_rows": len(indices)} for n, indices in cohorts.items()},
        "cohort_sampling": "uniform without replacement within each outcome; four cohorts are not the Test population",
        "local_selection": "closest to median logit in each complete outcome group; earliest row breaks ties",
        "explained_rows": len(rows), "feature_names": names, "cases": records, "cohort_stability": stability,
        "baseline_sensitivity": sensitivity,
        "completeness": {"max_abs_residual": float(np.abs(residual).max()), "mean_abs_residual": float(np.abs(residual).mean()),
                         "samples_exceeding_tolerance": int(np.count_nonzero(np.abs(residual) > tolerance)),
                         "max_steps_used": int(steps.max())},
        "elapsed_ig_and_summary_seconds": time.perf_counter() - started, "settings": settings,
        "limitations": ["descriptive associations, not causes of fraud", "no model or threshold changes",
                        "one model seed, one Test month and finite explanation samples",
                        "mean one-hot and binary baseline can be an unrealizable application; interpolation also crosses non-observed inputs",
                        "cohort differences condition on model outcomes; sampling and baseline affect explanations"],
    }
    write_json(output / "summary.json", report)
    artifacts = {str(p.relative_to(output)): sha256_file(p) for p in sorted(output.rglob("*")) if p.is_file()}
    write_json(output / "manifest.json", {"inputs": inputs, "artifact_sha256": artifacts})
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/final-analysis.toml"))
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    try:
        config = load_config(args.config)
        if args.output_dir is not None:
            config["output_dir"] = str(args.output_dir.resolve())
        result = run_analysis(config)
        print(json.dumps({k: result[k] for k in ("explained_rows", "completeness", "baseline_sensitivity")}, indent=2))
    except (ValueError, KeyError, OSError) as error:
        parser.exit(2, f"error: {error}\n")


if __name__ == "__main__":
    main()
