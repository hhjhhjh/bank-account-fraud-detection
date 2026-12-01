import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("torch")

from test_lr_search import search
from test_selected_validation import selected_setup
from baf import selected_validation, threshold_sensitivity
from baf.evaluation import select_threshold


def test_cap_sweep_matches_reference_tied_scores_and_is_nested():
    labels = np.array([0, 1] * 100)
    scores = np.round(np.linspace(-2, 2, len(labels)), 1)
    caps = [.01, .02, .03, .04, .05]
    table = threshold_sensitivity.sweep_scores(labels, scores, 42, caps)
    for row, cap in zip(table.to_dict("records"), caps, strict=True):
        reference = select_threshold(labels, scores, cap)
        assert row["fpr"] <= cap
        for name in ("tp", "fp", "tn", "fn", "threshold"):
            assert row[name] == reference[name]
    assert np.all(np.diff(table.tp) >= 0)
    assert np.all(np.diff(table.fp) >= 0)
    assert np.all(np.diff(table.threshold) <= 0)


def test_marginal_efficiency_reports_undefined_ratios_and_pools_counts():
    table = pd.DataFrame([
        {"seed": seed, "fpr_cap": cap, "tp": tp, "fp": fp, "recall": tp / 100, "fpr": fp / 1000}
        for seed, values in ((42, ((10, 10), (12, 20))), (43, ((10, 10), (14, 30))), (44, ((10, 10), (10, 10))))
        for cap, (tp, fp) in zip((.01, .02), values, strict=True)
    ])
    increments = threshold_sensitivity.marginal_tradeoffs(table)
    assert np.isnan(increments.loc[increments.seed == 44, "fp_per_added_tp"].iloc[0])
    summary = threshold_sensitivity.summarize_marginals(increments).iloc[0]
    assert summary.defined_ratio_seeds == 2
    assert summary.fp_per_added_tp_pooled == pytest.approx(30 / 6)
    assert summary.incremental_precision_pooled == pytest.approx(6 / 36)


@pytest.fixture
def sensitivity_setup(selected_setup, monkeypatch):
    report = selected_validation.evaluate_selected(selected_setup)
    monkeypatch.setattr(selected_validation, "predict_logits", lambda *a: pytest.fail("Must not infer again"))
    return {"validation_config": selected_setup, "output_dir": str(Path(selected_setup["output_dir"]).parent / "sensitivity"),
            "fpr_caps": [.01, .02, .03, .04, .05]}, report


def test_sweep_reuses_predictions_and_preserves_frozen_endpoints(sensitivity_setup, monkeypatch):
    config, original = sensitivity_setup
    result = threshold_sensitivity.run_sensitivity(config)
    assert result["split"] == "validation" and result["model"] == "B0"
    assert result["seeds"] == [42, 43, 44]
    assert result["test_used"] is False and result["selected_fpr_cap"] is None
    table = pd.read_csv(Path(config["output_dir"]) / "by_seed.csv")
    assert len(table) == 15
    for run in original["runs"]:
        for point in run["operating_points"]:
            row = table[(table.seed == run["seed"]) & (table.fpr_cap == point["fpr_cap"])].iloc[0]
            for name in ("tp", "fp", "tn", "fn"):
                assert row[name] == point[name]
            assert row.threshold == pytest.approx(point["threshold"])
    path = Path(config["output_dir"]) / "summary.json"
    stamp = path.stat().st_mtime_ns
    monkeypatch.setattr(threshold_sensitivity, "sweep_scores", lambda *a: pytest.fail("Must reuse completed sweep"))
    assert threshold_sensitivity.run_sensitivity(config) == result
    assert path.stat().st_mtime_ns == stamp


def test_changed_outputs_or_inputs_are_rejected(sensitivity_setup):
    config, _ = sensitivity_setup
    threshold_sensitivity.run_sensitivity(config)
    with pytest.raises(ValueError, match="inputs|settings"):
        threshold_sensitivity.run_sensitivity({**config, "fpr_caps": [.01, .03, .05]})
    path = Path(config["output_dir"]) / "by_seed.csv"
    path.write_text(path.read_text() + "changed")
    with pytest.raises(ValueError, match="artifact"):
        threshold_sensitivity.run_sensitivity(config)


def test_incomplete_output_is_preserved(sensitivity_setup):
    config, _ = sensitivity_setup
    output = Path(config["output_dir"])
    output.mkdir()
    (output / "unfinished.txt").write_text("keep")
    with pytest.raises(FileExistsError, match="Incomplete"):
        threshold_sensitivity.run_sensitivity(config)
    assert (output / "unfinished.txt").read_text() == "keep"
