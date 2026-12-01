import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("captum")

from baf import final_analysis
from baf.cli import sha256_file
from baf.ft_transformer import FTTransformer
from baf.xai import explain_inputs


def test_outcomes_samples_and_local_cases_are_complete_and_deterministic():
    labels = np.tile([0, 1, 0, 1, 0, 1], 20)
    scores = np.tile([-1., -1., 1., 1., -2., 2.], 20)
    groups = final_analysis.outcome_groups(labels, scores, 0)
    assert set(groups) == {"TP", "TN", "FP", "FN"}
    assert len(np.unique(np.concatenate(list(groups.values())))) == len(labels)
    first = final_analysis.select_samples(labels, scores, 0, 24, 8, 42)
    second = final_analysis.select_samples(labels, scores, 0, 24, 8, 42)
    for name in first[1]:
        np.testing.assert_array_equal(first[1][name], second[1][name])
        assert len(np.unique(first[1][name])) == 8
    assert set(first[2]) == {"TP", "TN", "FP", "FN"}
    with pytest.raises(ValueError, match="available"):
        final_analysis.select_samples(labels, scores, 0, 24, 100, 42)


def test_population_can_include_the_entire_evaluation_set():
    labels = np.tile([0, 1, 0, 1], 8)
    scores = np.tile([-1., -1., 1., 1.], 8)
    population, _, _ = final_analysis.select_samples(labels, scores, 0, len(labels), 4, 42)
    np.testing.assert_array_equal(population, np.arange(len(labels)))


def test_raw_test_rows_are_verified_and_missing_sentinels_are_not_averaged(frame, tmp_path):
    frame.loc[42, "prev_address_months_count"] = -1
    path = tmp_path / "Base.csv"
    frame.to_csv(path, index=False)
    ids = np.arange(42, 48)
    labels = frame.loc[ids, "fraud_bool"].to_numpy()
    raw = final_analysis.load_raw_test(path, sha256_file(path), ids, labels)
    numeric, _ = final_analysis.profile_features(raw, {"TN": np.array([0, 2, 4])})
    row = numeric[numeric.feature == "prev_address_months_count"].iloc[0]
    assert row.missing_rate == pytest.approx(1 / 3)
    assert row["median"] == pytest.approx((45 + 47) / 2)
    with pytest.raises(ValueError, match="month|labels"):
        final_analysis.load_raw_test(path, sha256_file(path), np.arange(36, 42), labels)


def test_nearest_train_baseline_is_a_real_row_with_stable_tie_break():
    features = np.array([[0., 1.], [1., 0.], [3., 3.]], dtype=np.float32)
    values, row = final_analysis.nearest_train_baseline(features, np.array([.5, .5], dtype=np.float32))
    assert row == 0
    np.testing.assert_array_equal(values, features[0])


def test_ft_transformer_integrated_gradients_are_finite_and_complete():
    torch.manual_seed(42)
    model = FTTransformer(4, 8, 2, 1, 8, 0).eval()
    inputs = torch.tensor([[.2, -.1, .4, 1.], [.1, .7, -.2, 0.]])
    attrs, residual, _ = explain_inputs(model, inputs, torch.zeros(1, 4), {
        "initial_steps": 64, "max_steps": 512, "internal_batch_size": 32,
        "completeness_atol": .01, "completeness_rtol": .01,
    })
    assert np.isfinite(attrs).all()
    assert np.max(np.abs(residual)) < .01


def test_analysis_saves_four_cases_and_reuses_without_ig(frame, tmp_path, monkeypatch):
    raw = pd.concat([frame[frame.month == 7]] * 4, ignore_index=True)
    scores = np.tile([-1., -1., 1., 1., -2., 2.], 4).astype(np.float32)
    features = np.column_stack([scores, scores * .1, scores * 0]).astype(np.float32)
    model = torch.nn.Linear(3, 1)
    with torch.no_grad():
        model.weight.copy_(torch.tensor([[1., 0., 0.]]))
        model.bias.zero_()
    class Logits(torch.nn.Module):
        def forward(self, x):
            return model(x).squeeze(-1)
    bundle = {"model": Logits().eval(), "features": features, "labels": raw.fraud_bool.to_numpy(),
              "scores": scores, "row_ids": np.arange(24), "train": features,
              "train_row_ids": np.arange(24) + 100, "raw": raw, "device": "cpu",
              "mapping": [{"original_feature": n, "transformed_feature": n} for n in ("income", "customer_age", "name_email_similarity")],
              "point": {"threshold": 0, "validation_fpr_cap": .05},
              "run": {"run_name": "fixture", "checkpoint_sha256": "a" * 64}, "inputs": {"fixture": True}}
    monkeypatch.setattr(final_analysis, "load_analysis_bundle", lambda c: bundle)
    settings = {"global_rows": 8, "cohort_rows": 4, "sampling_seed": 42, "explain_batch_size": 4,
                "sensitivity_per_group": 2, "initial_steps": 16, "max_steps": 32,
                "internal_batch_size": 16, "completeness_atol": .01, "completeness_rtol": .01}
    config = {"output_dir": str(tmp_path / "analysis"), "device": "cpu", "xai": settings}
    result = final_analysis.run_analysis(config)
    assert set(result["cases"]) == {"TP", "TN", "FP", "FN"}
    assert result["population"]["rows"] == 8
    assert result["completeness"]["samples_exceeding_tolerance"] == 0
    assert result["baseline_sensitivity"]["sample_rows"] == 8
    path = Path(config["output_dir"]) / "summary.json"
    before = path.stat().st_mtime_ns
    monkeypatch.setattr(final_analysis, "explain_inputs", lambda *a: pytest.fail("Must reuse completed analysis"))
    assert final_analysis.run_analysis(config) == result
    assert path.stat().st_mtime_ns == before
    table = Path(config["output_dir"]) / "global_importance.csv"
    table.write_text(table.read_text() + "changed")
    with pytest.raises(ValueError, match="artifact"):
        final_analysis.run_analysis(config)
