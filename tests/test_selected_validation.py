import json
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("torch")

from test_lr_search import search
from baf import lr_search, selected_validation
import baf.train as training


@pytest.fixture
def selected_setup(search, tmp_path, monkeypatch):
    lr_search.execute_jobs(search, lr_search.candidate_jobs(search))
    lr_search.select_learning_rates(search)
    lr_search.execute_jobs(search, lr_search.repetition_jobs(search))
    def forbid_training(*args, **kwargs):
        pytest.fail("Validation must not train")
    monkeypatch.setattr(training, "train_epoch", forbid_training)
    return {
        "search_config": str(tmp_path / "configs/search.toml"),
        "output_dir": str(tmp_path / "results/selected"),
        "device": "cpu", "batch_size": 16, "fpr_caps": [0.01, 0.05],
        "xai_seed": 42, "xai_fpr_cap": 0.05,
    }


def test_selected_validation_records_exact_paths_thresholds_and_integrity(selected_setup):
    result = selected_validation.evaluate_selected(selected_setup)
    assert result["split"] == "validation"
    assert len(result["runs"]) == 3
    assert {r["seed"] for r in result["runs"]} == {42, 43, 44}
    assert all(abs(r["ap_difference_from_training"]) < 0.0001 for r in result["runs"])
    assert all(p["fpr"] <= p["fpr_cap"] for r in result["runs"] for p in r["operating_points"])
    manifest = json.loads((Path(selected_setup["output_dir"]) / "manifest.json").read_text())
    assert len(manifest["inputs"]["checkpoints"]) == 3
    assert all(not Path(r["checkpoint"]).is_absolute() for r in manifest["inputs"]["checkpoints"])
    assert manifest["xai_selection"]["seed"] == 42
    assert manifest["xai_selection"]["model"] == "B0"
    assert manifest["test_evaluation_in_this_run"] is False


def test_completed_evaluation_is_reused_without_overwriting(selected_setup, monkeypatch):
    original = selected_validation.evaluate_selected(selected_setup)
    path = Path(selected_setup["output_dir"]) / "validation.json"
    stamp = path.stat().st_mtime_ns
    monkeypatch.setattr(selected_validation, "predict_logits", lambda *args: pytest.fail("Cached evaluation should not infer again"))
    assert selected_validation.evaluate_selected(selected_setup) == original
    assert path.stat().st_mtime_ns == stamp


def test_cache_rejects_changed_settings_or_output(selected_setup):
    selected_validation.evaluate_selected(selected_setup)
    with pytest.raises(ValueError, match="inputs|settings"):
        selected_validation.evaluate_selected({**selected_setup, "batch_size": 32})
    prediction = next((Path(selected_setup["output_dir"]) / "predictions").glob("*.npz"))
    prediction.write_bytes(prediction.read_bytes() + b"changed")
    with pytest.raises(ValueError, match="artifact"):
        selected_validation.evaluate_selected(selected_setup)


def test_incomplete_output_is_preserved(selected_setup):
    path = Path(selected_setup["output_dir"])
    path.mkdir()
    (path / "unfinished.txt").write_text("keep")
    with pytest.raises(FileExistsError, match="Incomplete"):
        selected_validation.evaluate_selected(selected_setup)
    assert (path / "unfinished.txt").read_text() == "keep"


@pytest.mark.parametrize("field", ["thresholds", "xai_selection"])
def test_cache_rejects_changed_frozen_decisions(selected_setup, field):
    selected_validation.evaluate_selected(selected_setup)
    path = Path(selected_setup["output_dir"]) / "manifest.json"
    manifest = json.loads(path.read_text())
    if field == "thresholds":
        manifest[field][0]["operating_points"][0]["threshold"] += 1
    else:
        manifest[field]["model"] = "E5"
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="decisions"):
        selected_validation.evaluate_selected(selected_setup)
