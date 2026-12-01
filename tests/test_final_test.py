import json
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("torch")

from test_lr_search import search
from test_selected_validation import selected_setup
from baf import final_test, selected_validation
from baf.cli import sha256_file

NUMPY_LOAD = np.load


@pytest.fixture
def final_setup(selected_setup, tmp_path, monkeypatch):
    validation = selected_validation.evaluate_selected(selected_setup)
    data = tmp_path / "processed"
    manifest = json.loads((data / "manifest.json").read_text())
    manifest["mode"] = "full"
    manifest["prepared_rows"]["test"] = 40
    (data / "manifest.json").write_text(json.dumps(manifest))
    rng = np.random.default_rng(10)
    np.save(data / "test_X.npy", rng.normal(size=(40, 4)).astype(np.float32))
    np.save(data / "test_y.npy", np.tile([0, 1], 20).astype(np.int64))
    for split, start, end in (("train", 0, 60), ("validation", 60, 90), ("test", 90, 130)):
        np.save(data / f"{split}_row_ids.npy", np.arange(start, end, dtype=np.int64))
    validation_config = tmp_path / "configs/validation.toml"
    validation_config.write_text('''search_config = "configs/search.toml"
output_dir = "results/selected"
device = "cpu"
batch_size = 16
fpr_caps = [0.01, 0.05]
xai_seed = 42
xai_fpr_cap = 0.05
''')
    monkeypatch.setattr(np, "load", NUMPY_LOAD)
    monkeypatch.setattr(selected_validation, "select_threshold", lambda *a: pytest.fail("Thresholds must remain frozen"))
    config = {"validation_config": str(validation_config), "output_dir": str(tmp_path / "results/test"),
              "device": "cpu", "batch_size": 16}
    return config, validation, data


def test_test_uses_validation_thresholds_even_when_fpr_exceeds_cap(final_setup, monkeypatch):
    config, validation, data = final_setup
    threshold = max(p["threshold"] for r in validation["runs"] for p in r["operating_points"])
    original = np.load
    def guard(path, *args, **kwargs):
        if Path(path).name.startswith("test_"):
            assert (Path(config["output_dir"]) / "freeze.json").is_file()
        return original(path, *args, **kwargs)
    monkeypatch.setattr(np, "load", guard)
    def predict(model, features, batch_size, device):
        assert Path(features.filename).name == "test_X.npy"
        return np.full(len(features), threshold + 1)
    monkeypatch.setattr(final_test, "predict_logits", predict)
    result = final_test.evaluate_test(config)
    assert result["split"] == "test" and result["month"] == 7
    assert len(result["runs"]) == 3
    for actual, frozen in zip(result["runs"], validation["runs"], strict=True):
        assert actual["checkpoint_sha256"] == frozen["checkpoint_sha256"]
        for measured, original_point in zip(actual["operating_points"], frozen["operating_points"], strict=True):
            assert measured["threshold"] == original_point["threshold"]
            assert measured["fpr"] == 1 and measured["recall"] == 1
            assert measured["fpr_cap_exceeded"] is True
    assert result["frozen_selection"]["model"] == "B0"


def test_changed_validation_is_rejected_before_test_is_opened(final_setup, monkeypatch):
    config, _, data = final_setup
    p = data.parent / "results/selected/manifest.json"
    manifest = json.loads(p.read_text())
    manifest["thresholds"][0]["operating_points"][0]["threshold"] += 1
    p.write_text(json.dumps(manifest))
    monkeypatch.setattr(final_test, "load_test_data", lambda *a: pytest.fail("Must verify Validation first"))
    with pytest.raises(ValueError, match="decisions"):
        final_test.evaluate_test(config)
    assert not Path(config["output_dir"]).exists()


def test_completed_test_is_reused_and_modified_inputs_are_rejected(final_setup, monkeypatch):
    config, _, data = final_setup
    first = final_test.evaluate_test(config)
    output = Path(config["output_dir"])
    before = {p: (sha256_file(p), p.stat().st_mtime_ns) for p in output.rglob("*") if p.is_file()}
    monkeypatch.setattr(final_test, "predict_logits", lambda *a: pytest.fail("Must reuse completed Test"))
    assert final_test.evaluate_test(config) == first
    assert all((sha256_file(p), p.stat().st_mtime_ns) == state for p, state in before.items())
    x = NUMPY_LOAD(data / "test_X.npy")
    x[0, 0] += 1
    np.save(data / "test_X.npy", x)
    with pytest.raises(ValueError, match="inputs|settings"):
        final_test.evaluate_test(config)


@pytest.mark.parametrize("damage", ["nan", "dimension", "labels", "overlap"])
def test_bad_test_arrays_are_rejected(final_setup, damage):
    config, _, data = final_setup
    if damage in ("nan", "dimension"):
        x = NUMPY_LOAD(data / "test_X.npy")
        if damage == "nan":
            x[0, 0] = np.nan
        else:
            x = x[:, :-1]
        np.save(data / "test_X.npy", x)
    elif damage == "labels":
        np.save(data / "test_y.npy", np.zeros(40, dtype=np.int64))
    else:
        np.save(data / "test_row_ids.npy", np.arange(40, dtype=np.int64))
    with pytest.raises(ValueError):
        final_test.evaluate_test(config)


def test_incomplete_output_is_preserved(final_setup):
    config, _, _ = final_setup
    output = Path(config["output_dir"])
    output.mkdir(parents=True)
    (output / "freeze.json").write_text("keep")
    with pytest.raises(FileExistsError, match="Incomplete"):
        final_test.evaluate_test(config)
    assert (output / "freeze.json").read_text() == "keep"
