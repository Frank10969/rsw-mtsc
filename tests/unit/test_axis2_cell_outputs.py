from __future__ import annotations

import json

import numpy as np
import pytest

from axes.axis2_architecture_scaling.core import cell
from axes.axis2_architecture_scaling.core.cell_context import CellContext
from axes.axis2_architecture_scaling.core.cell_layout import MANIFEST_FILE, MODEL_FILE, PROBAS_FILE
from lib.io import METRICS_FILE

MODEL = "minirocket"
TRAIN_SIZE = 8
SEED = 3
N_TEST = 6
N_CLASSES = 3
CLASSES_RAW = np.array(["a", "b", "c"])
POSTHOC_ERROR_MESSAGE = "disk full"
POSTHOC_FIELDS = {
    "posthoc_test_f1_macro": 0.5,
    "posthoc_temperature": 1.5,
    "posthoc_time_s": 0.25,
}
POSTHOC_ARRAYS = {"y_proba_val": np.full((4, N_CLASSES), 1 / N_CLASSES)}


class StubEstimator:
    n_features_in_ = 5
    feature_names_in_ = ("f0", "f1")


@pytest.fixture
def cell_state(tmp_path, monkeypatch):
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    data_dir, split_dir, out_dir = tmp_path / "data", tmp_path / "split", tmp_path / "out"
    context = CellContext(
        train_size=TRAIN_SIZE, seed=SEED, data_dir=data_dir, split_dir=split_dir, local_indices=np.arange(TRAIN_SIZE)
    )
    rng = np.random.default_rng(SEED)
    raw_arrays = {
        "y_proba_test": rng.dirichlet(np.ones(N_CLASSES), size=N_TEST),
        "y_pred_test": rng.integers(0, N_CLASSES, size=N_TEST),
        "y_test": rng.integers(0, N_CLASSES, size=N_TEST),
    }
    record = {"model": MODEL, "train_size": TRAIN_SIZE, "n_train": TRAIN_SIZE, "n_test": N_TEST, "test_f1_macro": 0.75}
    return context, record, raw_arrays, out_dir


def written_arrays(out_dir):
    with np.load(out_dir / PROBAS_FILE) as archive:
        return {name: archive[name] for name in archive.files}


def read_metrics(out_dir):
    return json.loads((out_dir / METRICS_FILE).read_text(encoding="utf-8"))


def extend(cell_state):
    context, record, raw_arrays, out_dir = cell_state
    cell.extend_outputs(
        MODEL,
        context,
        StubEstimator(),
        record,
        raw_arrays,
        np.zeros((N_TEST, 2, 4)),
        raw_arrays["y_test"],
        CLASSES_RAW,
        out_dir,
    )
    return record


def test_write_raw_outputs_writes_archive_manifest_metrics_and_model(cell_state):
    context, record, raw_arrays, out_dir = cell_state

    cell.write_raw_outputs(MODEL, context, StubEstimator(), record, raw_arrays, out_dir)

    assert sorted(path.name for path in out_dir.iterdir()) == sorted(
        [PROBAS_FILE, MANIFEST_FILE, METRICS_FILE, MODEL_FILE]
    )
    archived = written_arrays(out_dir)
    assert set(archived) == set(raw_arrays)
    for name, expected in raw_arrays.items():
        np.testing.assert_array_equal(archived[name], expected)
        assert archived[name].dtype == expected.dtype
    assert read_metrics(out_dir) == record


def test_manifest_file_is_indented_json_with_cell_identity(cell_state):
    context, record, raw_arrays, out_dir = cell_state
    cell.write_raw_outputs(MODEL, context, StubEstimator(), record, raw_arrays, out_dir)

    text = (out_dir / MANIFEST_FILE).read_text(encoding="utf-8")
    manifest = json.loads(text)

    assert text == json.dumps(manifest, indent=2)
    assert manifest["cell"] == f"{MODEL}@{TRAIN_SIZE}"
    assert manifest["cell_config"] == {
        "model": MODEL,
        "train_size": TRAIN_SIZE,
        "seed": SEED,
        "n_train": TRAIN_SIZE,
        "n_test": N_TEST,
    }
    assert manifest["model_artifact"] == MODEL_FILE
    assert manifest["n_features_in"] == StubEstimator.n_features_in_
    assert manifest["feature_names"] == list(StubEstimator.feature_names_in_)
    assert {"python_version", "packages", "split_dir", "data_dir", "timestamp"} <= set(manifest)


def test_failed_append_after_posthoc_merge_leaves_only_posthoc_error(cell_state, monkeypatch):
    context, record, raw_arrays, out_dir = cell_state
    cell.write_raw_outputs(MODEL, context, StubEstimator(), record, raw_arrays, out_dir)
    merged_before_failure = []

    def fake_compute_posthoc(*args):
        merged_before_failure.append(True)
        return dict(POSTHOC_FIELDS), dict(POSTHOC_ARRAYS)

    def failing_append(*args):
        assert set(POSTHOC_FIELDS) <= set(record)
        raise OSError(POSTHOC_ERROR_MESSAGE)

    monkeypatch.setattr(cell, "compute_posthoc", fake_compute_posthoc)
    monkeypatch.setattr(cell, "append_probas", failing_append)

    extend(cell_state)

    assert merged_before_failure == [True]
    metrics = read_metrics(out_dir)
    assert [key for key in metrics if key.startswith("posthoc_")] == ["posthoc_error"]
    assert metrics["posthoc_error"] == f"OSError: {POSTHOC_ERROR_MESSAGE}"
    assert metrics["test_f1_macro"] == record["test_f1_macro"]
    assert [key for key in record if key.startswith("posthoc_")] == ["posthoc_error"]


def test_failed_append_leaves_the_raw_probability_archive_intact(cell_state, monkeypatch):
    context, record, raw_arrays, out_dir = cell_state
    cell.write_raw_outputs(MODEL, context, StubEstimator(), record, raw_arrays, out_dir)
    before = written_arrays(out_dir)

    def failing_append(*args):
        raise OSError(POSTHOC_ERROR_MESSAGE)

    monkeypatch.setattr(cell, "compute_posthoc", lambda *args: (dict(POSTHOC_FIELDS), dict(POSTHOC_ARRAYS)))
    monkeypatch.setattr(cell, "append_probas", failing_append)

    extend(cell_state)

    after = written_arrays(out_dir)
    assert set(after) == set(before)
    for name, expected in before.items():
        np.testing.assert_array_equal(after[name], expected)
        assert after[name].dtype == expected.dtype
    assert not list(out_dir.glob("*.tmp"))


def test_successful_posthoc_keeps_fields_and_appends_arrays(cell_state, monkeypatch):
    context, record, raw_arrays, out_dir = cell_state
    cell.write_raw_outputs(MODEL, context, StubEstimator(), record, raw_arrays, out_dir)
    monkeypatch.setattr(cell, "compute_posthoc", lambda *args: (dict(POSTHOC_FIELDS), dict(POSTHOC_ARRAYS)))

    extend(cell_state)

    metrics = read_metrics(out_dir)
    assert "posthoc_error" not in metrics
    for key, value in POSTHOC_FIELDS.items():
        assert metrics[key] == value
    assert set(written_arrays(out_dir)) == set(raw_arrays) | set(POSTHOC_ARRAYS)
