from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from sklearn.metrics import balanced_accuracy_score, f1_score, matthews_corrcoef

from axes.axis1_preprocessing import run_axis1
from axes.axis1_preprocessing.core import pipelines, seed_runs
from axes.axis1_preprocessing.core.seed_runs import read_json
from lib.io import save_metrics_json
from lib.splits.split_bundle import SPLIT_META_FILE, SPLIT_TEST_FILE, SPLIT_TRAIN_FILE, frozen_split_dir
from lib.splits.subsample import SUBSAMPLE_FILE, save_subsample_npz
from tests.unit.axis1_fakes import CLASS_NAMES, make_split, small_estimator

N_TRAIN = 48
N_TEST = 32
ONE_PIPELINE = ["pad_align"]


@pytest.fixture
def run_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("DATA_DIR", str(tmp_path / "data"))
    split_dir = frozen_split_dir()
    split_dir.mkdir(parents=True)
    rng = np.random.default_rng(0)
    for name, n_rows in ((SPLIT_TRAIN_FILE, N_TRAIN), (SPLIT_TEST_FILE, N_TEST)):
        X, y, point = make_split(n_rows, rng)
        np.savez_compressed(split_dir / name, X=X, y=y, point=point, indices=np.arange(n_rows))
    (split_dir / SPLIT_META_FILE).write_text(json.dumps({"classes_raw": CLASS_NAMES}), encoding="utf-8")
    return tmp_path / "run"


def test_rerun_metrics_match_sklearn_on_saved_predictions(run_dir: Path) -> None:
    run_axis1.run(run_dir, N_TRAIN, pipelines=ONE_PIPELINE, estimator_factory=small_estimator)

    with np.load(frozen_split_dir() / SPLIT_TEST_FILE) as archive:
        y_test = archive["y"]
    with np.load(run_dir / SUBSAMPLE_FILE) as archive:
        y_train = archive["y"]
    with np.load(run_dir / "pad_align" / seed_runs.PREDICTIONS_FILE) as archive:
        assert archive["seeds"].tolist() == list(pipelines.MINIROCKET_SEEDS)
        assert archive["pred_test"].dtype == np.int8
        assert archive["pred_test"].shape == (len(pipelines.MINIROCKET_SEEDS), N_TEST)
        assert archive["pred_train"].shape == (len(pipelines.MINIROCKET_SEEDS), N_TRAIN)
        pred_test, pred_train = archive["pred_test"], archive["pred_train"]
    per_seed = read_json(run_dir / "pad_align" / "metrics.json")["per_seed"]
    for index, entry in enumerate(per_seed):
        test_bacc = balanced_accuracy_score(y_test, pred_test[index])
        train_bacc = balanced_accuracy_score(y_train, pred_train[index])
        assert entry["rerun_test_balanced_accuracy"] == pytest.approx(test_bacc, abs=1e-12)
        assert entry["rerun_train_balanced_accuracy"] == pytest.approx(train_bacc, abs=1e-12)
        assert entry["rerun_generalization_gap_balanced_accuracy"] == pytest.approx(train_bacc - test_bacc, abs=1e-12)
        assert entry["rerun_train_mcc"] == pytest.approx(matthews_corrcoef(y_train, pred_train[index]), abs=1e-12)
        test_f1 = f1_score(y_test, pred_test[index], average="macro", zero_division=0)
        assert entry["rerun_test_f1_macro"] == pytest.approx(test_f1, abs=1e-12)


def test_factorial_effects_per_rerun_metric_after_all_pipelines(tmp_path: Path) -> None:
    rng = np.random.default_rng(0)
    for pipeline_id in pipelines.PIPELINE_IDS:
        record: dict[str, Any] = {"pipeline": pipeline_id}
        for metric in seed_runs.EFFECT_FILES:
            mean, std = rng.uniform(size=2)
            record[f"{metric}_mean"] = float(mean)
            record[f"{metric}_std"] = float(std)
        save_metrics_json(record, tmp_path / pipeline_id, "metrics.json")

    seed_runs.write_factorial_effects(tmp_path)

    assert set(seed_runs.EFFECT_FILES) == {"rerun_test_f1_macro", "rerun_test_balanced_accuracy", "rerun_test_mcc"}
    for metric, name in seed_runs.EFFECT_FILES.items():
        effects = read_json(tmp_path / name)
        assert effects["metric"] == metric
        assert effects.keys() == {
            "metric",
            "pipelines",
            "pipeline_std",
            "trim_main_effect",
            "norm_main_effects",
            "trim_x_norm_interactions",
        }
        for pipeline_id, (trim, norm) in pipelines.PIPELINE_LEVELS.items():
            record = read_json(tmp_path / pipeline_id / "metrics.json")
            assert effects["pipelines"][f"{trim}|{norm}"] == record[f"{metric}_mean"]
            assert effects["pipeline_std"][f"{trim}|{norm}"] == record[f"{metric}_std"]


def test_write_that_would_change_an_old_metrics_value_aborts_without_writing(tmp_path: Path) -> None:
    path = tmp_path / "metrics.json"
    seed_runs.write_json_atomic(path, {"per_seed": [{"rerun_test_f1_macro": 0.123}]})
    before = path.read_bytes()

    with pytest.raises(seed_runs.AdditiveWriteError):
        seed_runs.write_extension(path, {"per_seed": [{"rerun_test_f1_macro": 0.5}]})

    assert path.read_bytes() == before


def test_write_that_would_change_an_old_summary_value_aborts_without_writing(tmp_path: Path) -> None:
    record = {"pipeline": "pad_align", "test_f1_macro": 0.25, "per_seed": [{seed_runs.RERUN_SEED_KEYS[0]: 0.25}]}
    save_metrics_json(record, tmp_path / "pad_align", "metrics.json")
    seed_runs.write_predictions_atomic(
        tmp_path / "pad_align" / seed_runs.PREDICTIONS_FILE, [42], np.zeros((1, N_TRAIN)), np.zeros((1, N_TEST))
    )
    save_metrics_json({"results": [{**record, "test_f1_macro": 0.75}]}, tmp_path, "summary.json")
    before = (tmp_path / "summary.json").read_bytes()

    with pytest.raises(seed_runs.AdditiveWriteError):
        seed_runs.sync_summary(tmp_path)

    assert (tmp_path / "summary.json").read_bytes() == before


def test_pipeline_with_predictions_but_without_metrics_file_is_not_done(tmp_path: Path) -> None:
    pipeline_dir = tmp_path / "pad_align"
    pipeline_dir.mkdir()
    seed_runs.write_predictions_atomic(
        pipeline_dir / seed_runs.PREDICTIONS_FILE, [42], np.zeros((1, N_TRAIN)), np.zeros((1, N_TEST))
    )

    assert seed_runs.pipeline_done(pipeline_dir) is False


def test_test_side_is_spilled_to_disk(run_dir: Path, tmp_path: Path) -> None:
    with np.load(frozen_split_dir() / SPLIT_TRAIN_FILE) as archive:
        save_subsample_npz(archive["X"], archive["y"], archive["point"], archive["indices"], run_dir / SUBSAMPLE_FILE)
    spill_dir = tmp_path / "spill"
    spill_dir.mkdir()

    inputs = seed_runs.load_inputs(run_dir, spill_dir)
    _, X_test_t, _, pipeline_spill = seed_runs.prepare_pipeline("pad_global_z", inputs, spill_dir)

    assert isinstance(inputs["X_test"], np.memmap)
    assert isinstance(X_test_t, np.memmap)
    assert Path(X_test_t.filename).resolve() == pipeline_spill.resolve()


def test_primary_metric_computes_known_metrics_and_rejects_unknown() -> None:
    y_true = np.array([0, 0, 1, 1, 2, 2])
    y_pred = np.array([0, 1, 1, 1, 2, 0])

    assert seed_runs.primary_metric("f1_macro", y_true, y_pred) == pytest.approx(59 / 90)
    assert seed_runs.primary_metric("balanced_accuracy", y_true, y_pred) == pytest.approx(2 / 3)
    assert seed_runs.primary_metric("mcc", y_true, y_pred) == pytest.approx(12 / (528**0.5))
    with pytest.raises(ValueError, match="unknown_metric"):
        seed_runs.primary_metric("unknown_metric", y_true, y_pred)
