from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from sklearn.metrics import balanced_accuracy_score, f1_score, matthews_corrcoef

from axes.axis1_preprocessing import run_axis1
from axes.axis1_preprocessing.core import pipelines, seed_runs
from lib.io import read_json
from lib.splits.split_bundle import SPLIT_META_FILE, SPLIT_TEST_FILE, SPLIT_TRAIN_FILE, frozen_split_dir
from lib.splits.subsample import SUBSAMPLE_FILE
from tests.unit.axis1_fakes import CLASS_NAMES, make_split, small_estimator

N_TRAIN = 48
N_TEST = 32
ONE_PIPELINE = ["pad_align"]
EXACT = 1e-12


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


def test_seed_metrics_match_sklearn_on_saved_predictions(run_dir: Path) -> None:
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
    stored = read_json(run_dir / "pad_align" / "metrics.json")
    per_seed = stored["per_seed"]
    for index, entry in enumerate(per_seed):
        test_bacc = balanced_accuracy_score(y_test, pred_test[index])
        train_bacc = balanced_accuracy_score(y_train, pred_train[index])
        assert entry["test_balanced_accuracy"] == pytest.approx(test_bacc, abs=EXACT)
        assert entry["train_balanced_accuracy"] == pytest.approx(train_bacc, abs=EXACT)
        assert entry["generalization_gap_balanced_accuracy"] == pytest.approx(train_bacc - test_bacc, abs=EXACT)
        assert entry["train_mcc"] == pytest.approx(matthews_corrcoef(y_train, pred_train[index]), abs=EXACT)
        test_f1 = f1_score(y_test, pred_test[index], average="macro", zero_division=0)
        assert entry["test_f1_macro"] == pytest.approx(test_f1, abs=EXACT)
        assert len(entry["test_confusion_matrix"]) == len(CLASS_NAMES)
        assert len(entry["train_confusion_matrix"]) == len(CLASS_NAMES)
    baccs = [entry["test_balanced_accuracy"] for entry in per_seed]
    assert stored["test_balanced_accuracy"] == pytest.approx(float(np.mean(baccs)), abs=EXACT)
    assert stored["test_balanced_accuracy_std"] == pytest.approx(float(np.std(baccs)), abs=EXACT)
