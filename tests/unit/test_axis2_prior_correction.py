from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from axes.axis2_architecture_scaling import run_prior_correction
from axes.axis2_architecture_scaling.core.cell_layout import METRICS_FILE, PROBAS_FILE, cell_out_dir
from axes.axis2_architecture_scaling.core.prior_correction import (
    PRIOR_LINE_ORDER,
    PRIOR_MATRIX_STEM,
    TABPFN_MODEL,
    TABPFN_PRIOR_CSV,
    XGBOOST_BALANCED,
    XGBOOST_UNWEIGHTED,
    build_prior_correction_matrix,
    evaluate_tabpfn_prior_states,
    evaluate_xgboost_prior_rows,
    hard_metrics,
    probability_state_metrics,
    reverse_balanced_prior,
)
from lib.imbalance import prior_shift
from lib.splits.axis2.subsample_creation import axis2_subsample_dir, size_dir
from lib.splits.split_bundle import SPLIT_META_FILE, SPLIT_TEST_FILE
from lib.splits.subsample import save_subsample_npz

CLASSES_RAW = ["Burnt Spot", "Critical Error", "OK", "Surface Defect"]
N_CLASSES = len(CLASSES_RAW)
SIZE = 16
CHANNELS = 3
SERIES_LENGTH = 8
SEED = 42


def write_prior_cell(
    root: Path,
    model: str,
    size: int,
    y_test: np.ndarray,
    proba: np.ndarray,
    pred: np.ndarray,
    train_cm: list[list[int]],
) -> None:
    cell_dir = cell_out_dir(root, model, size)
    cell_dir.mkdir(parents=True, exist_ok=True)
    np.savez(cell_dir / PROBAS_FILE, y_test=y_test, y_proba_test=proba, y_pred_test=pred)
    (cell_dir / METRICS_FILE).write_text(json.dumps({"train_confusion_matrix": train_cm}), encoding="utf-8")


def test_reverse_balanced_prior_inverts_prior_shift() -> None:
    rng = np.random.default_rng(0)
    proba = rng.dirichlet([1.0, 1.0, 1.0], size=50)
    priors = np.array([0.7, 0.2, 0.1])

    balanced = prior_shift(proba, priors)

    assert not np.allclose(balanced, proba)
    np.testing.assert_allclose(reverse_balanced_prior(balanced, priors), proba, atol=1e-12)


def test_probability_state_metrics_scores_perfect_and_uniform_fixtures() -> None:
    y_perfect = np.array([0, 1, 2, 1, 0, 2])
    perfect = probability_state_metrics(y_perfect, np.eye(3)[y_perfect])
    assert perfect["classwise_ece"] == 0.0
    assert perfect["brier"] == 0.0
    assert perfect["balanced_accuracy"] == 1.0
    assert perfect["f1_macro"] == 1.0
    assert perfect["mcc"] == 1.0
    assert perfect["worst_class_recall"] == 1.0
    assert perfect["n_predicted_classes"] == 3.0

    y_uniform = np.array([0, 0, 1])
    uniform_proba = np.full((3, 2), 0.5)
    uniform = probability_state_metrics(y_uniform, uniform_proba)
    assert uniform["brier"] == pytest.approx(0.25)
    assert uniform["classwise_ece"] == pytest.approx(1.0 / 6.0)


def test_hard_metrics_counts_absent_class_in_macro_f1() -> None:
    y = np.array([0, 0, 1, 1])
    row = hard_metrics(y, y, n_classes=3)
    assert row["f1_macro"] == pytest.approx(2.0 / 3.0)
    assert row["n_predicted_classes"] == 2.0
    assert row["worst_class_recall"] == 1.0


def test_evaluate_tabpfn_prior_states_recovers_raw_and_scores_ece_brier(tmp_path: Path) -> None:
    y_test = np.array([0, 0, 0, 1, 1, 1])
    raw = np.array([[0.9, 0.1], [0.8, 0.2], [0.7, 0.3], [0.6, 0.4], [0.7, 0.3], [0.9, 0.1]])
    priors = np.array([0.8, 0.2])
    balanced = prior_shift(raw, priors)

    write_prior_cell(tmp_path, TABPFN_MODEL, SIZE, y_test, balanced, balanced.argmax(axis=1), [[80, 0], [0, 20]])

    states = evaluate_tabpfn_prior_states(tmp_path, sizes=(SIZE,)).set_index("state")
    assert set(states.index) == {"raw", "balanced"}
    for key, expected in probability_state_metrics(y_test, raw).items():
        assert states.loc["raw", key] == pytest.approx(expected)
    for key, expected in probability_state_metrics(y_test, balanced).items():
        assert states.loc["balanced", key] == pytest.approx(expected)


def test_evaluate_xgboost_prior_rows_applies_empirical_prior_shift(tmp_path: Path) -> None:
    y_test = np.array([0, 0, 0, 1, 1, 1])
    raw = np.array([[0.9, 0.1], [0.8, 0.2], [0.7, 0.3], [0.4, 0.6], [0.6, 0.4], [0.3, 0.7]])
    priors = np.array([0.8, 0.2])
    train_cm = [[80, 0], [0, 20]]

    write_prior_cell(tmp_path, XGBOOST_UNWEIGHTED, SIZE, y_test, raw, raw.argmax(axis=1), train_cm)
    write_prior_cell(tmp_path, XGBOOST_BALANCED, SIZE, y_test, raw, np.array([0, 0, 1, 1, 1, 1]), train_cm)

    table = evaluate_xgboost_prior_rows(tmp_path, sizes=(SIZE,)).set_index("line")
    expected_shifted = hard_metrics(y_test, prior_shift(raw, priors).argmax(axis=1), n_classes=2)
    assert table.loc["xgb_raw", "f1_macro"] == pytest.approx(
        hard_metrics(y_test, raw.argmax(axis=1), n_classes=2)["f1_macro"]
    )
    assert table.loc["xgb_prior", "f1_macro"] == pytest.approx(expected_shifted["f1_macro"])
    assert table.loc["xgb_balanced", "balanced_accuracy"] == pytest.approx(
        hard_metrics(y_test, np.array([0, 0, 1, 1, 1, 1]), n_classes=2)["balanced_accuracy"]
    )


def test_build_prior_correction_matrix_orders_all_five_lines(tmp_path: Path) -> None:
    y_test = np.array([0, 0, 0, 1, 1, 1])
    raw = np.array([[0.9, 0.1], [0.8, 0.2], [0.7, 0.3], [0.4, 0.6], [0.6, 0.4], [0.3, 0.7]])
    priors = np.array([0.8, 0.2])
    balanced = prior_shift(raw, priors)
    train_cm = [[80, 0], [0, 20]]

    tabpfn_dir = tmp_path / "tabpfn"
    xgb_dir = tmp_path / "xgb"
    write_prior_cell(tabpfn_dir, TABPFN_MODEL, SIZE, y_test, balanced, balanced.argmax(axis=1), train_cm)
    write_prior_cell(xgb_dir, XGBOOST_UNWEIGHTED, SIZE, y_test, raw, raw.argmax(axis=1), train_cm)
    write_prior_cell(xgb_dir, XGBOOST_BALANCED, SIZE, y_test, raw, np.array([0, 0, 1, 1, 1, 1]), train_cm)

    tabpfn_states = evaluate_tabpfn_prior_states(tabpfn_dir, sizes=(SIZE,))
    xgb_rows = evaluate_xgboost_prior_rows(xgb_dir, sizes=(SIZE,))
    matrix = build_prior_correction_matrix(tabpfn_states, xgb_rows, sizes=(SIZE,))

    assert list(matrix["line"]) == list(PRIOR_LINE_ORDER)
    assert (
        matrix[["balanced_accuracy", "f1_macro", "mcc", "worst_class_recall", "n_predicted_classes"]]
        .notna()
        .all()
        .all()
    )


class DeterministicStubClassifier:
    def __init__(self, balanced: bool) -> None:
        self.balanced = balanced

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        return self

    def predict_proba(self, X):
        n = len(np.asarray(X))
        base = np.array([0.25, 0.25, 0.25, 0.25]) if self.balanced else np.array([0.7, 0.1, 0.1, 0.1])
        return np.tile(base, (n, 1))

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(axis=1)]


def test_cli_orchestrates_xgboost_cells_and_writes_matrix_csv(tmp_path: Path, monkeypatch) -> None:
    data_dir = tmp_path / "data"
    split_dir = tmp_path / "split"
    tabpfn_run_dir = tmp_path / "tabpfn_run"
    out_dir = tmp_path / "out"
    monkeypatch.setenv("DATA_DIR", str(tmp_path))

    y_train = np.array([0] * 10 + [1] * 2 + [2] * 2 + [3] * 2)
    X_train = np.zeros((SIZE, CHANNELS, SERIES_LENGTH), dtype=np.float32)
    save_subsample_npz(
        X_train,
        y_train,
        np.array([f"p{i}" for i in range(SIZE)]),
        np.arange(SIZE),
        size_dir(axis2_subsample_dir(data_dir), SIZE) / "subsample.npz",
    )
    split_dir.mkdir(parents=True)
    y_test = np.arange(8) % N_CLASSES
    X_test = np.zeros((8, CHANNELS, SERIES_LENGTH), dtype=np.float32)
    np.savez(split_dir / SPLIT_TEST_FILE, X=X_test, y=y_test, point=np.array([f"t{i}" for i in range(8)]))
    (split_dir / SPLIT_META_FILE).write_text(
        json.dumps({"dataset_name": "synthetic", "classes_raw": CLASSES_RAW}), encoding="utf-8"
    )

    tabpfn_raw = np.full((8, N_CLASSES), 0.1)
    tabpfn_raw[np.arange(8), y_test] = 0.7
    priors = np.bincount(y_train, minlength=N_CLASSES) / len(y_train)
    tabpfn_bal = prior_shift(tabpfn_raw, priors)
    train_cm = np.diag(np.bincount(y_train, minlength=N_CLASSES)).tolist()
    write_prior_cell(tabpfn_run_dir, TABPFN_MODEL, SIZE, y_test, tabpfn_bal, tabpfn_bal.argmax(axis=1), train_cm)

    calls: list[str] = []

    def stub_factory(model: str, seed: int, train_size: int):
        calls.append(model)
        return DeterministicStubClassifier(balanced=model == XGBOOST_BALANCED)

    monkeypatch.setattr(run_prior_correction.prior_correction, "build_estimator", stub_factory)
    run_prior_correction.main(
        [
            "--tabpfn-run-dir",
            str(tabpfn_run_dir),
            "--out-dir",
            str(out_dir),
            "--train-sizes",
            str(SIZE),
            "--data-dir",
            str(data_dir),
            "--split-dir",
            str(split_dir),
            "--seed",
            str(SEED),
        ]
    )

    assert calls == [XGBOOST_UNWEIGHTED, XGBOOST_BALANCED]
    assert (out_dir / TABPFN_PRIOR_CSV).is_file()
    assert (out_dir / f"{PRIOR_MATRIX_STEM}.csv").is_file()
    assert (cell_out_dir(out_dir / "cells", XGBOOST_UNWEIGHTED, SIZE) / METRICS_FILE).is_file()
    assert (cell_out_dir(out_dir / "cells", XGBOOST_BALANCED, SIZE) / METRICS_FILE).is_file()
