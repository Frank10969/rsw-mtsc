from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal
from sklearn.metrics import confusion_matrix

pytest.importorskip("resource")

from axes.axis3_heterogeneity.core import training_base
from axes.axis3_heterogeneity.core.artifact_layout import TRUE_COLUMN
from axes.axis3_heterogeneity.core.evaluate import PREDICTED_COLUMN, class_indices, metrics_record
from axes.axis3_heterogeneity.core.training_base_io import confusion_metrics
from lib.splits.axis3 import CRITICAL_ERROR_LABEL, FOUR_CLASSES
from tests.unit.axis3_fakes import FakeTrainableClassifier

THREE_CLASSES = tuple(name for name in FOUR_CLASSES if name != CRITICAL_ERROR_LABEL)
FOUR_TRUE = np.repeat([0, 1, 2, 3], [6, 5, 4, 5])
FOUR_PRED = np.array([0] * 5 + [1] + [1] * 4 + [0] + [2] * 3 + [3] + [3] * 4 + [0])
THREE_KEEP = FOUR_TRUE != 2
THREE_TRUE = FOUR_TRUE[THREE_KEEP]
THREE_PRED = np.array([0] * 5 + [1] + [1] * 4 + [0] + [3] * 4 + [0])

SCALAR_KEYS = (
    "accuracy",
    "balanced_accuracy",
    "f1_macro",
    "f1_weighted",
    "precision_macro",
    "mcc",
    "worst_class_recall",
    "n_predicted_classes",
)

EXPECTED_BLOCKS = pd.DataFrame(
    {
        "accuracy": [0.8, 0.8125],
        "balanced_accuracy": [0.7958333333333334, 0.8111111111111112],
        "f1_macro": [0.8065934065934067, 0.8193732193732195],
        "f1_weighted": [0.8021978021978023, 0.8162393162393163],
        "precision_macro": [0.8285714285714285, 0.8380952380952381],
        "mcc": [0.7322412544767918, 0.7202891379436084],
        "worst_class_recall": [0.75, 0.8],
        "n_predicted_classes": [4.0, 3.0],
        "recall_OK": [0.8333333333333334, 0.8333333333333334],
        "recall_Burnt Spot": [0.8, 0.8],
        "recall_Critical Error": [0.75, 0.0],
        "recall_Surface Defect": [0.8, 0.8],
        "f1_OK": [0.7692307692307692, 0.7692307692307692],
        "f1_Burnt Spot": [0.8000000000000002, 0.8000000000000002],
        "f1_Critical Error": [0.8571428571428571, 0.0],
        "f1_Surface Defect": [0.8000000000000002, 0.888888888888889],
    },
    index=["four", "three"],
)


def block_row(
    y_true: np.ndarray, y_pred: np.ndarray, classes: tuple[str, ...] = tuple(FOUR_CLASSES)
) -> dict[str, float]:
    block = confusion_metrics(y_true, y_pred, classes)
    return (
        {key: block[key] for key in SCALAR_KEYS}
        | {f"recall_{name}": value for name, value in block["recall_per_class"].items()}
        | {f"f1_{name}": value for name, value in block["f1_per_class"].items()}
    )


def test_metric_block_frame_is_pinned_for_a_four_and_a_three_class_tree() -> None:
    observed = pd.DataFrame(
        {"four": block_row(FOUR_TRUE, FOUR_PRED), "three": block_row(THREE_TRUE, THREE_PRED, THREE_CLASSES)}
    ).T

    assert_frame_equal(observed, EXPECTED_BLOCKS)


def test_metric_block_keeps_its_keys() -> None:
    block = confusion_metrics(FOUR_TRUE, FOUR_PRED)

    assert list(block) == [
        "class_order",
        "confusion_matrix",
        "test_class_counts",
        "recall_per_class",
        "f1_per_class",
        *SCALAR_KEYS,
    ]
    assert block["class_order"] == list(FOUR_CLASSES)


def test_metric_block_matches_the_table_row_in_a_four_class_tree() -> None:
    matrix = confusion_matrix(FOUR_TRUE, FOUR_PRED, labels=np.arange(len(FOUR_CLASSES)))
    row = metrics_record(matrix)

    block = confusion_metrics(FOUR_TRUE, FOUR_PRED)

    for key in SCALAR_KEYS:
        assert block[key] == pytest.approx(row[key])


def test_metric_block_matches_the_table_row_in_a_three_class_tree() -> None:
    matrix = confusion_matrix(THREE_TRUE, THREE_PRED, labels=np.arange(len(FOUR_CLASSES)))
    row = metrics_record(matrix, indices=class_indices(THREE_CLASSES))

    block = confusion_metrics(THREE_TRUE, THREE_PRED, THREE_CLASSES)

    for key in SCALAR_KEYS:
        assert block[key] == pytest.approx(row[key])
    assert np.array(block["confusion_matrix"]).shape == (len(FOUR_CLASSES), len(FOUR_CLASSES))
    assert block["class_order"] == list(FOUR_CLASSES)


def test_metric_block_changes_only_the_two_macro_means_for_a_dropped_class() -> None:
    four_class_call = confusion_metrics(THREE_TRUE, THREE_PRED)
    tree_call = confusion_metrics(THREE_TRUE, THREE_PRED, THREE_CLASSES)

    changed = {key for key in four_class_call if four_class_call[key] != tree_call[key]}

    assert changed == {"f1_macro", "precision_macro"}


THREE_CODES = [FOUR_CLASSES.index(name) for name in THREE_CLASSES]
SEED = 42


def table_row(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    matrix = confusion_matrix(y_true, y_pred, labels=np.arange(len(FOUR_CLASSES)))
    return metrics_record(matrix, indices=class_indices(THREE_CLASSES))


def three_class_fit(monkeypatch: pytest.MonkeyPatch) -> training_base.TrainingBaseResult:
    monkeypatch.setattr(
        training_base, "build_training_base_classifier", lambda seed, fit_mode: FakeTrainableClassifier(THREE_CODES)
    )
    y_train = np.array([0, 1, 3, 0, 1, 3, 0, 1, 3])
    y_test = np.array([0, 1, 3, 3, 1, 0, 1])
    X_train = pd.DataFrame({"f0": np.arange(len(y_train), dtype=float)})
    X_test = pd.DataFrame({"f0": np.arange(len(y_test), dtype=float)})
    return training_base.fit_predict(
        training_base.TrainingBase("D-HI"),
        X_train,
        y_train,
        X_test,
        y_test,
        np.array([f"t{i}" for i in range(len(y_test))]),
        SEED,
        "fit_with_cache",
        np.array([f"r{i}" for i in range(len(y_train))]),
        THREE_CLASSES,
    )


def test_fit_predict_three_class_training_base_matches_the_table_f1_macro(monkeypatch) -> None:
    result = three_class_fit(monkeypatch)

    train_pred = result.predictions_train[PREDICTED_COLUMN].to_numpy()
    for block, row in (
        (result.metrics, table_row(result.predictions[TRUE_COLUMN].to_numpy(), result.predictions[PREDICTED_COLUMN])),
        (result.metrics["train"], table_row(result.predictions_train[TRUE_COLUMN].to_numpy(), train_pred)),
    ):
        assert block["f1_macro"] == pytest.approx(row["f1_macro"])
        assert block["precision_macro"] == pytest.approx(row["precision_macro"])
