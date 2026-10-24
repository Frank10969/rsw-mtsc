from __future__ import annotations

import numpy as np
import pytest
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_score,
)

from lib.evaluation import calculate_metrics
from lib.evaluation.metrics import (
    aggregate_metrics_from_confusion_matrix,
    class_averaged_brier,
    classwise_ece,
)


def make_probabilities(y_pred: np.ndarray, n_classes: int) -> np.ndarray:
    proba = np.full((len(y_pred), n_classes), 0.02, dtype=float)
    for row, label in enumerate(y_pred):
        proba[row, label] = 0.9
    return proba / proba.sum(axis=1, keepdims=True)


def test_calculate_metrics_returns_expected_keys() -> None:
    y_test = np.array([0, 1, 2, 0, 1, 2])
    y_pred = np.array([0, 1, 2, 0, 1, 2])
    proba = make_probabilities(y_pred, n_classes=3)

    metrics = calculate_metrics(y_test, y_pred, y_proba=proba)

    expected_keys = {
        "accuracy",
        "f1_macro",
        "f1_weighted",
        "precision_macro",
        "precision_weighted",
        "recall_macro",
        "recall_weighted",
        "roc_auc_macro",
        "roc_auc_weighted",
        "roc_auc_ovo",
    }
    assert expected_keys.issubset(metrics)


def test_calculate_metrics_perfect_prediction() -> None:
    y_test = np.array([0, 1, 2, 0, 1, 2])
    metrics = calculate_metrics(y_test, y_test.copy())

    assert metrics["accuracy"] == pytest.approx(1.0)
    assert metrics["f1_macro"] == pytest.approx(1.0)
    assert metrics["f1_weighted"] == pytest.approx(1.0)
    assert metrics["precision_macro"] == pytest.approx(1.0)
    assert metrics["recall_macro"] == pytest.approx(1.0)


def test_calculate_metrics_without_proba_returns_nan_roc() -> None:
    y_test = np.array([0, 1, 0, 1])
    metrics = calculate_metrics(y_test, y_test.copy(), y_proba=None)

    assert np.isnan(metrics["roc_auc_macro"])
    assert np.isnan(metrics["roc_auc_weighted"])
    assert np.isnan(metrics["roc_auc_ovo"])


def test_safe_roc_auc_says_why_it_returns_nan(caplog) -> None:
    import logging

    from lib.evaluation.metrics import safe_roc_auc

    y_true = np.array([0, 1, 2, 0, 1, 2])
    off_tolerance = np.full((6, 3), 0.331)

    with caplog.at_level(logging.WARNING):
        value = safe_roc_auc(y_true, off_tolerance, multi_class="ovr", average="macro")

    assert np.isnan(value)
    assert any("roc_auc" in record.message and "nan" in record.message for record in caplog.records)


def test_class_averaged_brier_reproduces_known_constant_probability_fixture() -> None:
    y_true = np.array([0, 0, 1])
    y_proba = np.array([[0.5, 0.5], [0.5, 0.5], [0.5, 0.5]])

    assert class_averaged_brier(y_true, y_proba) == 0.25


def test_classwise_ece_is_zero_for_perfectly_calibrated_probabilities() -> None:
    confidences = np.repeat(np.linspace(0.05, 0.95, 10), 20)
    y_true = np.empty(confidences.shape[0], dtype=int)
    for group_index, confidence in enumerate(np.linspace(0.05, 0.95, 10)):
        start, end = group_index * 20, (group_index + 1) * 20
        n_positive = round(confidence * 20)
        y_true[start : start + n_positive] = 0
        y_true[start + n_positive : end] = 1
    y_proba = np.column_stack([confidences, 1 - confidences])

    assert classwise_ece(y_true, y_proba) == pytest.approx(0.0, abs=1e-9)


def test_classwise_ece_missing_class_in_y_true_does_not_crash() -> None:
    y_true = np.array([0, 0, 2, 2, 0, 2])
    y_proba = np.array(
        [
            [0.8, 0.1, 0.1],
            [0.7, 0.2, 0.1],
            [0.1, 0.1, 0.8],
            [0.2, 0.1, 0.7],
            [0.9, 0.05, 0.05],
            [0.1, 0.2, 0.7],
        ]
    )

    result = classwise_ece(y_true, y_proba)

    assert isinstance(result, float)
    assert not np.isnan(result)


def test_class_averaged_brier_missing_class_in_y_true_does_not_crash() -> None:
    y_true = np.array([0, 0, 2, 2, 0, 2])
    y_proba = np.array(
        [
            [0.8, 0.1, 0.1],
            [0.7, 0.2, 0.1],
            [0.1, 0.1, 0.8],
            [0.2, 0.1, 0.7],
            [0.9, 0.05, 0.05],
            [0.1, 0.2, 0.7],
        ]
    )

    result = class_averaged_brier(y_true, y_proba)

    assert isinstance(result, float)
    assert not np.isnan(result)


def per_class_brier(y_true: np.ndarray, y_proba: np.ndarray) -> np.ndarray:
    one_hot = np.zeros_like(y_proba)
    one_hot[np.arange(y_true.shape[0]), y_true] = 1.0
    return ((y_proba - one_hot) ** 2).mean(axis=0)


def test_class_averaged_brier_unweighted_differs_from_frequency_weighted() -> None:
    y_true = np.array([0] * 90 + [1] * 5 + [2] * 5)
    y_proba = np.zeros((100, 3))
    y_proba[:90] = [0.90, 0.05, 0.05]
    y_proba[90:95] = [0.05, 0.05, 0.90]
    y_proba[95:] = [0.05, 0.90, 0.05]

    unweighted = class_averaged_brier(y_true, y_proba)
    class_frequencies = np.array([90, 5, 5]) / 100
    weighted = float(np.average(per_class_brier(y_true, y_proba), weights=class_frequencies))

    assert unweighted != pytest.approx(weighted)
    assert unweighted > weighted


def test_classwise_ece_unweighted_differs_from_frequency_weighted() -> None:
    y_true = np.array([0] * 150 + [1] * 30 + [2] * 20)
    y_proba = np.column_stack(
        [
            np.full(200, 0.75),
            np.full(200, 0.05),
            np.full(200, 0.50),
        ]
    )

    unweighted = classwise_ece(y_true, y_proba)
    class_frequencies = np.array([150, 30, 20]) / 200
    per_class_ece = np.array([0.0, 0.10, 0.40])
    weighted = float(np.average(per_class_ece, weights=class_frequencies))

    assert unweighted == pytest.approx(np.mean(per_class_ece))
    assert unweighted != pytest.approx(weighted)
    assert unweighted > weighted


CANON_CASES = {
    "balanced four classes": (np.arange(400) % 4, (np.arange(400) + np.arange(400) % 3) % 4),
    "extreme imbalance": (
        np.r_[np.zeros(880), np.ones(15), np.full(4, 2), np.full(1, 3)].astype(int),
        np.r_[np.zeros(890), np.ones(6), np.full(3, 2), np.ones(1)].astype(int),
    ),
    "collapsed to one class": (np.arange(400) % 4, np.zeros(400, dtype=int)),
    "perfect": (np.arange(400) % 4, np.arange(400) % 4),
}


@pytest.mark.parametrize("case", list(CANON_CASES))
def test_hard_metrics_from_the_matrix_match_sklearn_on_the_labels(case):
    y_true, y_pred = CANON_CASES[case]
    labels = np.arange(4)
    derived = aggregate_metrics_from_confusion_matrix(confusion_matrix(y_true, y_pred, labels=labels))

    assert derived["accuracy"] == pytest.approx(accuracy_score(y_true, y_pred))
    assert derived["balanced_accuracy"] == pytest.approx(balanced_accuracy_score(y_true, y_pred))
    assert derived["f1_macro"] == pytest.approx(f1_score(y_true, y_pred, average="macro", zero_division=0))
    assert derived["f1_weighted"] == pytest.approx(f1_score(y_true, y_pred, average="weighted", zero_division=0))
    assert derived["precision_macro"] == pytest.approx(
        precision_score(y_true, y_pred, average="macro", zero_division=0)
    )
    assert derived["mcc"] == pytest.approx(matthews_corrcoef(y_true, y_pred), abs=1e-12)


def test_collapse_marker_and_worst_class_recall_say_what_the_averages_hide():
    y_true = np.r_[np.zeros(940), np.ones(40), np.full(15, 2), np.full(5, 3)].astype(int)
    collapsed = aggregate_metrics_from_confusion_matrix(
        confusion_matrix(y_true, np.zeros(len(y_true), dtype=int), labels=np.arange(4))
    )

    assert collapsed["n_predicted_classes"] == 1.0
    assert collapsed["worst_class_recall"] == 0.0
    assert collapsed["accuracy"] > 0.9, "the figure that would have made it look fine"


def test_balanced_accuracy_ignores_a_class_the_test_set_never_contained():
    y_true = np.array([0, 0, 1, 1, 2, 2])
    y_pred = np.array([0, 0, 1, 1, 2, 2])
    derived = aggregate_metrics_from_confusion_matrix(confusion_matrix(y_true, y_pred, labels=np.arange(4)))

    assert derived["balanced_accuracy"] == pytest.approx(1.0)
    assert derived["balanced_accuracy"] == pytest.approx(balanced_accuracy_score(y_true, y_pred))
