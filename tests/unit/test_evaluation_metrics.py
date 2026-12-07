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

from lib.evaluation.metrics import (
    aggregate_metrics_from_confusion_matrix,
    class_averaged_brier,
    classwise_ece,
)


def test_class_averaged_brier_reproduces_known_constant_probability_fixture() -> None:
    y_true = np.array([0, 0, 1])
    y_proba = np.array([[0.5, 0.5], [0.5, 0.5], [0.5, 0.5]])

    assert class_averaged_brier(y_true, y_proba) == 0.25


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


def test_balanced_accuracy_ignores_a_class_the_test_set_never_contained():
    y_true = np.array([0, 0, 1, 1, 2, 2])
    y_pred = np.array([0, 0, 1, 1, 2, 2])
    derived = aggregate_metrics_from_confusion_matrix(confusion_matrix(y_true, y_pred, labels=np.arange(4)))

    assert derived["balanced_accuracy"] == pytest.approx(1.0)
    assert derived["balanced_accuracy"] == pytest.approx(balanced_accuracy_score(y_true, y_pred))
