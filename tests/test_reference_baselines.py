from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import confusion_matrix

from axes.reference_baselines import GROUP_COL, POINT_COL, point_majority_lookup

CLASSES = ["Burnt Spot", "Critical Error", "OK", "Surface Defect"]


def train_frame(rows: list[tuple[str, str]]) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=[POINT_COL, GROUP_COL])


def test_clear_majority_wins():
    lookup, tied = point_majority_lookup(train_frame([("p1", "OK"), ("p1", "OK"), ("p1", "Burnt Spot")]), CLASSES)
    assert lookup["p1"] == "OK"
    assert tied == []


def test_tie_goes_to_the_alphabetically_first_group():
    lookup, tied = point_majority_lookup(
        train_frame([("p1", "OK"), ("p1", "OK"), ("p1", "Burnt Spot"), ("p1", "Burnt Spot")]), CLASSES
    )
    assert lookup["p1"] == "Burnt Spot"
    assert tied == ["p1"]


def test_lookup_does_not_depend_on_row_order():
    rows = [("p1", "OK"), ("p1", "Burnt Spot"), ("p2", "Surface Defect"), ("p2", "Surface Defect"), ("p2", "OK")]
    forward, _ = point_majority_lookup(train_frame(rows), CLASSES)
    reverse, _ = point_majority_lookup(train_frame(list(reversed(rows))), CLASSES)
    assert forward.to_dict() == reverse.to_dict()


def test_majority_floor_matches_the_analytic_value():
    from lib.evaluation.metrics import aggregate_metrics_from_confusion_matrix

    ok_share = 0.9
    n = 500
    n_ok = round(n * ok_share)
    y_true = pd.Series(["OK"] * n_ok + ["Surface Defect"] * (n - n_ok))
    matrix = confusion_matrix(y_true, pd.Series("OK", index=y_true.index), labels=CLASSES)
    metrics = aggregate_metrics_from_confusion_matrix(matrix)

    assert metrics["accuracy"] == pytest.approx(ok_share, abs=1e-5)
    assert metrics["f1_macro"] == pytest.approx(2 * ok_share / (1 + ok_share) / 4, abs=1e-5)


def test_point_majority_agrees_with_point_lookup_baseline():
    from axes.axis2_architecture_scaling.baseline_cell import PointLookupBaseline

    rows = (
        [("clear", "OK")] * 3
        + [("clear", "Burnt Spot")]
        + [("tie", "Surface Defect")] * 2
        + [("tie", "Burnt Spot")] * 2
        + [("tie3", "OK"), ("tie3", "Critical Error"), ("tie3", "Surface Defect")]
        + [("filler", "OK")] * 6
    )
    train = train_frame(rows)
    test_points = ["clear", "tie", "tie3", "filler", "orphan"]

    lookup, _ = point_majority_lookup(train, CLASSES)
    fallback = train[GROUP_COL].value_counts().idxmax()
    by_frame = [str(lookup.get(point, fallback)) for point in test_points]

    baseline = PointLookupBaseline().fit(
        None, train[GROUP_COL].map(CLASSES.index).to_numpy(), points=train[POINT_COL].to_numpy()
    )
    predicted = baseline.classes_[baseline.proba_for_points(np.array(test_points)).argmax(axis=1)]
    by_histogram = [CLASSES[index] for index in predicted]

    assert by_frame == ["OK", "Burnt Spot", "Critical Error", "OK", "OK"]
    assert by_histogram == by_frame
