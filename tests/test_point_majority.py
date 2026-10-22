from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from models.point_majority.estimator import GROUP_COL, POINT_COL, PointLookupBaseline, point_majority_lookup

CLASSES = ["Burnt Spot", "Critical Error", "OK", "Surface Defect"]


def predicted_labels(model: PointLookupBaseline, points: list[str]) -> list[int]:
    return model.classes_[model.proba_for_points(np.array(points)).argmax(axis=1)].tolist()


def train_frame(rows: list[tuple[str, str]]) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=[POINT_COL, GROUP_COL])


def test_point_lookup_learns_the_majority_label_per_point():
    train_points = ["a", "a", "a", "b", "b"]
    y = np.array([1, 1, 0, 3, 3])
    model = PointLookupBaseline().fit(y, np.array(train_points))

    assert predicted_labels(model, ["b", "a"]) == [3, 1]


def test_point_lookup_falls_back_to_the_global_majority_for_an_unseen_point():
    train_points = ["a", "a", "b"]
    y = np.array([2, 2, 0])
    model = PointLookupBaseline().fit(y, np.array(train_points))

    assert predicted_labels(model, ["never_seen", "b"]) == [2, 0]


def test_point_lookup_probabilities_are_the_observed_class_mix():
    train_points = ["a", "a", "a", "a"]
    y = np.array([1, 1, 1, 3])
    proba = PointLookupBaseline().fit(y, np.array(train_points)).proba_for_points(np.array(["a"]))

    assert proba[0] == pytest.approx([0.75, 0.25])


def test_probability_columns_follow_classes_not_the_largest_label():
    y = np.array([0, 0, 3])

    model = PointLookupBaseline().fit(y, np.array(["a", "a", "b"]))

    assert list(model.classes_) == [0, 3]
    assert model.proba_for_points(np.array(["a"])).shape == (1, 2)
    assert predicted_labels(model, ["a"]) == [0]


def test_a_tie_goes_to_the_lowest_class():
    model = PointLookupBaseline().fit(np.array([3, 3, 1, 1]), np.array(["a", "a", "a", "a"]))

    proba = model.proba_for_points(np.array(["a"]))

    assert model.classes_[proba.argmax(axis=1)].tolist() == [1]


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


def test_point_majority_agrees_with_point_lookup_baseline():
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

    baseline = PointLookupBaseline().fit(train[GROUP_COL].map(CLASSES.index).to_numpy(), train[POINT_COL].to_numpy())
    predicted = baseline.classes_[baseline.proba_for_points(np.array(test_points)).argmax(axis=1)]
    by_histogram = [CLASSES[index] for index in predicted]

    assert by_frame == ["OK", "Burnt Spot", "Critical Error", "OK", "OK"]
    assert by_histogram == by_frame
