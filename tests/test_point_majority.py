from __future__ import annotations

import numpy as np
import pytest

from models.point_majority.estimator import PointLookupBaseline


def test_each_point_maps_to_its_class_mix_and_an_unseen_point_to_the_global_majority():
    y = np.array([1, 1, 0, 2, 2, 2])
    points = np.array(["a", "a", "a", "b", "b", "b"])
    model = PointLookupBaseline().fit(y, points)

    proba = model.proba_for_points(np.array(["a", "b", "unseen"]))

    assert proba == pytest.approx(np.array([[1 / 3, 2 / 3, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0, 1.0]]))


def test_a_tie_goes_to_the_lowest_class():
    model = PointLookupBaseline().fit(np.array([3, 3, 1, 1]), np.array(["a", "a", "a", "a"]))

    proba = model.proba_for_points(np.array(["a"]))

    assert model.classes_[proba.argmax(axis=1)].tolist() == [1]


def test_probability_columns_follow_the_observed_classes():
    model = PointLookupBaseline().fit(np.array([0, 0, 3]), np.array(["a", "a", "b"]))

    assert model.classes_.tolist() == [0, 3]
    assert model.proba_for_points(np.array(["b"])).tolist() == [[0.0, 1.0]]
