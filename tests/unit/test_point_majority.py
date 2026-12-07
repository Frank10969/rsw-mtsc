from __future__ import annotations

import numpy as np
import pandas as pd

from models.point_majority.estimator import GROUP_COL, POINT_COL, PointLookupBaseline, point_majority_lookup

CLASSES = ["Burnt Spot", "Critical Error", "OK", "Surface Defect"]


def train_frame(rows: list[tuple[str, str]]) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=[POINT_COL, GROUP_COL])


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
