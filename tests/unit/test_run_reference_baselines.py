from __future__ import annotations

import pandas as pd
import pytest
from sklearn.metrics import confusion_matrix

CLASSES = ["Burnt Spot", "Critical Error", "OK", "Surface Defect"]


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
