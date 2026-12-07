from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import numpy as np

from axes.axis2_architecture_scaling.core.summary_table import (
    effective_value,
)


def test_calibratable_model_without_posthoc_has_no_effective_value() -> None:
    assert np.isnan(effective_value("minirocket", 0.4, float("nan")))
    assert effective_value("minirocket", 0.4, 0.6) == 0.6
