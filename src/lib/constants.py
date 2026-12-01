"""Shared column names, split defaults, unit factors and callback settings."""

from __future__ import annotations

DEFECT_CLASS_COLUMN = "defect_class"
TEST_SIZE = 0.2
RANDOM_STATE = 42

POINT_COLUMN_VARIANTS = ("point",)

SAMPLE_ID_COLUMN = "sample_id"

MAJORITY_ESTIMATOR = "baseline_majority"
POINT_ESTIMATOR = "baseline_point"
BASELINE_MODELS = (MAJORITY_ESTIMATOR, POINT_ESTIMATOR)

KB_PER_MB = 1024
BYTES_PER_MB = 1024 * 1024
MB_PER_GB = 1024

DEFAULT_DPI = 150

JSON_INDENT = 2

EARLY_STOPPING_PATIENCE = 100
EARLY_STOPPING_MIN_DELTA = 1e-4
REDUCE_LR_FACTOR = 0.5
REDUCE_LR_PATIENCE = 50
REDUCE_LR_MIN_LR = 1e-4

PHASE_BOUNDARIES: dict[str, tuple[int, int]] = {
    "PRE": (0, 100),
    "MAIN": (100, 650),
    "POST": (650, 800),
}
