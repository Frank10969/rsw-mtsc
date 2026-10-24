"""Detection of array-valued signal columns in raw DataFrames."""

from __future__ import annotations

import numpy as np
import pandas as pd

N_TIMEPOINTS = 800
CHANNEL_PREFIX = "ALL"


def detect_array_columns(df: pd.DataFrame, sample_size: int = 5) -> list[str]:
    """Return columns holding an ndarray among their first non-null values.

    Only the first ``sample_size`` non-null values of each column are inspected.
    """
    array_columns: list[str] = []
    for column in df.columns:
        for i, val in enumerate(df[column].dropna().values):
            if isinstance(val, np.ndarray):
                array_columns.append(column)
                break
            if i >= sample_size - 1:
                break
    return array_columns


def get_channel_columns(df: pd.DataFrame) -> list[str]:
    """Return array columns whose name contains ``CHANNEL_PREFIX``."""
    return [column for column in detect_array_columns(df) if CHANNEL_PREFIX in column]


__all__ = [
    "N_TIMEPOINTS",
    "detect_array_columns",
    "get_channel_columns",
]
