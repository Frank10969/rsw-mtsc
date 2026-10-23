from typing import Any

import numpy as np


def extract_numeric_metrics(metrics: dict[str, Any]) -> dict[str, float | int | None]:
    numeric: dict[str, float | int | None] = {}
    for key, value in metrics.items():
        if value is None:
            numeric[key] = None
        elif isinstance(value, bool):
            continue
        elif isinstance(value, (int, float)):
            numeric[key] = value
        elif isinstance(value, (np.floating, np.integer)):
            numeric[key] = value.item()
    return numeric
