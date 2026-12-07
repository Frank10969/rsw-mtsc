import numpy as np
import pandas as pd

from lib.metadata_features import fit_metadata_features


def test_fit_metadata_features_config_cannot_readmit_label_columns() -> None:
    rng = np.random.default_rng(0)
    df = pd.DataFrame(
        {
            "outcome": ["a", "b", "a", "b", "a", "b"],
            "ALL_Current": [rng.normal(size=10) for _ in range(6)],
            "ALL_Voltage": [rng.normal(size=10) for _ in range(6)],
            "scalar_metric": rng.normal(size=6),
            "category_col": ["A", "B", "A", "B", "A", "B"],
            "defect_group": "OK",
            "defect_class": "OK",
            "scalar_metric_two": 1.0,
        }
    )

    _, fit_state = fit_metadata_features(
        df,
        target_column="outcome",
        channel_columns=["ALL_Current", "ALL_Voltage"],
        config={"EXCLUDE_METADATA_COLUMNS": ["scalar_metric_two"], "EXCLUDE_COLUMN_KEYWORDS": []},
    )

    assert fit_state["metadata_cols"] == ["scalar_metric", "category_col"]
