import numpy as np
import pandas as pd

from lib.metadata_features import fit_metadata_features


def make_channel_dataframe(n_samples: int = 6, seq_len: int = 10) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    df = pd.DataFrame(
        {
            "label": ["a", "b", "a", "b", "a", "b"][:n_samples],
            "ALL_Current": [rng.normal(size=seq_len).astype(float) for _ in range(n_samples)],
            "ALL_Voltage": [rng.normal(size=seq_len).astype(float) for _ in range(n_samples)],
            "scalar_metric": rng.normal(size=n_samples),
            "category_col": ["A", "B", "A", "B", "A", "B"][:n_samples],
        }
    )
    return df


def test_fit_metadata_features_config_cannot_readmit_label_columns() -> None:
    df = make_channel_dataframe()
    df["defect_group"] = "OK"
    df["defect_class"] = "OK"
    df["scalar_metric_two"] = 1.0

    _, fit_state = fit_metadata_features(
        df,
        target_column="label",
        channel_columns=["ALL_Current", "ALL_Voltage"],
        config={"EXCLUDE_METADATA_COLUMNS": ["scalar_metric_two"], "EXCLUDE_COLUMN_KEYWORDS": []},
    )

    assert fit_state["metadata_cols"] == ["scalar_metric", "category_col"]
