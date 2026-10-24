import numpy as np
import pandas as pd
import pytest

from lib.metadata_features import fit_metadata_features

EXCLUSIONS = """
[metadata]
columns = []
keywords = ["station"]

[axis2]
columns = []
"""


@pytest.fixture(autouse=True)
def exclusions_file(tmp_path, monkeypatch):
    path = tmp_path / "exclusions.toml"
    path.write_text(EXCLUSIONS, encoding="utf-8")
    monkeypatch.setenv("METADATA_EXCLUSIONS_FILE", str(path))


def make_channel_dataframe(n_samples: int = 6, seq_len: int = 10) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    df = pd.DataFrame(
        {
            "defect_class": ["a", "b", "a", "b", "a", "b"][:n_samples],
            "ALL_Current": [rng.normal(size=seq_len).astype(float) for _ in range(n_samples)],
            "ALL_Voltage": [rng.normal(size=seq_len).astype(float) for _ in range(n_samples)],
            "scalar_metric": rng.normal(size=n_samples),
            "category_col": ["A", "B", "A", "B", "A", "B"][:n_samples],
        }
    )
    return df


def test_fit_metadata_features_excludes_target_and_channels() -> None:
    df = make_channel_dataframe()
    meta, _ = fit_metadata_features(df, target_column="defect_class", channel_columns=["ALL_Current", "ALL_Voltage"])
    assert "defect_class" not in meta.columns
    assert "ALL_Current" not in meta.columns
    assert "ALL_Voltage" not in meta.columns
    assert "scalar_metric" in meta.columns


def test_fit_metadata_features_one_hot_encodes_categoricals() -> None:
    df = make_channel_dataframe()
    meta, _ = fit_metadata_features(df, target_column="defect_class", channel_columns=["ALL_Current", "ALL_Voltage"])
    assert "category_col" not in meta.columns
    assert any(column.startswith("category_col_") for column in meta.columns)


def test_fit_metadata_features_excludes_keyword_columns() -> None:
    df = make_channel_dataframe()
    df["station_id"] = 1.0
    df["Station_Name"] = 2.0
    meta, _ = fit_metadata_features(df, target_column="defect_class", channel_columns=["ALL_Current", "ALL_Voltage"])
    assert "station_id" not in meta.columns
    assert "Station_Name" not in meta.columns


def test_fit_metadata_features_respects_config_override() -> None:
    df = make_channel_dataframe()
    df["custom_excluded"] = 9.0
    config = {
        "EXCLUDE_METADATA_COLUMNS": ["defect_class", "custom_excluded"],
        "EXCLUDE_COLUMN_KEYWORDS": [],
    }
    meta, _ = fit_metadata_features(
        df,
        target_column="defect_class",
        channel_columns=["ALL_Current", "ALL_Voltage"],
        config=config,
    )
    assert "custom_excluded" not in meta.columns
    assert "scalar_metric" in meta.columns


def test_fit_metadata_features_config_cannot_readmit_label_columns() -> None:
    df = make_channel_dataframe()
    df["defect_group"] = "OK"
    df["scalar_metric_two"] = 1.0

    meta, _ = fit_metadata_features(
        df,
        target_column="defect_class",
        channel_columns=["ALL_Current", "ALL_Voltage"],
        config={"EXCLUDE_METADATA_COLUMNS": ["scalar_metric_two"], "EXCLUDE_COLUMN_KEYWORDS": []},
    )

    assert "defect_group" not in meta.columns, "base label exclusion was dropped by a narrower config"
    assert "defect_class" not in meta.columns, "target column was dropped by a narrower config"
    assert "scalar_metric_two" not in meta.columns, "the caller's own exclusion stopped working"
