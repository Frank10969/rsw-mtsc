import numpy as np
import pandas as pd

from lib.preprocessing import nan_timeseries_mask
from lib.splits.split_bundle import (
    SplitBundle,
    drop_channel_nan_rows,
    load_split_bundle,
    save_split_bundle,
)


def make_bundle(n_train=6, n_test=4, n_ch=3, t=800):
    rng = np.random.default_rng(0)
    train_idx = np.arange(n_train)
    test_idx = np.arange(n_train, n_train + n_test)

    def meta(n, factory):
        return pd.DataFrame(
            {
                "factory": [factory] * n,
                "gun_type": rng.integers(0, 3, size=n),
                "tip_wear": rng.normal(size=n),
            }
        )

    bundle = SplitBundle(
        dataset_name="synthetic",
        X_train=rng.normal(size=(n_train, n_ch, t)).astype(np.float32),
        y_train=rng.integers(0, 4, size=n_train),
        point_train=np.array([f"P{i}" for i in range(n_train)]),
        train_idx=train_idx,
        X_test=rng.normal(size=(n_test, n_ch, t)).astype(np.float32),
        y_test=rng.integers(0, 4, size=n_test),
        point_test=np.array([f"P{i}" for i in range(n_test)]),
        test_idx=test_idx,
        classes_raw=np.array(["OK", "Burnt Spot", "Critical Error", "Surface Defect"]),
        meta_train=meta(n_train, "B"),
        meta_test=meta(n_test, "A"),
    )
    split_meta = {}
    return bundle, split_meta


def test_bundle_roundtrip_keeps_factory_and_meta(tmp_path):
    bundle, split_meta = make_bundle()
    save_split_bundle(tmp_path, bundle, split_meta)
    loaded = load_split_bundle(tmp_path)

    assert list(loaded.meta_test["factory"]) == ["A"] * 4
    assert "gun_type" in loaded.meta_test.columns
    pd.testing.assert_frame_equal(loaded.meta_train, bundle.meta_train)


def test_bundle_load_without_metadata_returns_none(tmp_path):
    bundle, split_meta = make_bundle()
    bundle.meta_train = None
    bundle.meta_test = None
    save_split_bundle(tmp_path, bundle, split_meta)
    assert not (tmp_path / "train_meta.parquet").exists()
    loaded = load_split_bundle(tmp_path)
    assert loaded.meta_train is None
    assert loaded.meta_test is None


def test_drop_channel_nan_rows_delegates_to_lib_nan_mask():
    df = pd.DataFrame(
        {
            "displacement": [
                np.array([1.0, 2.0]),
                np.array([np.nan, 2.0], dtype=np.float32),
                np.array([3.0, 4.0]),
                np.array([5.0, 6.0]),
            ],
            "force": [
                np.array([1.0, 2.0]),
                np.array([1.0, 2.0]),
                np.array([1.0, np.nan]),
                np.array([1.0, 2.0]),
            ],
            "resistance": [np.array([0.5, 0.5])] * 4,
            "meta": ["a", "b", "c", "d"],
        }
    )
    channel_cols = ["displacement", "force", "resistance"]

    out = drop_channel_nan_rows(df, channel_cols)

    expected = df.loc[~nan_timeseries_mask(df, channel_cols)].reset_index(drop=True)
    pd.testing.assert_frame_equal(out, expected)
    assert list(out["meta"]) == ["a", "d"]


def test_drop_channel_nan_rows_without_nan_returns_df_unchanged():
    df = pd.DataFrame(
        {
            "displacement": [np.array([1.0, 2.0]), np.array([3.0, 4.0])],
            "force": [np.array([1.0, 2.0]), np.array([1.0, 2.0])],
            "resistance": [np.array([0.5, 0.5])] * 2,
        }
    )
    out = drop_channel_nan_rows(df, ["displacement", "force", "resistance"])
    assert out is df
