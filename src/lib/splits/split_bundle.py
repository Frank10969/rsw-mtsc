"""Frozen split bundle: dataclass, channel materialization and storage."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from lib import paths
from lib.columns import CHANNEL_COLUMNS, TARGET_COLUMN
from lib.constants import POINT_COLUMN_VARIANTS
from lib.io import load_npz_members
from lib.logging_setup import get_logger
from lib.preprocessing import nan_timeseries_mask
from lib.runlog import log_rss

logger = get_logger(__name__)

BYTES_PER_GB_DECIMAL = 1e9
FLOAT32_ITEMSIZE = np.dtype(np.float32).itemsize

POOLED_DATASET = "pooled"
FROZEN_SPLIT_DIRNAME = "frozen_split"


SPLIT_TRAIN_FILE = "train.npz"
SPLIT_TEST_FILE = "test.npz"
SPLIT_META_FILE = "split_meta.json"
SPLIT_TRAIN_META_FILE = "train_meta.parquet"
SPLIT_TEST_META_FILE = "test_meta.parquet"
BUNDLE_SCHEMA_VERSION = 2


def frozen_split_dir() -> Path:
    """Return the directory of the frozen split bundle."""
    return paths.data_dir() / FROZEN_SPLIT_DIRNAME


def pooled_datasets() -> dict[str, dict[str, Any]]:
    """Return the dataset config of the pooled dataset, keyed by name."""
    return {
        POOLED_DATASET: {
            "name": POOLED_DATASET,
            "target_column": TARGET_COLUMN,
            "norm_type": None,
            "channel_columns": CHANNEL_COLUMNS,
        },
    }


@dataclass
class SplitBundle:
    """Train and test arrays of one frozen split.

    Attributes
    ----------
    dataset_name : str
        Name of the source dataset.
    X_train, X_test : ndarray of shape (n, n_channels, n_timepoints)
        Signals.
    y_train, y_test : ndarray of shape (n,)
        Integer class codes into ``classes_raw``.
    point_train, point_test : ndarray of str of shape (n,)
        Weld point of each sample.
    train_idx, test_idx : ndarray of shape (n,)
        Row positions in the merged dataset.
    classes_raw : ndarray of shape (n_classes,)
        Class names.
    meta_train, meta_test : DataFrame, default=None
        Per-sample metadata. None if not stored.
    """

    dataset_name: str
    X_train: NDArray[Any]
    y_train: NDArray[Any]
    point_train: NDArray[Any]
    train_idx: NDArray[Any]
    X_test: NDArray[Any]
    y_test: NDArray[Any]
    point_test: NDArray[Any]
    test_idx: NDArray[Any]
    classes_raw: NDArray[Any]
    meta_train: pd.DataFrame | None = None
    meta_test: pd.DataFrame | None = None


def resolve_point_column(df: pd.DataFrame) -> str:
    """Return the first name in ``POINT_COLUMN_VARIANTS`` present in ``df``."""
    for name in POINT_COLUMN_VARIANTS:
        if name in df.columns:
            return name
    raise ValueError(f"No point column among {POINT_COLUMN_VARIANTS} in columns {list(df.columns)[:20]}")


def drop_channel_nan_rows(df: pd.DataFrame, channel_columns: list[str]) -> pd.DataFrame:
    """Drop rows with NaN in any channel and reset the index."""
    nan_mask = nan_timeseries_mask(df, channel_columns)
    n_dropped = int(nan_mask.sum())
    if n_dropped > 0:
        logger.info("Dropped %d rows with NaN in any of %s", n_dropped, channel_columns)
        df = df.loc[~nan_mask].reset_index(drop=True)
    return df


def materialize_channels(
    df: pd.DataFrame,
    channel_columns: list[str],
    target_length: int,
    pre_pad_per_col: dict[str, int],
    memmap_path: Path,
) -> np.memmap[Any, Any]:
    """Write signal columns into a float32 memmap, one column at a time.

    Each column is popped from ``df`` after use to keep peak memory low. A series
    starts after ``pre_pad_per_col[column]`` zeros. The rest of the row stays 0.

    Parameters
    ----------
    df : DataFrame
        Rows to convert. The channel columns are removed in place.
    channel_columns : list of str
        Columns in channel order.
    target_length : int
        Output length per channel.
    pre_pad_per_col : dict of str to int
        Leading zeros per column. Absent columns get none.
    memmap_path : Path
        File backing the memmap.

    Returns
    -------
    memmap of shape (n_samples, n_channels, target_length)

    Raises
    ------
    ValueError
        If a channel column is missing.
    RuntimeError
        If padding plus series length exceeds ``target_length``.
    """
    import gc

    n = len(df)
    n_ch = len(channel_columns)
    memmap_path.parent.mkdir(parents=True, exist_ok=True)
    logger.info(
        "Allocating X memmap %s (%.2f GB)",
        memmap_path,
        n * n_ch * target_length * FLOAT32_ITEMSIZE / BYTES_PER_GB_DECIMAL,
    )
    X = np.memmap(memmap_path, dtype=np.float32, mode="w+", shape=(n, n_ch, target_length))

    for i, column in enumerate(channel_columns):
        if column not in df.columns:
            raise ValueError(f"Channel column {column!r} missing from DataFrame")
        col_values = df.pop(column).values
        gc.collect()
        log_rss(f"popped {column!r}")

        pre = int(pre_pad_per_col.get(column, 0))
        for j in range(n):
            a = np.asarray(col_values[j], dtype=np.float32)
            L = a.shape[0]
            if pre + L > target_length:
                raise RuntimeError(
                    f"Channel {column!r} row {j}: pre-pad {pre} + length {L} exceeds target {target_length}"
                )
            X[j, i, pre : pre + L] = a

        del col_values
        gc.collect()
        log_rss(f"wrote channel {i} ({column!r}) to X memmap")

    X.flush()
    return X


def save_split_bundle(split_dir: Path, bundle: SplitBundle, split_meta: dict[str, Any]) -> None:
    """Write the bundle as train and test npz files plus metadata.

    ``split_meta`` is stored as JSON with the dataset name, class names and
    ``BUNDLE_SCHEMA_VERSION``. Metadata frames go to parquet if present.
    """
    split_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        split_dir / SPLIT_TRAIN_FILE,
        X=bundle.X_train,
        y=bundle.y_train,
        point=bundle.point_train.astype("U"),
        indices=bundle.train_idx,
    )
    np.savez_compressed(
        split_dir / SPLIT_TEST_FILE,
        X=bundle.X_test,
        y=bundle.y_test,
        point=bundle.point_test.astype("U"),
        indices=bundle.test_idx,
    )
    if bundle.meta_train is not None:
        bundle.meta_train.to_parquet(split_dir / SPLIT_TRAIN_META_FILE)
    if bundle.meta_test is not None:
        bundle.meta_test.to_parquet(split_dir / SPLIT_TEST_META_FILE)
    meta_out = dict(split_meta)
    meta_out["dataset_name"] = bundle.dataset_name
    meta_out["classes_raw"] = [str(raw_class) for raw_class in bundle.classes_raw]
    meta_out["bundle_schema_version"] = BUNDLE_SCHEMA_VERSION
    (split_dir / SPLIT_META_FILE).write_text(json.dumps(meta_out, indent=2), encoding="utf-8")
    logger.info("Saved split bundle to %s (train=%d, test=%d)", split_dir, len(bundle.y_train), len(bundle.y_test))


def read_split_meta(split_dir: Path) -> dict[str, Any]:
    """Return the metadata written by ``save_split_bundle``."""
    meta: dict[str, Any] = json.loads((split_dir / SPLIT_META_FILE).read_text(encoding="utf-8"))
    return meta


def load_split_bundle(split_dir: Path) -> SplitBundle:
    """Load a bundle written by ``save_split_bundle``."""
    meta = read_split_meta(split_dir)

    X_train, y_train, point_train, train_idx = load_npz_members(
        split_dir / SPLIT_TRAIN_FILE, "X", "y", "point", "indices"
    )
    X_test, y_test, point_test, test_idx = load_npz_members(split_dir / SPLIT_TEST_FILE, "X", "y", "point", "indices")
    point_train = point_train.astype(str)
    point_test = point_test.astype(str)

    classes_raw = np.array(meta["classes_raw"])
    dataset_name = meta.get("dataset_name", "")
    train_meta_path = split_dir / SPLIT_TRAIN_META_FILE
    test_meta_path = split_dir / SPLIT_TEST_META_FILE
    meta_train = pd.read_parquet(train_meta_path) if train_meta_path.exists() else None
    meta_test = pd.read_parquet(test_meta_path) if test_meta_path.exists() else None
    logger.info("Loaded split bundle from %s (train=%d, test=%d)", split_dir, len(y_train), len(y_test))
    return SplitBundle(
        dataset_name=dataset_name,
        X_train=X_train,
        y_train=y_train,
        point_train=point_train,
        train_idx=train_idx,
        X_test=X_test,
        y_test=y_test,
        point_test=point_test,
        test_idx=test_idx,
        classes_raw=classes_raw,
        meta_train=meta_train,
        meta_test=meta_test,
    )
