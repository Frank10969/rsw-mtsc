"""Pooled population loading and the frozen point-aware train/test split."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from lib.columns import CHANNEL_COLUMNS, TARGET_COLUMN
from lib.constants import TEST_SIZE
from lib.data_loading import N_TIMEPOINTS
from lib.logging_setup import get_logger
from lib.runlog import log_rss, malloc_trim
from lib.splits.frozen import make_frozen_split_point_aware
from lib.splits.split_bundle import (
    BUNDLE_SCHEMA_VERSION,
    POOLED_DATASET,
    SPLIT_META_FILE,
    SplitBundle,
    drop_channel_nan_rows,
    load_split_bundle,
    materialize_channels,
    resolve_point_column,
    save_split_bundle,
)

logger = get_logger(__name__)


def spill_root() -> Path:
    """Return the directory for large temporary arrays, ``TMPDIR`` if set."""
    tmpdir = os.environ.get("TMPDIR")
    if tmpdir:
        return Path(tmpdir)
    var_tmp = Path("/var/tmp")
    return var_tmp if var_tmp.is_dir() else Path(tempfile.gettempdir())


def load_pooled_population(
    target_length: int = N_TIMEPOINTS,
    memmap_dir: Path | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, str, Path, pd.DataFrame]:
    """Load the pooled welds and write the channel tensor to a memmap.

    Rows with NaN in any channel are dropped. Each channel starts at its pre-padding offset and is
    zero-padded to ``target_length``.

    Parameters
    ----------
    target_length : int, default=N_TIMEPOINTS
        Length of every series after padding.
    memmap_dir : Path, default=None
        Directory of the memmap file. None uses ``spill_root()``.

    Returns
    -------
    X : memmap of shape (n_welds, n_channels, target_length)
        Float32 channel tensor.
    y : ndarray of shape (n_welds,)
        Encoded class labels.
    point : ndarray of shape (n_welds,)
        Welding point id as str.
    classes : ndarray of shape (n_classes,)
        Raw class names in label-code order.
    dataset_name : str
        Name of the pooled dataset.
    memmap_path : Path
        Backing file of ``X``. The caller deletes it.
    meta_frame : DataFrame
        Remaining non-channel columns, one row per weld.

    Raises
    ------
    ValueError
        If the target, point or a channel column is missing.
    """
    import gc

    from sklearn.preprocessing import LabelEncoder

    from lib.splits.factory_data import TIMESERIES_PADDING, load_and_merge_datasets

    frame = load_and_merge_datasets()
    log_rss("after load_and_merge_datasets")

    point_col = resolve_point_column(frame)
    required = [TARGET_COLUMN, point_col, *CHANNEL_COLUMNS]
    missing = [column for column in required if column not in frame.columns]
    if missing:
        raise ValueError(f"Merged DataFrame missing required columns: {missing}")
    meta_cols = [column for column in frame.columns if column not in CHANNEL_COLUMNS]
    frame = frame[[*meta_cols, *CHANNEL_COLUMNS]].reset_index(drop=True)
    gc.collect()
    log_rss(f"after keep {len(meta_cols)} meta + {len(CHANNEL_COLUMNS)} channel cols")

    frame = drop_channel_nan_rows(frame, CHANNEL_COLUMNS)
    gc.collect()
    log_rss("after drop_channel_nan_rows")

    y_raw = frame[TARGET_COLUMN].astype(str).to_numpy()
    point = frame[point_col].to_numpy().astype(str)
    gc.collect()
    log_rss("after extracting y_raw + point")

    if memmap_dir is None:
        memmap_dir = spill_root()
    memmap_path = Path(memmap_dir) / f"axis1_X_{os.getpid()}.dat"

    # Channels are moved column by column into the memmap to bound peak RAM.
    pre_pad = {channel: int(TIMESERIES_PADDING.get(channel, {}).get("pre", 0)) for channel in CHANNEL_COLUMNS}
    X = materialize_channels(frame, CHANNEL_COLUMNS, target_length, pre_pad, memmap_path)
    gc.collect()
    malloc_trim()
    meta_frame = frame.reset_index(drop=True)
    log_rss("after X materialised, channels popped, malloc_trim")

    encoder = LabelEncoder()
    y = encoder.fit_transform(y_raw)

    logger.info(
        "Population %s: %d welds, %d classes (%s), %d unique points, X shape=%s",
        POOLED_DATASET,
        len(y),
        len(encoder.classes_),
        list(encoder.classes_),
        len(np.unique(point)),
        X.shape,
    )
    return X, y, point, encoder.classes_, POOLED_DATASET, memmap_path, meta_frame


def merge_axis1_axis2_population(
    dataset_config: dict[str, Any],
    memmap_dir: Path | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, str, Path, pd.DataFrame]:
    """Load the population named in a dataset config.

    Parameters
    ----------
    dataset_config : dict
        Config with key ``"name"``. Only ``POOLED_DATASET`` is supported.
    memmap_dir : Path, default=None
        Directory of the memmap file. None uses ``spill_root()``.

    Returns
    -------
    population : tuple
        See ``load_pooled_population``.

    Raises
    ------
    ValueError
        If the config names another dataset.
    """
    name = dataset_config.get("name")
    if name != POOLED_DATASET:
        raise ValueError(f"Unknown dataset {name!r}; only {POOLED_DATASET!r} is supported")
    return load_pooled_population(memmap_dir=memmap_dir)


def get_or_create_split_bundle(
    dataset_config: dict[str, Any],
    split_dir: Path,
    seed: int,
) -> SplitBundle:
    """Load the cached frozen split, or build and save it.

    A cache written with an older bundle schema is rebuilt. The split is stratified by point and class.

    Parameters
    ----------
    dataset_config : dict
        Config with key ``"name"``, see ``merge_axis1_axis2_population``.
    split_dir : Path
        Cache directory of the split bundle.
    seed : int
        Random state of the split.

    Returns
    -------
    bundle : SplitBundle
        Train and test tensors, labels, point ids, indices and metadata.
    """
    if (split_dir / SPLIT_META_FILE).exists():
        cached_meta = json.loads((split_dir / SPLIT_META_FILE).read_text(encoding="utf-8"))
        if cached_meta.get("bundle_schema_version", 1) >= BUNDLE_SCHEMA_VERSION:
            return load_split_bundle(split_dir)
        logger.info(
            "Split bundle at %s is schema v%s < v%d; rebuilding to add factory + metadata",
            split_dir,
            cached_meta.get("bundle_schema_version", 1),
            BUNDLE_SCHEMA_VERSION,
        )

    import gc

    split_dir.mkdir(parents=True, exist_ok=True)
    X, y, point, classes_raw, name, memmap_path, meta_frame = merge_axis1_axis2_population(
        dataset_config, memmap_dir=split_dir
    )
    log_rss("after merge_axis1_axis2_population")

    train_index, test_index, meta = make_frozen_split_point_aware(y, point, test_size=TEST_SIZE, random_state=seed)
    logger.info(
        "Created point-aware split: train=%d, test=%d, orphan_test_points=%d",
        len(train_index),
        len(test_index),
        meta["n_orphan_test_points"],
    )
    X_train = np.asarray(X[train_index])
    log_rss("after materialise X_train")
    X_test = np.asarray(X[test_index])
    log_rss("after materialise X_test")
    # Release the full tensor and its memmap file before the bundle is saved.
    del X
    gc.collect()
    malloc_trim()
    if memmap_path is not None and memmap_path.exists():
        try:
            memmap_path.unlink()
            logger.info("Deleted X memmap temp %s", memmap_path)
        except OSError as exc:
            logger.warning("Could not delete memmap temp %s: %s", memmap_path, exc)
    log_rss("after releasing memmap")
    meta_train = meta_frame.iloc[train_index].reset_index(drop=True) if meta_frame is not None else None
    meta_test = meta_frame.iloc[test_index].reset_index(drop=True) if meta_frame is not None else None
    bundle = SplitBundle(
        dataset_name=name,
        X_train=X_train,
        y_train=y[train_index],
        point_train=point[train_index],
        train_idx=train_index,
        X_test=X_test,
        y_test=y[test_index],
        point_test=point[test_index],
        test_idx=test_index,
        classes_raw=classes_raw,
        meta_train=meta_train,
        meta_test=meta_test,
    )
    save_split_bundle(split_dir, bundle, meta)
    return bundle
