"""File names and loaders of the axis 2 run and cell layout."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from lib import paths
from lib.io import METRICS_FILE as METRICS_FILE
from lib.io import load_npz_members, read_json
from lib.splits.split_bundle import (
    POOLED_DATASET,
    SPLIT_META_FILE,
    SPLIT_TEST_FILE,
    SPLIT_TEST_META_FILE,
    SPLIT_TRAIN_META_FILE,
)

PROBAS_FILE = "probas.npz"
MODEL_FILE = "model.joblib"
MODEL_KERAS_FILE = "model.keras"
MANIFEST_FILE = "manifest.json"
RUN_STATUS_FILE = "run_status.json"


def load_frozen_test(split_dir: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load test cases, encoded labels and class names of the frozen split.

    Returns
    -------
    X_test : ndarray of shape (n_test, n_channels, n_timepoints)
        Test cases.
    y_test : ndarray of shape (n_test,)
        Encoded test labels.
    classes_raw : ndarray of shape (n_classes,)
        Class names in label-code order.
    """
    split_dir = Path(split_dir)
    X_test, y_test = load_npz_members(split_dir / SPLIT_TEST_FILE, "X", "y")
    meta = json.loads((split_dir / SPLIT_META_FILE).read_text(encoding="utf-8"))
    classes_raw = np.array(meta["classes_raw"])
    return X_test, y_test, classes_raw


def cell_name(model: str, train_size: int) -> str:
    """Return the cell key ``model@train_size``."""
    return f"{model}@{train_size}"


def cell_out_dir(run_dir: str | Path, model: str, train_size: int) -> Path:
    """Return the output directory of one cell inside a run."""
    return Path(run_dir) / f"n{train_size}" / model


def default_run_dir() -> Path:
    """Return the default axis 2 run directory."""
    return paths.results_dir() / "axes" / "axis2" / POOLED_DATASET


def load_run_status(status_path: Path) -> dict:
    """Load the run status file, or an empty dict if missing or not a mapping."""
    data = read_json(status_path, default={})
    return data if isinstance(data, dict) else {}


def load_train_meta_rows(split_dir: str | Path, local_indices: np.ndarray) -> pd.DataFrame:
    """Return the training metadata rows of a subsample, in subsample order."""
    meta_train = pd.read_parquet(Path(split_dir) / SPLIT_TRAIN_META_FILE)
    return meta_train.iloc[local_indices].reset_index(drop=True)


def load_test_meta_rows(split_dir: str | Path) -> pd.DataFrame:
    """Return the test metadata rows of the frozen split."""
    return pd.read_parquet(Path(split_dir) / SPLIT_TEST_META_FILE)
