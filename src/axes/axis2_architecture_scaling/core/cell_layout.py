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
    split_dir = Path(split_dir)
    X_test, y_test = load_npz_members(split_dir / SPLIT_TEST_FILE, "X", "y")
    meta = json.loads((split_dir / SPLIT_META_FILE).read_text(encoding="utf-8"))
    classes_raw = np.array(meta["classes_raw"])
    return X_test, y_test, classes_raw


def cell_name(model: str, train_size: int) -> str:
    return f"{model}@{train_size}"


def cell_out_dir(run_dir: str | Path, model: str, train_size: int) -> Path:
    return Path(run_dir) / f"n{train_size}" / model


def default_run_dir() -> Path:
    return paths.results_dir() / "axes" / "axis2" / POOLED_DATASET


def load_run_status(status_path: Path) -> dict:
    data = read_json(status_path, default={})
    return data if isinstance(data, dict) else {}


def load_train_meta_rows(split_dir: str | Path, local_indices: np.ndarray) -> pd.DataFrame:
    meta_train = pd.read_parquet(Path(split_dir) / SPLIT_TRAIN_META_FILE)
    return meta_train.iloc[local_indices].reset_index(drop=True)


def load_test_meta_rows(split_dir: str | Path) -> pd.DataFrame:
    return pd.read_parquet(Path(split_dir) / SPLIT_TEST_META_FILE)
