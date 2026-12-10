"""Grid search for the XGBoost metadata learner of the hybrid ensemble."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import ParameterGrid

from axes.axis2_architecture_scaling.core.cell_layout import load_train_meta_rows
from axes.axis2_architecture_scaling.core.hybrid_cell import build_xgb_meta_estimator
from lib import paths
from lib.constants import JSON_INDENT
from lib.logging_setup import get_logger
from lib.splits.axis2.subsample_creation import load_axis2_subsample
from lib.splits.axis2.val_creation import load_axis2_val

logger = get_logger(__name__)

PARAM_GRID = {
    "max_depth": [4, 6, 8, 10],
    "learning_rate": [0.03, 0.1, 0.3],
    "n_estimators": [200, 350, 500],
    "min_child_weight": [1, 5],
    "subsample": [0.8, 1.0],
    "colsample_bytree": [0.8, 1.0],
}
HPO_TRAIN_SIZE = 100_000
SCORE_COLUMN = "balanced_accuracy"
BEST_PARAMS_FILE = "best_params.json"
GRID_SCORES_FILE = "grid_scores.csv"
HPO_SUBDIR = "xgb_meta_hpo"


def default_hpo_dir() -> Path:
    """Return the default output directory of the grid search."""
    return paths.results_dir() / "axes" / "axis2" / HPO_SUBDIR


def load_hpo_data(
    split_dir: Path, axis2_dir: Path, train_size: int
) -> tuple[pd.DataFrame, np.ndarray, pd.DataFrame, np.ndarray]:
    """Load training and validation metadata rows with their labels.

    Returns
    -------
    train_meta : DataFrame
        Metadata of the training subsample.
    y_train : ndarray of shape (n_train,)
        Encoded training labels.
    val_meta : DataFrame
        Metadata of the validation set.
    y_val : ndarray of shape (n_val,)
        Encoded validation labels.
    """
    _, y_train, _, train_indices = load_axis2_subsample(train_size, axis2_dir)
    _, y_val, _, val_indices = load_axis2_val(axis2_dir)
    train_meta = load_train_meta_rows(split_dir, train_indices)
    # Validation indices also point into the training metadata.
    val_meta = load_train_meta_rows(split_dir, val_indices)
    return train_meta, y_train, val_meta, y_val


def score_grid(
    train_meta: pd.DataFrame,
    y_train: np.ndarray,
    val_meta: pd.DataFrame,
    y_val: np.ndarray,
    grid: dict[str, list[Any]],
    seed: int,
) -> pd.DataFrame:
    """Fit one estimator per grid point and score it on the validation set.

    Returns
    -------
    scores : DataFrame
        One row per combination: its hyperparameters and validation balanced accuracy.
    """
    combinations = list(ParameterGrid(grid))
    rows = []
    for index, params in enumerate(combinations, 1):
        estimator = build_xgb_meta_estimator(params, seed)
        estimator.fit(train_meta, y_train)
        score = float(balanced_accuracy_score(y_val, estimator.predict(val_meta)))
        rows.append({**params, SCORE_COLUMN: score})
        logger.info("[%d/%d] %s=%.4f %s", index, len(combinations), SCORE_COLUMN, score, params)
    return pd.DataFrame(rows)


def run_hpo(
    split_dir: Path,
    axis2_dir: Path,
    out_dir: Path,
    seed: int,
    grid: dict[str, list[Any]] = PARAM_GRID,
) -> dict[str, Any]:
    """Run the grid search and write all scores and the best parameters.

    Parameters
    ----------
    split_dir : Path
        Frozen split bundle directory.
    axis2_dir : Path
        Axis 2 data directory with subsamples and validation set.
    out_dir : Path
        Output directory, created if missing.
    seed : int
        Random seed.
    grid : dict of str to list, default=PARAM_GRID
        Hyperparameter grid.

    Returns
    -------
    best : dict
        Hyperparameters with the highest validation balanced accuracy.

    Notes
    -----
    Training uses the subsample of size ``HPO_TRAIN_SIZE``. The test split is not read.
    """
    train_meta, y_train, val_meta, y_val = load_hpo_data(split_dir, axis2_dir, HPO_TRAIN_SIZE)
    scores = score_grid(train_meta, y_train, val_meta, y_val, grid, seed)
    best_index = scores[SCORE_COLUMN].idxmax()
    # one-row frame keeps integer parameters, a Series would turn max_depth into float
    best = scores.loc[[best_index], list(grid)].to_dict("records")[0]
    out_dir.mkdir(parents=True, exist_ok=True)
    scores.to_csv(out_dir / GRID_SCORES_FILE, index=False)
    (out_dir / BEST_PARAMS_FILE).write_text(json.dumps(best, indent=JSON_INDENT), encoding="utf-8")
    logger.info("best %s=%.4f %s", SCORE_COLUMN, scores[SCORE_COLUMN].max(), best)
    return best
