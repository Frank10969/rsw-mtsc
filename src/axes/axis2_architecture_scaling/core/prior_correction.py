"""Offline TabPFN prior reversal and XGBoost empirical prior shift analysis."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from sklearn.metrics import confusion_matrix

from axes.axis2_architecture_scaling.core.cell import build_estimator, run_cell
from axes.axis2_architecture_scaling.core.cell_layout import PROBAS_FILE, cell_out_dir
from axes.axis2_architecture_scaling.core.model_groups import XGBOOST_MODELS
from lib import paths
from lib.constants import RANDOM_STATE
from lib.evaluation.metrics import aggregate_metrics_from_confusion_matrix, class_averaged_brier, classwise_ece
from lib.imbalance import prior_shift
from lib.io import METRICS_FILE, read_json
from lib.logging_setup import get_logger
from lib.splits.axis2.subsample_creation import TRAIN_SIZES

logger = get_logger(__name__)

TABPFN_MODEL = "tabpfn_icl"
XGBOOST_UNWEIGHTED, XGBOOST_BALANCED = XGBOOST_MODELS
PRIOR_LINE_ORDER = ("tabpfn_raw", "tabpfn_prior", "xgb_raw", "xgb_balanced", "xgb_prior")
TABPFN_STATE_TO_LINE = {"raw": "tabpfn_raw", "balanced": "tabpfn_prior"}
LINE_METRICS = ("balanced_accuracy", "f1_macro", "mcc", "worst_class_recall", "n_predicted_classes")
SOFT_METRICS = ("classwise_ece", "brier")
TABPFN_STATE_COLUMNS = ("train_size", "state", *LINE_METRICS, *SOFT_METRICS)
MATRIX_COLUMNS = ("train_size", "line", *LINE_METRICS)
TABPFN_PRIOR_CSV = "tabpfn_prior_states.csv"
PRIOR_MATRIX_STEM = "a2_prior_correction_matrix"
PRIOR_CORRECTION_SUBDIR = "prior_correction"


def default_prior_correction_dir() -> Path:
    """Return the default output directory for prior-correction analysis."""
    return paths.results_dir() / "axes" / "axis2" / PRIOR_CORRECTION_SUBDIR


def reverse_balanced_prior(proba: NDArray[Any], train_priors: NDArray[Any]) -> NDArray[Any]:
    """Undo balanced prior shift back to empirical training priors.

    Parameters
    ----------
    proba : ndarray of shape (n_samples, n_classes)
        Class-balanced predicted probabilities.
    train_priors : ndarray of shape (n_classes,)
        Empirical training class proportions.

    Returns
    -------
    ndarray of shape (n_samples, n_classes)
        Probabilities renormalized under empirical training priors.
    """
    return prior_shift(proba, 1.0 / np.asarray(train_priors, dtype=float))


def read_train_priors(cell_dir: Path) -> NDArray[Any]:
    """Return empirical training class shares from ``train_confusion_matrix``."""
    metrics = read_json(cell_dir / METRICS_FILE)
    if metrics is None or "train_confusion_matrix" not in metrics:
        raise ValueError(f"missing train_confusion_matrix in {cell_dir / METRICS_FILE}")
    matrix = np.asarray(metrics["train_confusion_matrix"], dtype=float)
    row_sums = matrix.sum(axis=1)
    total = float(row_sums.sum())
    if total <= 0.0:
        raise ValueError(f"empty train_confusion_matrix in {cell_dir / METRICS_FILE}")
    return np.asarray(row_sums / total, dtype=float)


def hard_metrics(y_true: NDArray[Any], y_pred: NDArray[Any], n_classes: int) -> dict[str, float]:
    """Compute aggregate confusion-matrix metrics across all ``n_classes``."""
    matrix = confusion_matrix(y_true, y_pred, labels=np.arange(n_classes))
    aggregate = aggregate_metrics_from_confusion_matrix(matrix)
    return {name: aggregate[name] for name in LINE_METRICS}


def probability_state_metrics(y_true: NDArray[Any], proba: NDArray[Any]) -> dict[str, float]:
    """Compute hard, classwise ECE, and Brier metrics from probabilities.

    Parameters
    ----------
    y_true : ndarray of shape (n_samples,)
        Encoded true class labels.
    proba : ndarray of shape (n_samples, n_classes)
        Predicted class probabilities.

    Returns
    -------
    dict of str to float
        ``LINE_METRICS`` plus ``classwise_ece`` and ``brier``.
    """
    return {
        **hard_metrics(y_true, proba.argmax(axis=1), proba.shape[1]),
        "classwise_ece": classwise_ece(y_true, proba),
        "brier": class_averaged_brier(y_true, proba),
    }


def evaluate_tabpfn_prior_states(
    run_dir: Path,
    sizes: Sequence[int] = TRAIN_SIZES,
    model: str = TABPFN_MODEL,
) -> pd.DataFrame:
    """Evaluate TabPFN with balanced priors and with prior reversal across sizes.

    Parameters
    ----------
    run_dir : Path
        Axis 2 run directory containing TabPFN cells under ``n<size>/<model>``.
    sizes : sequence of int, default=TRAIN_SIZES
        Training sizes to evaluate.
    model : str, default=TABPFN_MODEL
        TabPFN cell directory name.

    Returns
    -------
    DataFrame
        Two rows per finished size (``raw`` and ``balanced``) with hard and calibration metrics.
    """
    rows: list[dict[str, Any]] = []
    for size in sizes:
        cell_dir = cell_out_dir(run_dir, model, size)
        probas_path = cell_dir / PROBAS_FILE
        if not probas_path.exists():
            continue
        with np.load(probas_path) as data:
            y_test = np.asarray(data["y_test"])
            balanced = np.asarray(data["y_proba_test"], dtype=float)
        raw = reverse_balanced_prior(balanced, read_train_priors(cell_dir))
        rows.append({"train_size": int(size), "state": "raw", **probability_state_metrics(y_test, raw)})
        rows.append({"train_size": int(size), "state": "balanced", **probability_state_metrics(y_test, balanced)})
    return pd.DataFrame(rows, columns=list(TABPFN_STATE_COLUMNS))


def evaluate_xgboost_prior_rows(cells_dir: Path, sizes: Sequence[int] = TRAIN_SIZES) -> pd.DataFrame:
    """Score unweighted, balanced, and prior-shifted XGBoost cells across sizes.

    Parameters
    ----------
    cells_dir : Path
        Root containing ``n<size>/xgboost_unweighted`` and ``n<size>/xgboost_balanced``.
    sizes : sequence of int, default=TRAIN_SIZES
        Training sizes to evaluate.

    Returns
    -------
    DataFrame
        Rows for ``xgb_raw``, ``xgb_balanced``, and ``xgb_prior`` at each training size.
    """
    rows: list[dict[str, Any]] = []
    for size in sizes:
        for model, line in ((XGBOOST_UNWEIGHTED, "xgb_raw"), (XGBOOST_BALANCED, "xgb_balanced")):
            cell_dir = cell_out_dir(cells_dir, model, size)
            with np.load(cell_dir / PROBAS_FILE) as data:
                y_test = np.asarray(data["y_test"])
                proba = np.asarray(data["y_proba_test"], dtype=float)
                y_pred = np.asarray(data["y_pred_test"])
            n_classes = proba.shape[1]
            rows.append({"train_size": int(size), "line": line, **hard_metrics(y_test, y_pred, n_classes)})
            if model == XGBOOST_UNWEIGHTED:
                shifted_pred = prior_shift(proba, read_train_priors(cell_dir)).argmax(axis=1)
                rows.append(
                    {"train_size": int(size), "line": "xgb_prior", **hard_metrics(y_test, shifted_pred, n_classes)}
                )
    return pd.DataFrame(rows, columns=list(MATRIX_COLUMNS))


def build_prior_correction_matrix(
    tabpfn_states: pd.DataFrame,
    xgb_rows: pd.DataFrame,
    sizes: Sequence[int] = TRAIN_SIZES,
) -> pd.DataFrame:
    """Combine TabPFN state rows and XGBoost rows into the ordered matrix table.

    Parameters
    ----------
    tabpfn_states : DataFrame
        Output of :func:`evaluate_tabpfn_prior_states`.
    xgb_rows : DataFrame
        Output of :func:`evaluate_xgboost_prior_rows`.
    sizes : sequence of int, default=TRAIN_SIZES
        Training sizes to include.

    Returns
    -------
    DataFrame
        Matrix rows sorted by ``train_size`` and ``PRIOR_LINE_ORDER``.
    """
    tabpfn_matrix = tabpfn_states.assign(line=tabpfn_states["state"].map(TABPFN_STATE_TO_LINE))[list(MATRIX_COLUMNS)]
    combined = pd.concat([tabpfn_matrix, xgb_rows[list(MATRIX_COLUMNS)]], ignore_index=True)
    combined = combined[combined["train_size"].isin([int(size) for size in sizes])].copy()
    combined["line"] = pd.Categorical(combined["line"], categories=list(PRIOR_LINE_ORDER), ordered=True)
    combined = combined.sort_values(["train_size", "line"], ignore_index=True)
    combined["line"] = combined["line"].astype(str)
    return combined[list(MATRIX_COLUMNS)]


def run_prior_correction_cells(
    cells_dir: Path,
    sizes: Sequence[int] = TRAIN_SIZES,
    data_dir: Path | None = None,
    split_dir: Path | None = None,
    seed: int = RANDOM_STATE,
    estimator_factory: Callable[..., Any] | None = None,
) -> list[Path]:
    """Fit ``xgboost_unweighted`` and ``xgboost_balanced`` cells across ``sizes``.

    Parameters
    ----------
    cells_dir : Path
        Root directory receiving ``n<size>/xgboost_unweighted`` and ``n<size>/xgboost_balanced``.
    sizes : sequence of int, default=TRAIN_SIZES
        Training subsample sizes to fit.
    data_dir, split_dir : Path or None, default=None
        Axis 2 subsample root and frozen split bundle passed to ``run_cell``.
    seed : int, default=RANDOM_STATE
        Random seed forwarded to XGBoost.
    estimator_factory : callable or None, default=None
        Optional cell estimator builder. None uses ``build_estimator``.

    Returns
    -------
    list of Path
        Cell output directories processed across sizes and models.
    """
    factory = build_estimator if estimator_factory is None else estimator_factory
    written: list[Path] = []
    for size in sizes:
        for model in XGBOOST_MODELS:
            out_dir = cell_out_dir(cells_dir, model, size)
            run_cell(
                model,
                int(size),
                out_dir,
                data_dir=data_dir,
                split_dir=split_dir,
                seed=seed,
                estimator_factory=factory,
            )
            written.append(out_dir)
    return written


def run_prior_correction_analysis(
    tabpfn_run_dir: Path,
    out_dir: Path,
    sizes: Sequence[int] = TRAIN_SIZES,
    xgb_cells_dir: Path | None = None,
    data_dir: Path | None = None,
    split_dir: Path | None = None,
    seed: int = RANDOM_STATE,
    estimator_factory: Callable[..., Any] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run or evaluate XGBoost baselines, reverse TabPFN priors, and export CSVs.

    Parameters
    ----------
    tabpfn_run_dir : Path
        Axis 2 run folder holding the finished ``tabpfn_icl`` cells.
    out_dir : Path
        Output folder for ``tabpfn_prior_states.csv`` and ``a2_prior_correction_matrix.csv``.
    sizes : sequence of int, default=TRAIN_SIZES
        Training sizes to evaluate.
    xgb_cells_dir : Path or None, default=None
        Optional folder with pre-computed ``xgboost_unweighted`` and ``xgboost_balanced`` cells.
        None fits both models under ``<out_dir>/cells``.
    data_dir, split_dir : Path or None, default=None
        Axis 2 subsample root and frozen split bundle passed to ``run_cell`` when fitting XGBoost.
    seed : int, default=RANDOM_STATE
        Random seed used when fitting XGBoost cells.
    estimator_factory : callable or None, default=None
        Estimator factory forwarded to ``run_cell``. None uses ``build_estimator``.

    Returns
    -------
    tabpfn_states : DataFrame
        Raw and balanced TabPFN metrics including classwise ECE and Brier score.
    matrix : DataFrame
        Five-line prior-correction matrix table across training sizes.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cells_dir = Path(xgb_cells_dir) if xgb_cells_dir is not None else out_dir / "cells"
    if xgb_cells_dir is None:
        run_prior_correction_cells(
            cells_dir,
            sizes=sizes,
            data_dir=data_dir,
            split_dir=split_dir,
            seed=seed,
            estimator_factory=estimator_factory,
        )

    tabpfn_states = evaluate_tabpfn_prior_states(Path(tabpfn_run_dir), sizes=sizes)
    xgb_rows = evaluate_xgboost_prior_rows(cells_dir, sizes=sizes)
    matrix = build_prior_correction_matrix(tabpfn_states, xgb_rows, sizes=sizes)

    tabpfn_states.to_csv(out_dir / TABPFN_PRIOR_CSV, index=False)
    matrix.to_csv(out_dir / f"{PRIOR_MATRIX_STEM}.csv", index=False)
    logger.info("Prior-correction analysis written to %s (%d matrix rows)", out_dir, len(matrix))
    return tabpfn_states, matrix
