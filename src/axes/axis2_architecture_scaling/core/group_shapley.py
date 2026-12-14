"""Exact group Shapley values of four feature groups for axis 2."""

from __future__ import annotations

from collections.abc import Callable, Collection, Mapping, Sequence
from itertools import combinations
from math import factorial
from pathlib import Path
from time import perf_counter
from typing import Any

import joblib
import numpy as np
import pandas as pd
from numpy.typing import NDArray
from sklearn.metrics import balanced_accuracy_score

from axes.axis2_architecture_scaling.core.cell_layout import PROBAS_FILE, cell_out_dir, load_test_meta_rows
from axes.axis2_architecture_scaling.core.hybrid_cell import HYBRID_BASE_LEARNER_ARTIFACT_TEMPLATE
from axes.axis2_architecture_scaling.core.tabpfn_subsets import (
    POINT_COLUMN,
    TABPFN_MODEL,
    default_estimator_factory,
    load_tabpfn_subset_data,
)
from lib import paths
from lib.constants import RANDOM_STATE
from lib.logging_setup import get_logger
from lib.splits.axis2.subsample_creation import TRAIN_SIZES, axis2_output_dir
from lib.splits.split_bundle import frozen_split_dir
from models.hybrid_ensemble.estimator import DEFAULT_TIE_BREAK_NAME
from models.hybrid_ensemble.voting import hard_vote

logger = get_logger(__name__)

GROUP_PROCESS = "process"
GROUP_SHEET = "sheet"
GROUP_POINT = "point"
GROUP_TIME_SERIES = "time_series"
GROUPS = (GROUP_PROCESS, GROUP_SHEET, GROUP_POINT, GROUP_TIME_SERIES)
# expected Balanced Accuracy of a label-independent prediction over four classes
EMPTY_COALITION_VALUE = 0.25

# name parts of the metadata columns that describe sheets, material, strength and coating
SHEET_PATTERNS = (
    "thickness",
    "sheet_count",
    "material_type",
    "tensile_strength",
    "yield_strength",
    "yield_ratio",
    "coat",
)
# measured by the weld controller, not taken from the part data, so process despite the name
MEASURED_THICKNESS_COLUMNS = ("sheet_thickness", "sheet_thickness_after_force")

HYBRID_MODEL = "hybrid"
GROUP_SHAPLEY_MODELS = (TABPFN_MODEL, HYBRID_MODEL)
# stacking order of the hybrid votes, as in the hybrid cell
HYBRID_BASE_LEARNERS = ("hydra", "quant", "xgboost_meta")
METADATA_BASE_LEARNER = "xgboost_meta"

GROUP_SHAPLEY_SUBDIR = "group_shapley"
COALITIONS_STEM = "a2_group_shapley_coalitions"
CONTRIBUTIONS_STEM = "a2_group_shapley"
MODEL_COLUMN = "model"
SIZE_COLUMN = "train_size"
VALUE_COLUMN = "balanced_accuracy"
FULL_VALUE_COLUMN = "balanced_accuracy_all"


def column_group(column: str, catch22_columns: Collection[str]) -> str:
    """Return the feature group of one TabPFN or metadata column.

    Parameters
    ----------
    column : str
        Feature column name.
    catch22_columns : collection of str
        Exact catch22 column names. Name matching alone would misread metadata columns with a channel prefix.

    Returns
    -------
    {"process", "sheet", "point", "time_series"}
        Group of the column. Metadata outside the point and sheet groups count as process.
    """
    if column in catch22_columns:
        return GROUP_TIME_SERIES
    if column == POINT_COLUMN:
        return GROUP_POINT
    if column not in MEASURED_THICKNESS_COLUMNS and any(pattern in column for pattern in SHEET_PATTERNS):
        return GROUP_SHEET
    return GROUP_PROCESS


def all_coalitions() -> list[frozenset[str]]:
    """Return all subsets of ``GROUPS``, ordered by size, then by group order."""
    return [frozenset(members) for size in range(len(GROUPS) + 1) for members in combinations(GROUPS, size)]


def shapley_values(values: Mapping[frozenset[str], float]) -> dict[str, float]:
    """Return the exact Shapley value of each group.

    Parameters
    ----------
    values : mapping of frozenset of str to float
        Value of every coalition of ``GROUPS``, the empty one included.

    Returns
    -------
    dict of str to float
        Shapley value per group. The values sum to ``values[all] - values[empty]``.

    Notes
    -----
    Each marginal gain ``v(S + i) - v(S)`` is weighted by ``|S|! (n - |S| - 1)! / n!``.
    """
    n_groups = len(GROUPS)
    contributions: dict[str, float] = {}
    for group in GROUPS:
        total = 0.0
        for coalition in all_coalitions():
            if group in coalition:
                continue
            weight = factorial(len(coalition)) * factorial(n_groups - len(coalition) - 1) / factorial(n_groups)
            total += weight * (values[coalition | {group}] - values[coalition])
        contributions[group] = total
    return contributions


def coalition_rows(model: str, train_size: int, values: Mapping[frozenset[str], float]) -> list[dict[str, object]]:
    """Return one table row per coalition, with a 0/1 membership column per group."""
    return [
        {
            MODEL_COLUMN: model,
            SIZE_COLUMN: int(train_size),
            **{group: int(group in coalition) for group in GROUPS},
            VALUE_COLUMN: float(values[coalition]),
        }
        for coalition in all_coalitions()
    ]


def contribution_table(coalitions: pd.DataFrame) -> pd.DataFrame:
    """Return the Shapley value of each group per model and training size.

    Parameters
    ----------
    coalitions : DataFrame
        Columns ``model, train_size``, one 0/1 column per group in ``GROUPS`` and
        ``balanced_accuracy``, with all 16 coalitions per model and training size.

    Returns
    -------
    DataFrame
        Columns ``model, train_size``, one Shapley value column per group and
        ``balanced_accuracy_all``, the value of the coalition of all groups.
    """
    rows: list[dict[str, object]] = []
    for (model, train_size), frame in coalitions.groupby([MODEL_COLUMN, SIZE_COLUMN], sort=False):
        values = {
            frozenset(group for group in GROUPS if row[group]): float(row[VALUE_COLUMN]) for _, row in frame.iterrows()
        }
        rows.append(
            {
                MODEL_COLUMN: model,
                SIZE_COLUMN: int(train_size),
                **shapley_values(values),
                FULL_VALUE_COLUMN: values[frozenset(GROUPS)],
            }
        )
    return pd.DataFrame(rows, columns=[MODEL_COLUMN, SIZE_COLUMN, *GROUPS, FULL_VALUE_COLUMN])


Game = Callable[[frozenset[str]], float]


def evaluate_coalitions(game: Game) -> dict[frozenset[str], float]:
    """Return the value of every coalition, the empty one fixed at ``EMPTY_COALITION_VALUE``."""
    values: dict[frozenset[str], float] = {}
    for coalition in all_coalitions():
        values[coalition] = EMPTY_COALITION_VALUE if not coalition else float(game(coalition))
    return values


def tabpfn_game(
    X_train: pd.DataFrame,
    y_train: NDArray[Any],
    X_test: pd.DataFrame,
    y_test: NDArray[Any],
    catch22_columns: Collection[str],
    build_estimator: Callable[[], Any],
) -> Game:
    """Return the game that refits TabPFN on the columns of each coalition.

    Parameters
    ----------
    X_train, X_test : DataFrame
        Numeric TabPFN features with matching columns.
    y_train, y_test : ndarray of shape (n_cases,)
        Encoded class labels.
    catch22_columns : collection of str
        Exact catch22 column names, the time series group.
    build_estimator : callable
        Returns an unfitted estimator, called once per coalition.

    Returns
    -------
    callable
        Maps a non-empty coalition to the test Balanced Accuracy of the refit.
    """

    def game(coalition: frozenset[str]) -> float:
        columns = [column for column in X_train.columns if column_group(column, catch22_columns) in coalition]
        started = perf_counter()
        estimator = build_estimator().fit(X_train[columns], y_train)
        value = float(balanced_accuracy_score(y_test, estimator.predict(X_test[columns])))
        logger.info(
            "%s (%d cols): balanced_accuracy=%.4f (%.1fs)",
            sorted(coalition),
            len(columns),
            value,
            perf_counter() - started,
        )
        return value

    return game


def group_permutations(n_cases: int, seed: int) -> dict[str, NDArray[Any]]:
    """Return one fixed row permutation per group, drawn in ``GROUPS`` order."""
    rng = np.random.default_rng(seed)
    return {group: rng.permutation(n_cases) for group in GROUPS}


def hybrid_coalition_votes(
    coalition: frozenset[str],
    hydra_votes: NDArray[Any],
    quant_votes: NDArray[Any],
    predict_metadata: Callable[[pd.DataFrame], NDArray[Any]],
    metadata: pd.DataFrame,
    permutations: Mapping[str, NDArray[Any]],
) -> NDArray[Any]:
    """Return the base learner votes with the groups outside ``coalition`` permuted.

    Parameters
    ----------
    coalition : frozenset of str
        Groups kept in place.
    hydra_votes, quant_votes : ndarray of shape (n_cases,)
        Stored test predictions of the channel learners.
    predict_metadata : callable
        Predicts labels from a metadata frame with the fitted XGBoost learner.
    metadata : DataFrame of shape (n_cases, n_columns)
        Test metadata columns of the XGBoost learner.
    permutations : mapping of str to ndarray of shape (n_cases,)
        Row permutation per group from :func:`group_permutations`.

    Returns
    -------
    ndarray of shape (3, n_cases)
        Votes of Hydra, QUANT and XGBoost, in ``HYBRID_BASE_LEARNERS`` order.
    """
    # time series reach only Hydra and QUANT, so their stored votes move together
    series_rows = slice(None) if GROUP_TIME_SERIES in coalition else permutations[GROUP_TIME_SERIES]
    permuted = metadata.copy()
    for group in GROUPS:
        if group in coalition or group == GROUP_TIME_SERIES:
            continue
        # metadata holds no catch22 columns
        columns = [column for column in metadata.columns if column_group(column, ()) == group]
        # one permutation per group keeps the columns of a row together
        # set_axis keeps the column dtypes, unlike assigning a plain array
        permuted[columns] = metadata[columns].iloc[permutations[group]].set_axis(metadata.index)
    votes = {
        "hydra": np.asarray(hydra_votes)[series_rows],
        "quant": np.asarray(quant_votes)[series_rows],
        "xgboost_meta": np.asarray(predict_metadata(permuted)),
    }
    return np.vstack([votes[name] for name in HYBRID_BASE_LEARNERS])


def hybrid_game(
    hydra_votes: NDArray[Any],
    quant_votes: NDArray[Any],
    predict_metadata: Callable[[pd.DataFrame], NDArray[Any]],
    metadata: pd.DataFrame,
    y_test: NDArray[Any],
    seed: int,
) -> Game:
    """Return the game that permutes the omitted groups for the fitted hybrid ensemble.

    Parameters
    ----------
    hydra_votes, quant_votes : ndarray of shape (n_cases,)
        Stored test predictions of the channel learners.
    predict_metadata : callable
        Predicts labels from a metadata frame with the fitted XGBoost learner, without refitting.
    metadata : DataFrame of shape (n_cases, n_columns)
        Test metadata columns of the XGBoost learner.
    y_test : ndarray of shape (n_cases,)
        Encoded test labels.
    seed : int
        Seed of the group permutations, shared by all coalitions.

    Returns
    -------
    callable
        Maps a non-empty coalition to the Balanced Accuracy of the hard vote.
    """
    permutations = group_permutations(len(y_test), seed)
    tie_break_index = HYBRID_BASE_LEARNERS.index(DEFAULT_TIE_BREAK_NAME)

    def game(coalition: frozenset[str]) -> float:
        votes = hybrid_coalition_votes(coalition, hydra_votes, quant_votes, predict_metadata, metadata, permutations)
        value = float(balanced_accuracy_score(y_test, hard_vote(votes, tie_break_index)))
        logger.info("%s: balanced_accuracy=%.4f", sorted(coalition), value)
        return value

    return game


def load_tabpfn_game(run_dir: Path, data_dir: Path, split_dir: Path, train_size: int, seed: int) -> Game:
    """Return the TabPFN game on the saved context of an axis 2 run."""
    X_train, y_train, X_test, y_test, catch22_names = load_tabpfn_subset_data(
        train_size, data_dir, split_dir, tabpfn_run_dir=run_dir
    )
    return tabpfn_game(
        X_train, y_train, X_test, y_test, catch22_names, lambda: default_estimator_factory(seed, train_size)
    )


def load_hybrid_game(run_dir: Path, split_dir: Path, train_size: int, seed: int) -> Game:
    """Return the hybrid game on the stored votes and XGBoost learner of an axis 2 run."""
    cell_dir = cell_out_dir(run_dir, HYBRID_MODEL, train_size)
    with np.load(cell_dir / PROBAS_FILE) as data:
        hydra_votes = np.asarray(data["base_learner_pred_hydra"])
        quant_votes = np.asarray(data["base_learner_pred_quant"])
        y_test = np.asarray(data["y_test"])
    metadata_learner = joblib.load(cell_dir / HYBRID_BASE_LEARNER_ARTIFACT_TEMPLATE.format(name=METADATA_BASE_LEARNER))
    # the learner reads only its metadata columns, so no channel columns are needed
    metadata = load_test_meta_rows(split_dir)[metadata_learner.fit_state_["metadata_cols"]]
    return hybrid_game(hydra_votes, quant_votes, metadata_learner.predict, metadata, y_test, seed)


def default_group_shapley_dir() -> Path:
    """Return the default output directory of the group Shapley tables."""
    return paths.results_dir() / "axes" / "axis2" / GROUP_SHAPLEY_SUBDIR


def run_group_shapley(
    run_dir: Path,
    out_dir: Path,
    models: Sequence[str] = GROUP_SHAPLEY_MODELS,
    sizes: Sequence[int] = TRAIN_SIZES,
    data_dir: Path | None = None,
    split_dir: Path | None = None,
    seed: int = RANDOM_STATE,
) -> pd.DataFrame:
    """Evaluate all coalitions per model and size and write both tables.

    Parameters
    ----------
    run_dir : Path
        Axis 2 run folder with the ``tabpfn_icl`` contexts and the hybrid cells.
    out_dir : Path
        Destination folder for the coalition and contribution CSVs.
    models : sequence of {"tabpfn_icl", "hybrid"}, default=GROUP_SHAPLEY_MODELS
        Models to evaluate.
    sizes : sequence of int, default=TRAIN_SIZES
        Training sizes to evaluate.
    data_dir, split_dir : Path or None, default=None
        Axis 2 subsample root and frozen split bundle. None resolves the defaults from ``paths``.
    seed : int, default=RANDOM_STATE
        Seed of the TabPFN refits and the hybrid permutations.

    Returns
    -------
    DataFrame
        Contribution table with one row per model and size.
    """
    resolved_data_dir = axis2_output_dir() if data_dir is None else Path(data_dir)
    resolved_split_dir = frozen_split_dir() if split_dir is None else Path(split_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, object]] = []
    for model in models:
        for size in sizes:
            logger.info("group Shapley %s n=%d", model, size)
            if model == TABPFN_MODEL:
                game = load_tabpfn_game(run_dir, resolved_data_dir, resolved_split_dir, int(size), seed)
            else:
                game = load_hybrid_game(run_dir, resolved_split_dir, int(size), seed)
            rows.extend(coalition_rows(model, int(size), evaluate_coalitions(game)))

    coalitions = pd.DataFrame(rows, columns=[MODEL_COLUMN, SIZE_COLUMN, *GROUPS, VALUE_COLUMN])
    contributions = contribution_table(coalitions)
    coalitions.to_csv(out_dir / f"{COALITIONS_STEM}.csv", index=False)
    contributions.to_csv(out_dir / f"{CONTRIBUTIONS_STEM}.csv", index=False)
    logger.info("group Shapley tables written to %s", out_dir)
    return contributions
