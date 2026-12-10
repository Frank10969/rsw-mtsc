"""TabPFN feature-subset selection and refit evaluation for axis 2."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from sklearn.metrics import balanced_accuracy_score

from axes.axis2_architecture_scaling.core.cell_layout import (
    PROBAS_FILE,
    cell_out_dir,
    load_frozen_test,
    load_test_meta_rows,
    load_train_meta_rows,
)
from lib import paths
from lib.columns import CHANNEL_COLUMNS
from lib.constants import RANDOM_STATE
from lib.feature_extraction import extract_catch22, get_catch22_feature_names, load_feature_cache
from lib.io import load_npz_members
from lib.logging_setup import get_logger
from lib.splits.axis2.subsample_creation import (
    TRAIN_SIZES,
    axis2_output_dir,
    load_axis2_subsample,
    subsample_npz_path,
)
from lib.splits.split_bundle import SPLIT_TEST_FILE, frozen_split_dir
from models.tabpfn.features import (
    CatchExtractor,
    catch22_test_cache_path,
    catch22_train_cache_path,
    category_levels,
    combine_features,
    get_or_extract_catch22,
    to_tabpfn_numeric,
)
from models.tabpfn.models import TABPFN_ICL_ARTIFACT_FILE, build_tabpfn_icl_classifier

logger = get_logger(__name__)

TABPFN_MODEL = "tabpfn_icl"
SUBSET_METADATA_ONLY = "metadata_only"
SUBSET_CATCH22_ONLY = "catch22_only"
SUBSET_ALL = "all"
SUBSET_POINT_ONLY = "point_only"
SUBSET_WITHOUT_POINT = "without_point"
TABPFN_SUBSETS = (
    SUBSET_METADATA_ONLY,
    SUBSET_CATCH22_ONLY,
    SUBSET_ALL,
    SUBSET_POINT_ONLY,
    SUBSET_WITHOUT_POINT,
)
MAIN_FIGURE_SUBSETS = (SUBSET_METADATA_ONLY, SUBSET_CATCH22_ONLY, SUBSET_ALL)
POINT_COLUMN = "point"

SUBSETS_STEM = "a2_tabpfn_feature_subsets"
SUBSETS_SUBDIR = "tabpfn_subsets"
SUBSET_COLUMNS = ("train_size", "subset", "balanced_accuracy")

SubsetEstimatorFactory = Callable[[int, int], Any]


def default_tabpfn_subsets_dir() -> Path:
    """Return the default output directory for TabPFN subset refits."""
    return paths.results_dir() / "axes" / "axis2" / SUBSETS_SUBDIR


def select_subset_columns(
    columns: Sequence[str],
    subset: str,
    catch22_columns: Sequence[str] | None = None,
    point_column: str = POINT_COLUMN,
) -> list[str]:
    """Select feature columns for one of the five TabPFN feature subsets.

    Parameters
    ----------
    columns : sequence of str
        Ordered feature column names.
    subset : {"metadata_only", "catch22_only", "all", "point_only", "without_point"}
        Target feature subset.
    catch22_columns : sequence of str, default=None
        Explicit catch22 column names. None uses ``get_catch22_feature_names(CHANNEL_COLUMNS)``.
    point_column : str, default=POINT_COLUMN
        Name of the weld-point identifier column.

    Returns
    -------
    list of str
        Selected columns in original order.
    """
    if subset not in TABPFN_SUBSETS:
        raise ValueError(f"unknown subset {subset!r}: expected one of {TABPFN_SUBSETS}")
    ordered = list(columns)
    # names, not positions, tell catch22 features from metadata
    catch22_set = set(get_catch22_feature_names(CHANNEL_COLUMNS) if catch22_columns is None else catch22_columns)
    if subset == SUBSET_METADATA_ONLY:
        selected = [col for col in ordered if col not in catch22_set]
    elif subset == SUBSET_CATCH22_ONLY:
        selected = [col for col in ordered if col in catch22_set]
    elif subset == SUBSET_ALL:
        selected = ordered
    elif subset == SUBSET_POINT_ONLY:
        selected = [col for col in ordered if col == point_column]
    else:
        # without_point, the only subset left after the check above
        selected = [col for col in ordered if col != point_column]
    if not selected:
        raise ValueError(f"subset {subset!r} matched no columns")
    return selected


def default_estimator_factory(seed: int, train_size: int) -> Any:
    """Build an unfitted class-balanced TabPFN ICL classifier."""
    del train_size
    return build_tabpfn_icl_classifier(seed=seed)


def evaluate_tabpfn_subsets(
    X_train: pd.DataFrame,
    y_train: NDArray[Any],
    X_test: pd.DataFrame,
    y_test: NDArray[Any],
    train_size: int,
    subsets: Sequence[str] = TABPFN_SUBSETS,
    seed: int = RANDOM_STATE,
    estimator_factory: SubsetEstimatorFactory | None = None,
    catch22_columns: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Refit and evaluate TabPFN on each requested feature subset.

    Parameters
    ----------
    X_train, X_test : DataFrame
        Numeric feature frames with matching columns.
    y_train, y_test : ndarray of shape (n_samples,)
        Encoded class labels.
    train_size : int
        Training subsample size recorded in the output rows.
    subsets : sequence of str, default=TABPFN_SUBSETS
        Feature subsets to evaluate.
    seed : int, default=RANDOM_STATE
        Random seed forwarded to ``estimator_factory``.
    estimator_factory : callable or None, default=None
        Callable ``(seed, train_size) -> estimator``. None uses ``build_tabpfn_icl_classifier``.
    catch22_columns : sequence of str or None, default=None
        Explicit catch22 column names passed to :func:`select_subset_columns`.

    Returns
    -------
    DataFrame
        Columns ``train_size, subset, balanced_accuracy``.
    """
    if list(X_test.columns) != list(X_train.columns):
        raise ValueError("train and test feature columns differ")
    factory = default_estimator_factory if estimator_factory is None else estimator_factory
    rows: list[dict[str, Any]] = []
    for subset in subsets:
        cols = select_subset_columns(list(X_train.columns), subset, catch22_columns=catch22_columns)
        started = perf_counter()
        estimator = factory(seed, int(train_size))
        estimator.fit(X_train[cols], y_train)
        predictions = estimator.predict(X_test[cols])
        score = float(balanced_accuracy_score(y_test, predictions))
        logger.info(
            "n=%d subset=%s (%d cols): balanced_accuracy=%.4f (%.1fs)",
            train_size,
            subset,
            len(cols),
            score,
            perf_counter() - started,
        )
        rows.append({"train_size": int(train_size), "subset": subset, "balanced_accuracy": score})
    return pd.DataFrame(rows, columns=list(SUBSET_COLUMNS))


def load_local_indices(data_dir: Path, train_size: int) -> NDArray[Any]:
    """Read ``local_indices`` from the axis 2 subsample without loading curves."""
    path = subsample_npz_path(train_size, data_dir)
    if not path.exists():
        raise FileNotFoundError(f"axis 2 subsample missing at {path}")
    with np.load(path) as data:
        return np.asarray(data["local_indices"])


def load_test_catch22_or_extract(
    data_dir: Path,
    split_dir: Path,
    n_test_rows: int,
    extractor: CatchExtractor = extract_catch22,
) -> tuple[NDArray[Any], list[str]]:
    """Return cached test catch22 features or extract them from the frozen split.

    Parameters
    ----------
    data_dir : Path
        Axis 2 subsample directory holding the catch22 cache.
    split_dir : Path
        Frozen split bundle directory containing ``split_test.npz``.
    n_test_rows : int
        Expected row count used to validate an existing cache.
    extractor : callable, default=extract_catch22
        Feature extractor invoked when the cache is absent or row-mismatched.

    Returns
    -------
    features : ndarray of shape (n_test_rows, n_catch22)
        Extracted or cached catch22 feature matrix.
    names : list of str
        Ordered catch22 feature column names.
    """
    cache_path = catch22_test_cache_path(data_dir)
    if cache_path.exists():
        features, names, _ = load_feature_cache(cache_path)
        if len(features) == n_test_rows:
            return features, names
    X_test, _, _ = load_frozen_test(split_dir)
    return get_or_extract_catch22(X_test, cache_path, CHANNEL_COLUMNS, "Catch22 test", extractor)


def load_test_labels(run_dir: Path | None, split_dir: Path, train_size: int) -> NDArray[Any]:
    """Read ``y_test`` from ``probas.npz`` or fall back to the frozen split."""
    if run_dir is not None:
        probas_path = cell_out_dir(run_dir, TABPFN_MODEL, train_size) / PROBAS_FILE
        if probas_path.exists():
            with np.load(probas_path) as data:
                if "y_test" in data:
                    return np.asarray(data["y_test"])
    (y_test,) = load_npz_members(split_dir / SPLIT_TEST_FILE, "y")
    return y_test


def load_saved_train_features(
    context_path: Path, train_size: int, data_dir: Path, split_dir: Path
) -> tuple[pd.DataFrame, NDArray[Any], dict[str, list[Any]]]:
    """Load numeric training features, labels and category levels of a saved run."""
    with np.load(context_path, allow_pickle=True) as data:  # columns are stored as object array
        X_train = pd.DataFrame(data["X"], columns=[str(col) for col in data["columns"]])
        y_train = np.asarray(data["y"])
    meta_train = load_train_meta_rows(split_dir, load_local_indices(data_dir, train_size))
    # Only metadata columns are categorical, so the levels need no catch22 features.
    levels = category_levels(combine_features(np.zeros((len(meta_train), 0)), [], meta_train))
    return X_train, y_train, levels


def extract_train_features(
    train_size: int, data_dir: Path, split_dir: Path, extractor: CatchExtractor
) -> tuple[pd.DataFrame, NDArray[Any], dict[str, list[Any]], list[str]]:
    """Build numeric training features, labels, category levels and catch22 names."""
    X_raw, y_train, _, local_indices = load_axis2_subsample(train_size, output_dir=data_dir)
    catch22, catch22_names = get_or_extract_catch22(
        X_raw, catch22_train_cache_path(data_dir, train_size), CHANNEL_COLUMNS, "Catch22 train", extractor
    )
    train_frame = combine_features(catch22, catch22_names, load_train_meta_rows(split_dir, local_indices))
    # levels from train side only
    # test side is encoded with them
    levels = category_levels(train_frame)
    return to_tabpfn_numeric(train_frame, levels), y_train, levels, catch22_names


def load_tabpfn_subset_data(
    train_size: int,
    data_dir: Path,
    split_dir: Path,
    tabpfn_run_dir: Path | None = None,
    extractor: CatchExtractor = extract_catch22,
) -> tuple[pd.DataFrame, NDArray[Any], pd.DataFrame, NDArray[Any], list[str]]:
    """Load or build numeric TabPFN train and test features for ``train_size``.

    Parameters
    ----------
    train_size : int
        Target training subsample size.
    data_dir : Path
        Axis 2 subsample and catch22 cache directory.
    split_dir : Path
        Frozen split bundle directory.
    tabpfn_run_dir : Path or None, default=None
        Optional Axis 2 run folder with persisted ``tabpfn_icl`` context arrays.
    extractor : callable, default=extract_catch22
        Catch22 extractor used when caches are absent.

    Returns
    -------
    X_train : DataFrame of shape (train_size, n_features)
        Numeric TabPFN training features.
    y_train : ndarray of shape (train_size,)
        Encoded training labels.
    X_test : DataFrame of shape (n_test, n_features)
        Numeric TabPFN test features matching ``X_train.columns``.
    y_test : ndarray of shape (n_test,)
        Encoded test labels.
    catch22_names : list of str
        Ordered catch22 feature column names.
    """
    context_path = (
        cell_out_dir(tabpfn_run_dir, TABPFN_MODEL, train_size) / TABPFN_ICL_ARTIFACT_FILE
        if tabpfn_run_dir is not None
        else None
    )
    meta_test = load_test_meta_rows(split_dir)
    y_test = load_test_labels(tabpfn_run_dir, split_dir, train_size)
    catch22_test, catch22_names = load_test_catch22_or_extract(data_dir, split_dir, len(meta_test), extractor)

    # saved artifact keeps the catch22 names of the test cache
    # the column check below guards them
    if context_path is not None and context_path.exists():
        X_train_num, y_train, levels = load_saved_train_features(context_path, train_size, data_dir, split_dir)
    else:
        X_train_num, y_train, levels, catch22_names = extract_train_features(
            train_size, data_dir, split_dir, extractor
        )

    X_test_num = to_tabpfn_numeric(combine_features(catch22_test, catch22_names, meta_test), levels)
    # column mismatch would shift features between train and test
    if list(X_test_num.columns) != list(X_train_num.columns):
        raise ValueError(
            f"rebuilt test columns ({len(X_test_num.columns)}) differ from training columns "
            f"({len(X_train_num.columns)}) at n={train_size}"
        )
    return X_train_num, y_train, X_test_num, y_test, catch22_names


def run_tabpfn_subsets_analysis(
    out_dir: Path,
    sizes: Sequence[int] = TRAIN_SIZES,
    subsets: Sequence[str] = TABPFN_SUBSETS,
    tabpfn_run_dir: Path | None = None,
    data_dir: Path | None = None,
    split_dir: Path | None = None,
    seed: int = RANDOM_STATE,
    estimator_factory: SubsetEstimatorFactory | None = None,
    extractor: CatchExtractor = extract_catch22,
) -> pd.DataFrame:
    """Refit TabPFN across ``sizes`` and ``subsets`` and write the CSV table.

    Parameters
    ----------
    out_dir : Path
        Destination folder for ``a2_tabpfn_feature_subsets.csv``.
    sizes : sequence of int, default=TRAIN_SIZES
        Training sizes to evaluate.
    subsets : sequence of str, default=TABPFN_SUBSETS
        Five TabPFN feature subsets to evaluate.
    tabpfn_run_dir : Path or None, default=None
        Optional Axis 2 run folder with persisted ``tabpfn_icl`` contexts.
    data_dir, split_dir : Path or None, default=None
        Axis 2 subsample root and frozen split bundle. None resolves defaults from ``paths``.
    seed : int, default=RANDOM_STATE
        Random seed forwarded to the classifier builder.
    estimator_factory : callable or None, default=None
        Optional ``(seed, train_size) -> estimator`` builder.
    extractor : callable, default=extract_catch22
        catch22 extractor used when caches are absent.

    Returns
    -------
    DataFrame
        Concatenated subset results with columns ``train_size, subset, balanced_accuracy``.
    """
    resolved_data_dir = axis2_output_dir() if data_dir is None else Path(data_dir)
    resolved_split_dir = frozen_split_dir() if split_dir is None else Path(split_dir)
    resolved_out_dir = Path(out_dir)
    resolved_out_dir.mkdir(parents=True, exist_ok=True)

    tables: list[pd.DataFrame] = []
    for size in sizes:
        X_train, y_train, X_test, y_test, catch22_names = load_tabpfn_subset_data(
            int(size),
            resolved_data_dir,
            resolved_split_dir,
            tabpfn_run_dir=tabpfn_run_dir,
            extractor=extractor,
        )
        tables.append(
            evaluate_tabpfn_subsets(
                X_train,
                y_train,
                X_test,
                y_test,
                train_size=int(size),
                subsets=subsets,
                seed=seed,
                estimator_factory=estimator_factory,
                catch22_columns=catch22_names,
            )
        )
    combined = pd.concat(tables, ignore_index=True) if tables else pd.DataFrame(columns=list(SUBSET_COLUMNS))
    combined.to_csv(resolved_out_dir / f"{SUBSETS_STEM}.csv", index=False)
    logger.info("TabPFN subset refit results written to %s (%d rows)", resolved_out_dir, len(combined))
    return combined
