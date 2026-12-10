"""Loading, filtering and label harmonization of the factory datasets."""

from collections.abc import Callable

import numpy as np
import pandas as pd

from lib import paths
from lib.columns import FACTORY_COLUMN
from lib.logging_setup import get_logger
from lib.splits.config import CONFIG
from lib.splits.parquet_loader import load_parquet_data
from lib.splits.sample_identity import RAW_MATERIAL_COLS

logger = get_logger(__name__)

DEFECT_GROUP_COL = "defect_group"
DEFECT_CLASS_COL = "defect_class"

FINAL_DEFECT_GROUPS = {"OK", "Burnt Spot", "Critical Error", "Surface Defect"}

DEFECT_GROUP_MAP = {
    "Open/Loose/Small Nugget": "Critical Error",
    "No/Adhesive Bond": "Critical Error",
}
FACTORY_B_GROUP_MAP = DEFECT_GROUP_MAP
FACTORY_B_EXCLUDE_GROUPS: set[str] = set()

FACTORY_A_GROUP_MAP = DEFECT_GROUP_MAP
FACTORY_A_EXCLUDE_GROUPS = {"Location/Offset", "Not Evaluable"}

DEFECT_CLASS_CONSOLIDATION = {
    "Burn-through": "Burnt Spot",
    "Surface Melting": "Deep Electrode Indentation",
}

TIMESERIES_PADDING = {
    "resistance": {"pre": 100, "post": 150},
}

POINT_COLUMN = "point"
CRITICAL_ERROR_LABEL = "Critical Error"

STEEL_MATERIAL_TYPE_COLS = RAW_MATERIAL_COLS

REDUCED_PARQUET_FILTERS: list[tuple] = [("preimpulse", "==", False)]


class SplitCreationError(RuntimeError):
    """Raised when input data break an assumption of split creation."""

    ...


def pad_timeseries(df: pd.DataFrame) -> pd.DataFrame:
    """Zero-pad the signal columns in ``TIMESERIES_PADDING`` in place.

    Returns the modified ``df``.
    """
    for column, sides in TIMESERIES_PADDING.items():
        if column not in df.columns:
            logger.warning("Padding skipped: column '%s' not present", column)
            continue
        pre = sides["pre"]
        post = sides["post"]
        if pre == 0 and post == 0:
            logger.info("Padded '%s' with 0 zeros (no-op). Length unchanged.", column)
            continue
        arr = np.stack([np.asarray(row, dtype=np.float32) for row in df[column].values])
        padded = np.pad(arr, ((0, 0), (pre, post)))
        df[column] = list(padded)
        logger.info("Padded '%s' with pre=%d post=%d zeros. New length: %d", column, pre, post, padded.shape[1])
    return df


def load_single_dataset(
    parquet_path: str,
    factory: str,
    group_map: dict[str, str],
    excluded_groups: set[str],
) -> pd.DataFrame:
    """Load one factory parquet file and apply ``apply_factory_filters``.

    ``REDUCED_PARQUET_FILTERS`` is applied while reading.

    Parameters
    ----------
    parquet_path : str
        Path to the factory parquet file.
    factory : str
        Factory code.
    group_map : dict of str to str
        Defect group merges.
    excluded_groups : set of str
        Defect groups to drop.

    Returns
    -------
    DataFrame
        Filtered factory rows with harmonized labels and ``FACTORY_COLUMN`` set.
    """
    logger.info("Loading factory %s", factory)

    df = load_parquet_data(
        parquet_path=parquet_path,
        columns=None,
        use_chunked=CONFIG.get("PARQUET_CHUNKED", True),
        chunk_size=CONFIG.get("PARQUET_CHUNK_SIZE", 100_000),
        optimize_memory=CONFIG.get("PARQUET_OPTIMIZE_MEMORY", True),
        filters=REDUCED_PARQUET_FILTERS,
        timeseries_columns=None,
        drop_na=False,
    )

    logger.info("%s raw after filters: %d samples", factory, len(df))
    return apply_factory_filters(df, factory, group_map, excluded_groups)


def harmonize_labels(frame: pd.DataFrame, group_map: dict[str, str], excluded_groups: set[str]) -> pd.DataFrame:
    """Drop excluded groups, apply ``group_map`` and merge rare defect classes.

    Casts both label columns to ``str`` on ``frame`` in place. With a non-empty
    ``excluded_groups``, filtering copies the remaining rows before
    ``group_map`` and defect-class consolidation run. With an empty
    ``excluded_groups``, those replacements also modify ``frame`` in place.
    Callers must use the returned DataFrame.
    """
    frame[DEFECT_GROUP_COL] = frame[DEFECT_GROUP_COL].astype(str)
    frame[DEFECT_CLASS_COL] = frame[DEFECT_CLASS_COL].astype(str)
    if excluded_groups:
        frame = frame[~frame[DEFECT_GROUP_COL].isin(excluded_groups)].copy()
    if group_map:
        frame[DEFECT_GROUP_COL] = frame[DEFECT_GROUP_COL].replace(group_map)
    frame[DEFECT_CLASS_COL] = frame[DEFECT_CLASS_COL].replace(DEFECT_CLASS_CONSOLIDATION)
    return frame


def keep_steel_welds(df: pd.DataFrame, factory: str) -> pd.DataFrame:
    """Keep rows where any steel material type column is positive.

    Raises SplitCreationError if no such column is present.
    """
    present_steel_cols = [column for column in STEEL_MATERIAL_TYPE_COLS if column in df.columns]
    if not present_steel_cols:
        raise SplitCreationError(
            f"{factory}: none of the steel material_type columns present: {STEEL_MATERIAL_TYPE_COLS}"
        )
    is_steel = (df[present_steel_cols].fillna(0) > 0).any(axis=1)  # NaN counts as no material
    steel = df[is_steel].copy()  # copy, so later writes leave df alone
    logger.info(
        "%s kept steel-only: removed %d non-steel (aluminium/unknown-material) rows (%d remaining)",
        factory,
        len(df) - len(steel),
        len(steel),
    )
    return steel


def drop_unlabeled_rows(df: pd.DataFrame, factory: str) -> pd.DataFrame:
    """Drop rows without defect group or defect class."""
    labeled = df.dropna(subset=[DEFECT_GROUP_COL, DEFECT_CLASS_COL])
    n_dropped = len(df) - len(labeled)
    if n_dropped > 0:
        logger.info("%s dropped %d rows with null defect_group/defect_class", factory, n_dropped)
    return labeled


def harmonize_factory_labels(
    df: pd.DataFrame, factory: str, group_map: dict[str, str], excluded_groups: set[str]
) -> pd.DataFrame:
    """Apply ``harmonize_labels`` and log what it changed."""
    rows_before = len(df)
    df = harmonize_labels(df, group_map, excluded_groups)
    if excluded_groups:
        logger.info(
            "%s excluded groups %s: removed %d samples (%d remaining)",
            factory,
            sorted(excluded_groups),
            rows_before - len(df),
            len(df),
        )
    if group_map:
        logger.info("%s applied defect_group merge map: %s", factory, group_map)
    logger.info("%s consolidated defect_class singletons: %s", factory, DEFECT_CLASS_CONSOLIDATION)
    return df


def drop_empty_columns(df: pd.DataFrame, factory: str) -> pd.DataFrame:
    """Drop columns that hold only NaN in this factory."""
    all_nan_cols = df.columns[df.isna().all()].tolist()
    if not all_nan_cols:
        return df
    logger.info("%s dropping %d all-NaN columns: %s", factory, len(all_nan_cols), all_nan_cols)
    return df.drop(columns=all_nan_cols)


def drop_incomplete_metadata(df: pd.DataFrame, factory: str) -> pd.DataFrame:
    """Drop rows with NaN in any column that is not a padded signal column."""
    # signal cells hold arrays
    # drop_incomplete_signals checks them
    meta_cols = [column for column in df.columns if column not in TIMESERIES_PADDING]
    complete = df.dropna(subset=meta_cols)
    n_dropped = len(df) - len(complete)
    if n_dropped > 0:
        logger.info("%s dropped %d rows with NaN in metadata columns", factory, n_dropped)
    return complete


def drop_incomplete_signals(df: pd.DataFrame, factory: str) -> pd.DataFrame:
    """Drop rows whose padded signal columns contain NaN."""
    for column in TIMESERIES_PADDING:
        if column not in df.columns:
            continue
        # each cell holds an array, so NaN is tested per cell
        has_nan = df[column].apply(lambda a: bool(np.isnan(np.asarray(a, dtype=float)).any()))
        n_bad = int(has_nan.sum())
        if n_bad > 0:
            df = df.loc[~has_nan].copy()
            logger.info(
                "%s dropped %d rows with NaN in timeseries column '%s' (%d remaining)",
                factory,
                n_bad,
                column,
                len(df),
            )
    return df


def apply_factory_filters(
    df: pd.DataFrame,
    factory: str,
    group_map: dict[str, str],
    excluded_groups: set[str],
    on_step: Callable[[str, pd.DataFrame], None] | None = None,
) -> pd.DataFrame:
    """Filter one factory frame to labeled steel welds with complete data.

    The steps run in this order: keep rows with a steel material type, drop rows
    without labels, harmonize labels, drop all-NaN columns, drop rows with NaN
    metadata, and drop rows whose padded signal columns contain NaN. The factory
    code is stored in ``FACTORY_COLUMN``.

    Parameters
    ----------
    df : DataFrame
        Raw rows of one factory.
    factory : str
        Factory code.
    group_map : dict of str to str
        Defect group merges.
    excluded_groups : set of str
        Defect groups to drop.
    on_step : callable, default=None
        Called as ``on_step(step_name, frame)`` after each row filter.

    Returns
    -------
    DataFrame

    Raises
    ------
    SplitCreationError
        If no steel material type column is present.
    """

    def step(name: str, frame: pd.DataFrame) -> None:
        if on_step is not None:
            on_step(name, frame)

    df = keep_steel_welds(df, factory)
    step("Non-steel welds (aluminium or unknown material)", df)

    df = drop_unlabeled_rows(df, factory)
    step("Missing label (defect_group/defect_class)", df)

    df = harmonize_factory_labels(df, factory, group_map, excluded_groups)
    step("Factory-specific defect groups", df)

    # a column that is empty in this factory would otherwise remove every row in the next step
    df = drop_empty_columns(df, factory)
    df = drop_incomplete_metadata(df, factory)
    step("Incomplete metadata", df)

    df = drop_incomplete_signals(df, factory)
    step("Incomplete signals", df)

    df[FACTORY_COLUMN] = factory

    logger.info("%s final: %d samples, %d columns", factory, len(df), df.shape[1])
    return df


def load_and_merge_datasets() -> pd.DataFrame:
    """Load both factories and concatenate them on their shared columns.

    Raises
    ------
    SplitCreationError
        If a defect group outside ``FINAL_DEFECT_GROUPS`` remains.
    """
    factory_b_path = str(paths.factory_file("B"))
    factory_a_path = str(paths.factory_file("A"))

    df_b = load_single_dataset(factory_b_path, "B", FACTORY_B_GROUP_MAP, FACTORY_B_EXCLUDE_GROUPS)
    df_a = load_single_dataset(factory_a_path, "A", FACTORY_A_GROUP_MAP, FACTORY_A_EXCLUDE_GROUPS)

    cols_b = set(df_b.columns)
    cols_a = set(df_a.columns)
    only_b = cols_b - cols_a
    only_a = cols_a - cols_b
    if only_b or only_a:
        logger.warning("Column diff before concat - only B: %s; only A: %s", only_b, only_a)
        common = sorted(cols_b & cols_a)
        df_b = df_b[common]
        df_a = df_a[common]
        logger.info("Using intersection of columns: %d columns", len(common))

    df = pd.concat([df_b, df_a], axis=0, ignore_index=True)

    actual_groups = set(df[DEFECT_GROUP_COL].unique())
    if not actual_groups.issubset(FINAL_DEFECT_GROUPS):
        unexpected = actual_groups - FINAL_DEFECT_GROUPS
        raise SplitCreationError(f"Unexpected defect_group values after merge: {unexpected}")

    logger.info("Merged dataset: %d samples, %d columns", len(df), df.shape[1])
    return df
