"""Context-scaling schedule, stratified draws and curve aggregation."""

from __future__ import annotations

import inspect
from collections.abc import Callable, Mapping, Sequence
from datetime import date
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from axes.axis3_heterogeneity.core.artifact_layout import (
    ALL_MATERIALS,
    LEVEL_ORDER,
    LEVEL_TABLE,
    POOLED_SUBDIR,
    PREDICTIONS_FILE,
    class_indices,
    metrics_record,
    tree_classes,
)
from axes.axis3_heterogeneity.core.base_features import read_metadata_frame
from axes.axis3_heterogeneity.core.evaluate import (
    assert_pooled_equals_concatenated,
    confusion_from_predictions,
    load_predictions,
    pool_confusions,
    read_sorted_predictions,
)
from axes.axis3_heterogeneity.core.training_base import (
    RESULTS_SUBDIR,
    all_bases,
    parse_training_base_id,
    run_base,
    run_dir_suffix,
)
from axes.axis3_heterogeneity.core.training_base_io import (
    DHI_ID,
    TABPFN_ESTIMATOR,
    TrainingBase,
    base_manifest_path,
    base_split_path,
    manifest_side_positions,
    sample_ids_digest,
    training_base_id,
)
from lib import paths
from lib.constants import SAMPLE_ID_COLUMN
from lib.io import METRICS_FILE, read_json
from lib.logging_setup import get_logger
from lib.splits.axis3.layout import DEFECT_GROUP_COL, FOUR_CLASSES, LEVEL_DHI, SPLITS_KIND, TRAIN_LABEL

logger = get_logger(__name__)

CONTEXT_SIZES = (50_000, 100_000, 200_000, 400_000, 800_000)
CONTEXT_SEEDS = (40, 42, 44)

MIN_ROWS_PER_CLASS = 10
SMALL_SIZE_MIN_ROWS_PER_CLASS = 5
ROUND_HALF_UP_OFFSET = 0.5

CONTEXT_SCALING_DIR_PREFIX = "context_scaling_"
CONTEXT_SCALING_OVERVIEW_FILE = "context_scaling_overview.json"
CONTEXT_SCALING_CURVE_FILE = "context_scaling_points.csv"
SEED_DIR_PREFIX = "seed"
DRAW_SCHEME = "proportional_by_defect_group_with_floor"

CONTEXT_SCALING_COLUMNS = ["level", "n_train_rows", "mean", "low", "high", "n_draws"]
RUN_BASE_POSITIONAL_ARITY = 8


class ContextDraw(NamedTuple):
    """Sample ids, class counts and floor-lifted classes of one train draw."""

    sample_ids: set[str]
    class_counts: dict[str, int]
    lifted_classes: list[str]


class ContextScalingRun(NamedTuple):
    """Configuration of one capped context-scaling size."""

    name: str
    n_train_rows: int
    training_bases: tuple[str, ...]
    seeds: tuple[int, ...]
    minimum_per_class: int


def context_run_name(n_train_rows: int) -> str:
    """Return the subfolder name for a context size."""
    return f"n{n_train_rows}"


def minimum_rows_per_class(n_train_rows: int, small_size: int = CONTEXT_SIZES[0]) -> int:
    """Return the per-class row floor for ``n_train_rows``."""
    return SMALL_SIZE_MIN_ROWS_PER_CLASS if n_train_rows == small_size else MIN_ROWS_PER_CLASS


def bases_of_level(level: str) -> list[TrainingBase]:
    """Return all training bases of ``level`` in standard order."""
    return [base for base in all_bases() if base.level == level]


def measure_smallest_train_rows(cut: str) -> dict[str, int]:
    """Return the smallest train manifest row count per level for ``cut``."""
    return {
        level: min(
            int(pq.ParquetFile(base_manifest_path(base, TRAIN_LABEL, cut)).metadata.num_rows)
            for base in bases_of_level(level)
        )
        for level in LEVEL_ORDER
    }


def levels_for_size(n_train_rows: int, smallest_train_rows: Mapping[str, int]) -> list[str]:
    """Return levels whose smallest training base has at least ``n_train_rows``."""
    return [level for level in LEVEL_ORDER if n_train_rows <= smallest_train_rows[level]]


def training_bases_for_size(n_train_rows: int, smallest_train_rows: Mapping[str, int]) -> tuple[str, ...]:
    """Return training base ids active at ``n_train_rows`` in standard order."""
    levels = set(levels_for_size(n_train_rows, smallest_train_rows))
    return tuple(training_base_id(base) for base in all_bases() if base.level in levels)


def context_scaling_runs(
    smallest_train_rows: Mapping[str, int],
    context_sizes: Sequence[int] = CONTEXT_SIZES,
    seeds: Sequence[int] = CONTEXT_SEEDS,
    small_size: int = CONTEXT_SIZES[0],
) -> list[ContextScalingRun]:
    """Build the context-scaling schedule over the requested sizes and seeds.

    Parameters
    ----------
    smallest_train_rows : mapping of str to int
        Minimum train manifest row count per heterogeneity level.
    context_sizes : sequence of int, default=CONTEXT_SIZES
        Target training row counts to schedule.
    seeds : sequence of int, default=CONTEXT_SEEDS
        Random seeds per context size.
    small_size : int, default=CONTEXT_SIZES[0]
        Context size using ``SMALL_SIZE_MIN_ROWS_PER_CLASS``.

    Returns
    -------
    list of ContextScalingRun
        Sorted schedule entries across ``context_sizes``.
    """
    seed_tuple = tuple(seeds)
    return [
        ContextScalingRun(
            name=context_run_name(n_rows),
            n_train_rows=n_rows,
            training_bases=training_bases_for_size(n_rows, smallest_train_rows),
            seeds=seed_tuple,
            minimum_per_class=minimum_rows_per_class(n_rows, small_size),
        )
        for n_rows in sorted(context_sizes)
    ]


def proportional_share(available: int, n_rows: int, total: int) -> int:
    """Return the half-up rounded proportional share of one class."""
    return int(available * n_rows / total + ROUND_HALF_UP_OFFSET)


def lifted_classes(counts: Mapping[str, int], n_rows: int, minimum_per_class: int) -> list[str]:
    """Return sorted class names raised to the floor above proportional share."""
    total = sum(counts.values())
    return sorted(
        label
        for label, available in counts.items()
        if proportional_share(available, n_rows, total) < min(minimum_per_class, available)
    )


def class_allocation(counts: Mapping[str, int], n_rows: int, minimum_per_class: int) -> dict[str, int]:
    """Allocate ``n_rows`` across classes proportionally with a per-class floor.

    Parameters
    ----------
    counts : mapping of str to int
        Available row counts per class.
    n_rows : int
        Exact total number of rows to draw.
    minimum_per_class : int
        Minimum row floor per class, capped at available rows of that class.

    Returns
    -------
    dict of str to int
        Exact row counts per class summing to ``n_rows``.
    """
    total = sum(counts.values())
    if n_rows <= 0:
        raise ValueError(f"requested {n_rows} rows; expected positive count")
    if n_rows > total:
        raise ValueError(f"requested {n_rows} rows, only {total} available")

    take: dict[str, int] = {}
    for label, available in counts.items():
        proportional = proportional_share(available, n_rows, total)
        take[label] = min(available, max(proportional, min(minimum_per_class, available)))

    largest = max(counts, key=lambda label: (counts[label], label))
    take[largest] += n_rows - sum(take.values())
    if not 0 <= take[largest] <= counts[largest]:
        raise ValueError(
            f"remainder adjustment overflows largest class {largest!r}: {take[largest]} of "
            f"{counts[largest]} available rows (n_rows={n_rows}, floor={minimum_per_class})"
        )
    return take


def stratified_positions(
    labels: np.ndarray[Any, Any], n_rows: int, seed: int, minimum_per_class: int
) -> np.ndarray[Any, Any]:
    """Return sorted row positions of a class-proportional draw with a floor.

    Parameters
    ----------
    labels : ndarray of shape (n_samples,)
        Class labels aligned with the candidate pool rows.
    n_rows : int
        Target row count.
    seed : int
        Random seed of the draw.
    minimum_per_class : int
        Minimum row floor per class.

    Returns
    -------
    ndarray of int
        Sorted selected positions.
    """
    labels = np.asarray(labels)
    values, value_counts = np.unique(labels, return_counts=True)
    counts = {str(label): int(count) for label, count in zip(values, value_counts, strict=True)}
    take = class_allocation(counts, n_rows, minimum_per_class)

    rng = np.random.default_rng(seed)
    picked = []
    for label in sorted(counts):
        positions = np.flatnonzero(labels == label)
        wanted = take[label]
        picked.append(positions if wanted == len(positions) else rng.choice(positions, size=wanted, replace=False))
    return np.sort(np.concatenate(picked))


def draw_train_ids(base: TrainingBase, cut: str, n_rows: int, seed: int, minimum_per_class: int) -> ContextDraw:
    """Draw ``n_rows`` training sample ids proportionally with a floor.

    Parameters
    ----------
    base : TrainingBase
        Training base whose train split is drawn.
    cut : str
        Thickness cut, a key of ``CUTS``.
    n_rows : int
        Exact number of training rows to draw.
    seed : int
        Random seed of the stratified draw.
    minimum_per_class : int
        Per-class minimum row floor, capped at available rows per class.

    Returns
    -------
    ContextDraw
        Selected sample ids, realized class counts, and floor-lifted classes.
    """
    path = base_split_path(base, TRAIN_LABEL, cut)
    keep = manifest_side_positions(base, TRAIN_LABEL, cut)
    meta = read_metadata_frame(path, keep, [SAMPLE_ID_COLUMN, DEFECT_GROUP_COL])

    labels = meta[DEFECT_GROUP_COL].to_numpy()
    available = {str(label): int(count) for label, count in meta[DEFECT_GROUP_COL].value_counts().items()}
    selected = stratified_positions(labels, n_rows, seed, minimum_per_class)
    drawn = meta.iloc[selected]
    class_counts = {str(label): int(count) for label, count in drawn[DEFECT_GROUP_COL].value_counts().items()}
    sample_ids = set(drawn[SAMPLE_ID_COLUMN])
    if len(sample_ids) != n_rows:
        raise ValueError(f"{training_base_id(base)}: drew {len(sample_ids)} unique sample_ids, expected {n_rows}")

    lifted = lifted_classes(available, n_rows, minimum_per_class)
    logger.info(
        "draw %s: %d of %d rows, classes=%s, lifted=%s",
        training_base_id(base),
        n_rows,
        len(meta),
        class_counts,
        lifted or "none",
    )
    return ContextDraw(sample_ids, class_counts, lifted)


def draw_all(
    bases: Sequence[TrainingBase], cut: str, n_train_rows: int, seed: int, minimum_per_class: int
) -> dict[str, ContextDraw]:
    """Draw training sample ids for every base in ``bases``."""
    return {training_base_id(base): draw_train_ids(base, cut, n_train_rows, seed, minimum_per_class) for base in bases}


def dropped_rows_by_base(draws: Mapping[str, ContextDraw], classes: Sequence[str]) -> dict[str, int]:
    """Return the drawn row count excluded by ``classes`` per training base."""
    kept = set(classes)
    return {
        base_id: sum(count for name, count in draw.class_counts.items() if name not in kept)
        for base_id, draw in draws.items()
    }


def default_context_scaling_root(
    estimator: str = TABPFN_ESTIMATOR,
    classes: Sequence[str] = tuple(FOUR_CLASSES),
) -> Path:
    """Return the dated default root folder for context-scaling runs."""
    run_dir = CONTEXT_SCALING_DIR_PREFIX + run_dir_suffix(estimator, classes) + date.today().strftime("%Y%m%d")
    return paths.results_dir() / RESULTS_SUBDIR / run_dir


def context_scaling_out_dir(root: Path, run: ContextScalingRun, seed: int) -> Path:
    """Return the output folder for one ``(run, seed)`` draw."""
    return Path(root) / run.name / f"{SEED_DIR_PREFIX}{seed}"


def build_context_scaling_overview(
    run: ContextScalingRun,
    seed: int,
    cut: str,
    classes: Sequence[str],
    draws: Mapping[str, ContextDraw],
) -> dict[str, Any]:
    """Build the JSON provenance payload for one context-scaling draw."""
    return {
        "run": run.name,
        "n_train_rows": run.n_train_rows,
        "seed": seed,
        "cut": cut,
        "classes": list(classes),
        "training_bases": list(run.training_bases),
        "splits_version": SPLITS_KIND,
        "draw_scheme": DRAW_SCHEME,
        "minimum_rows_per_class": run.minimum_per_class,
        "class_counts": {base_id: draw.class_counts for base_id, draw in draws.items()},
        "ids_digest": {base_id: sample_ids_digest(draw.sample_ids) for base_id, draw in draws.items()},
        "lifted_classes": {base_id: draw.lifted_classes for base_id, draw in draws.items() if draw.lifted_classes},
    }


def make_run_base_fn(
    ids_by_base: Mapping[str, set[str]],
    n_train_rows: int,
    classes: Sequence[str] = tuple(FOUR_CLASSES),
    dropped_rows: Mapping[str, int] | None = None,
) -> Callable[..., tuple[dict[str, Any], pd.DataFrame]]:
    """Build a ``run_base`` wrapper restricting train rows to ``ids_by_base``.

    Parameters
    ----------
    ids_by_base : mapping of str to set of str
        Allowed training sample ids keyed by ``training_base_id``.
    n_train_rows : int
        Target draw size before any class-drop exclusions.
    classes : sequence of str, default=FOUR_CLASSES
        Active classes retained during training and evaluation.
    dropped_rows : mapping of str to int or None, default=None
        Optional count of rows excluded per base by ``classes``.

    Returns
    -------
    callable
        Wrapper matching ``run_base`` with ``train_restrict_ids`` fixed.
    """

    def run_base_with_context(
        base: TrainingBase,
        cut: str,
        seed: int,
        out_dir: Path,
        driver_train_rows: int | None,
        n_jobs: int,
        fit_mode: str,
        feature_space: str,
        predict_train: bool = False,
        estimator: str = TABPFN_ESTIMATOR,
    ) -> tuple[dict[str, Any], pd.DataFrame]:
        if driver_train_rows is not None:
            raise ValueError("context scaling does not accept a separate n_train_rows override")
        base_id = training_base_id(base)
        expected_rows = n_train_rows - (dropped_rows or {}).get(base_id, 0)
        metrics, predictions = run_base(
            base,
            cut,
            seed,
            out_dir,
            n_train_rows,
            n_jobs,
            fit_mode,
            feature_space,
            train_restrict_ids=ids_by_base[base_id],
            predict_train=predict_train,
            classes=tuple(classes),
            estimator=estimator,
        )
        if metrics["n_train"] != expected_rows:
            raise ValueError(f"{base_id}: fitted {metrics['n_train']} train rows, expected {expected_rows}")
        return metrics, predictions

    return run_base_with_context


def assert_seam_signature(run_base_fn: Callable[..., Any]) -> None:
    """Verify ``run_base_fn`` accepts the positional arguments of ``run_base``."""
    sig = inspect.signature(run_base)
    if any(p.kind == p.VAR_POSITIONAL for p in sig.parameters.values()):
        n_required = RUN_BASE_POSITIONAL_ARITY
    else:
        n_required = sum(
            1
            for p in sig.parameters.values()
            if p.default is p.empty and p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)
        )
    inspect.signature(run_base_fn).bind(*(None,) * n_required)


def main_run_dhi_record(main_run_dir: Path, classes: Sequence[str] | None) -> dict[str, Any]:
    """Return the uncapped D-HI curve record from ``main_run_dir``.

    Parameters
    ----------
    main_run_dir : Path
        Uncapped main Axis 3 run folder with pooled tables or D-HI predictions.
    classes : sequence of str or None
        Active classes scored by ``balanced_accuracy``. None reads D-HI manifests.

    Returns
    -------
    dict
        Curve point record with ``level, n_train_rows, seed, balanced_accuracy``.

    Raises
    ------
    FileNotFoundError
        If both pooled level table and D-HI predictions are missing.
    ValueError
        If the pooled D-HI row or ``n_train`` in ``dhi/metrics.json`` is missing.
    """
    main_dir = Path(main_run_dir)
    level_csv = main_dir / POOLED_SUBDIR / f"{LEVEL_TABLE}.csv"
    dhi_dir = main_dir / DHI_ID
    if level_csv.exists():
        table = pd.read_csv(level_csv)
        row = table[(table["level"] == LEVEL_DHI) & (table["material_group"] == ALL_MATERIALS)]
        if row.empty:
            raise ValueError(f"{level_csv}: missing pooled {LEVEL_DHI} row")
        balanced_accuracy = float(row["balanced_accuracy"].iloc[0])
    elif (dhi_dir / PREDICTIONS_FILE).exists():
        active_classes = tuple(classes) if classes is not None else tree_classes(main_dir, [DHI_ID])
        frame = read_sorted_predictions(dhi_dir / PREDICTIONS_FILE)
        matrix = confusion_from_predictions(frame)
        balanced_accuracy = float(metrics_record(matrix, class_indices(active_classes))["balanced_accuracy"])
    else:
        raise FileNotFoundError(f"{main_dir}: missing pooled level table and {DHI_ID} predictions")

    dhi_metrics = read_json(dhi_dir / METRICS_FILE, default={}) or {}
    if "n_train" not in dhi_metrics:
        raise ValueError(f"{dhi_dir / METRICS_FILE}: missing n_train")
    removed = dhi_metrics.get("config", {}).get("rows_removed_by_class", {})
    removed_train = sum(int(entry.get(TRAIN_LABEL, 0)) for entry in removed.values())
    n_train_rows = int(dhi_metrics["n_train"]) + removed_train
    return {"level": LEVEL_DHI, "n_train_rows": n_train_rows, "seed": 0, "balanced_accuracy": balanced_accuracy}


def seed_dir_records(seed_dir: Path, classes: Sequence[str] | None) -> list[dict[str, Any]]:
    """Return one curve record per completed level of a context-scaling draw.

    A draw without overview or predictions gives no records, and a level with a missing training base is
    skipped.

    Parameters
    ----------
    seed_dir : Path
        Folder of one draw.
    classes : sequence of str or None
        Active classes scored by ``balanced_accuracy``. None reads the overview or manifests.

    Returns
    -------
    list of dict
        Records with ``level, n_train_rows, seed, balanced_accuracy``.
    """
    overview_path = seed_dir / CONTEXT_SCALING_OVERVIEW_FILE
    if not overview_path.exists():
        return []
    overview = read_json(overview_path, default=None)
    if not isinstance(overview, dict):
        raise ValueError(f"{overview_path}: unreadable context scaling overview")

    try:
        frames = load_predictions(seed_dir)
    except FileNotFoundError:
        logger.info("%s: no completed training bases, skipping", seed_dir)
        return []

    # class_counts keys stand in for a missing base list
    expected_bases = list(overview.get("training_bases") or overview.get("class_counts", {}))
    if classes is not None:
        active_classes = tuple(classes)
    else:
        # overview classes before manifests
        active_classes = tuple(overview.get("classes") or tree_classes(seed_dir, list(frames)))
    indices = class_indices(active_classes)

    records: list[dict[str, Any]] = []
    for level in LEVEL_ORDER:
        level_bases = [name for name in expected_bases if parse_training_base_id(name).level == level]
        if not level_bases:
            continue
        missing = [name for name in level_bases if name not in frames]
        # a partly pooled level would bias the score
        if missing:
            logger.warning("%s %s: missing bases %s, skipping level", seed_dir, level, missing)
            continue
        level_parts = [frames[name] for name in level_bases]
        pooled = pool_confusions([confusion_from_predictions(part) for part in level_parts])
        # summed matrices must match the concatenated predictions
        assert_pooled_equals_concatenated(level_parts, pooled, f"{seed_dir.name}/{level}")
        records.append(
            {
                "level": level,
                "n_train_rows": int(overview["n_train_rows"]),
                "seed": int(overview["seed"]),
                "balanced_accuracy": float(metrics_record(pooled, indices)["balanced_accuracy"]),
            }
        )
    return records


def aggregate_context_scaling(
    root: Path,
    main_run_dir: Path | None = None,
    classes: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Aggregate completed context-scaling draws into the exporter curve schema.

    Parameters
    ----------
    root : Path
        Context-scaling root folder containing ``<run>/seed<seed>`` subfolders.
    main_run_dir : Path, default=None
        Optional uncapped main-run folder to include as the one-draw D-HI endpoint.
    classes : sequence of str, default=None
        Active classes scored by ``balanced_accuracy``. None reads each draw's overview or manifests.

    Returns
    -------
    DataFrame
        Columns ``level, n_train_rows, mean, low, high, n_draws`` sorted by level and size.
    """
    records: list[dict[str, Any]] = []
    for seed_dir in sorted(Path(root).glob(f"*/{SEED_DIR_PREFIX}*")):
        if seed_dir.is_dir():
            records.extend(seed_dir_records(seed_dir, classes))

    if main_run_dir is not None:
        records.append(main_run_dhi_record(main_run_dir, classes))

    if not records:
        return pd.DataFrame(columns=CONTEXT_SCALING_COLUMNS)

    grouped = (
        pd.DataFrame(records)
        .groupby(["level", "n_train_rows"], sort=True)["balanced_accuracy"]
        .agg(mean="mean", low="min", high="max", n_draws="size")  # low and high span the draws, no interval
        .reset_index()
        .sort_values(["level", "n_train_rows"], ignore_index=True)
    )
    # column order of the exporter schema
    return grouped[CONTEXT_SCALING_COLUMNS]
