"""Run axis 3 context scaling over doubling sizes and aggregate the curve."""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping, Sequence
from pathlib import Path

import pandas as pd

from axes.axis3_heterogeneity.core import context_scaling as cs
from axes.axis3_heterogeneity.core.base_features import FEATURE_SPACE_CATCH22, FEATURE_SPACE_FULL, limit_blas_threads
from axes.axis3_heterogeneity.core.training_base import (
    assert_baseline_classes,
    classes_after_drop,
    parse_training_base_id,
)
from axes.axis3_heterogeneity.core.training_base_io import TABPFN_ESTIMATOR
from axes.axis3_heterogeneity.run_axis3 import TrainingBaseRecord, run_experiment
from lib.constants import BASELINE_MODELS
from lib.io import write_text_atomic
from lib.logging_setup import configure_root, get_logger
from lib.splits.axis3 import FOUR_CLASSES, GLOBAL_CUT
from models.tabpfn.models import TABPFN_ICL_FIT_MODE

logger = get_logger(__name__)

CONTEXT_SCALING_LOG_FILE = "context_scaling.log"
DEFAULT_N_JOBS = -1


def run_one(
    run: cs.ContextScalingRun,
    seed: int,
    cut: str,
    feature_space: str,
    n_jobs: int,
    root: Path,
    force: bool,
    dry_run: bool,
    classes: Sequence[str] = tuple(FOUR_CLASSES),
    estimator: str = TABPFN_ESTIMATOR,
) -> list[TrainingBaseRecord]:
    """Draw sample ids and execute one ``(context_size, seed)`` run.

    Parameters
    ----------
    run : ContextScalingRun
        Scheduled context size, active training bases, and class floor.
    seed : int
        Draw and estimator random seed.
    cut : str
        Thickness cut, a key of ``CUTS``.
    feature_space : {"full", "catch22"}
        Feature space passed to ``run_experiment``.
    n_jobs : int
        Joblib workers for catch22 extraction.
    root : Path
        Context-scaling root folder.
    force : bool
        Rerun training bases already marked ok.
    dry_run : bool
        Write draw overview JSON without fitting models.
    classes : sequence of str, default=FOUR_CLASSES
        Classes kept during training and evaluation.
    estimator : str, default=TABPFN_ESTIMATOR
        ``TABPFN_ESTIMATOR`` or one of ``BASELINE_MODELS``.

    Returns
    -------
    list of TrainingBaseRecord
        Records returned by ``run_experiment``, or empty list on ``dry_run``.
    """
    out_dir = cs.context_scaling_out_dir(root, run, seed)
    out_dir.mkdir(parents=True, exist_ok=True)

    bases = [parse_training_base_id(base_id) for base_id in run.training_bases]
    draws = cs.draw_all(bases, cut, run.n_train_rows, seed, run.minimum_per_class)
    overview = cs.build_context_scaling_overview(run, seed, cut, classes, draws)
    write_text_atomic(out_dir / cs.CONTEXT_SCALING_OVERVIEW_FILE, json.dumps(overview, indent=2))
    logger.info("draws written for %s seed=%d: %s", run.name, seed, json.dumps(overview["class_counts"]))

    if dry_run:
        logger.info("dry run: overview written to %s", out_dir / cs.CONTEXT_SCALING_OVERVIEW_FILE)
        return []

    run_base_fn = cs.make_run_base_fn(
        {base_id: draw.sample_ids for base_id, draw in draws.items()},
        run.n_train_rows,
        classes,
        cs.dropped_rows_by_base(draws, classes),
    )
    cs.assert_seam_signature(run_base_fn)
    return run_experiment(
        training_bases=list(run.training_bases),
        cut=cut,
        feature_space=feature_space,
        seed=seed,
        run_dir=out_dir,
        force=force,
        fit_mode=TABPFN_ICL_FIT_MODE,
        n_jobs=n_jobs,
        estimator=estimator,
        run_base_fn=run_base_fn,
    )


def run_context_scaling(
    run_dir: Path | None = None,
    cut: str = GLOBAL_CUT,
    feature_space: str = FEATURE_SPACE_FULL,
    context_sizes: Sequence[int] = cs.CONTEXT_SIZES,
    seeds: Sequence[int] = cs.CONTEXT_SEEDS,
    n_jobs: int = DEFAULT_N_JOBS,
    force: bool = False,
    dry_run: bool = False,
    classes: Sequence[str] = tuple(FOUR_CLASSES),
    estimator: str = TABPFN_ESTIMATOR,
    main_run_dir: Path | None = None,
    smallest_train_rows: Mapping[str, int] | None = None,
    small_size: int | None = None,
    out_csv: Path | None = None,
) -> pd.DataFrame:
    """Run all context-scaling sizes and seeds, then aggregate into curve points.

    Parameters
    ----------
    run_dir : Path, default=None
        Output root folder. None uses the dated default folder.
    cut : str, default=GLOBAL_CUT
        Thickness cut, a key of ``CUTS``.
    feature_space : {"full", "catch22"}, default="full"
        Feature space of the training bases.
    context_sizes : sequence of int, default=cs.CONTEXT_SIZES
        Context sizes to run.
    seeds : sequence of int, default=cs.CONTEXT_SEEDS
        Draw seeds per context size.
    n_jobs : int, default=DEFAULT_N_JOBS
        Joblib workers for catch22 extraction.
    force : bool, default=False
        Rerun already completed training bases.
    dry_run : bool, default=False
        Write draw overviews without fitting models.
    classes : sequence of str, default=FOUR_CLASSES
        Classes kept during training and evaluation.
    estimator : str, default=TABPFN_ESTIMATOR
        ``TABPFN_ESTIMATOR`` or one of ``BASELINE_MODELS``.
    main_run_dir : Path, default=None
        Optional uncapped main-run folder to append as the one-draw D-HI endpoint.
    smallest_train_rows : mapping of str to int, default=None
        Smallest train rows per level. None measures row counts via ``measure_smallest_train_rows(cut)``.
    small_size : int, default=None
        Context size using the smaller per-class floor. None uses ``CONTEXT_SIZES[0]``.
    out_csv : Path, default=None
        Destination CSV for aggregated curve points. None writes under ``run_dir``.

    Returns
    -------
    DataFrame
        Aggregated curve points in exporter schema ``CONTEXT_SCALING_COLUMNS``.
    """
    # Validate class compatibility, prepare root directory, and build schedule
    assert_baseline_classes(estimator, classes)
    root = cs.default_context_scaling_root(estimator, classes) if run_dir is None else Path(run_dir)
    root.mkdir(parents=True, exist_ok=True)

    runs = cs.context_scaling_runs(
        context_sizes=context_sizes,
        seeds=seeds,
        smallest_train_rows=cs.measure_smallest_train_rows(cut)
        if smallest_train_rows is None
        else smallest_train_rows,
        small_size=cs.CONTEXT_SIZES[0] if small_size is None else small_size,
    )

    # Execute or dry-run every scheduled (context_size, seed) draw
    for run in runs:
        for seed in run.seeds:
            logger.info(
                "context scaling %s: n_train_rows=%d seed=%d cut=%s feature_space=%s estimator=%s bases=%d "
                "dry_run=%s classes=%s root=%s",
                run.name,
                run.n_train_rows,
                seed,
                cut,
                feature_space,
                estimator,
                len(run.training_bases),
                dry_run,
                list(classes),
                root,
            )
            run_one(
                run=run,
                seed=seed,
                cut=cut,
                feature_space=feature_space,
                n_jobs=n_jobs,
                root=root,
                force=force,
                dry_run=dry_run,
                classes=classes,
                estimator=estimator,
            )

    # Aggregate completed draws into the exporter curve schema
    if dry_run:
        return pd.DataFrame(columns=cs.CONTEXT_SCALING_COLUMNS)

    curve = cs.aggregate_context_scaling(root, main_run_dir=main_run_dir, classes=classes)
    csv_path = root / cs.CONTEXT_SCALING_CURVE_FILE if out_csv is None else Path(out_csv)
    write_text_atomic(csv_path, curve.to_csv(index=False))
    logger.info("context scaling curve written: %s (%d rows)", csv_path, len(curve))
    return curve


def main(argv: list[str] | None = None) -> None:
    """Parse arguments and run the axis 3 context-scaling experiment."""
    parser = argparse.ArgumentParser(description="Axis 3 context scaling across doubling context sizes.")
    parser.add_argument(
        "--context-sizes",
        nargs="+",
        type=int,
        default=list(cs.CONTEXT_SIZES),
        choices=list(cs.CONTEXT_SIZES),
        help=f"Context sizes to run (default {' '.join(map(str, cs.CONTEXT_SIZES))}).",
    )
    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=list(cs.CONTEXT_SEEDS),
        help=f"Draw seeds per context size (default {' '.join(map(str, cs.CONTEXT_SEEDS))}).",
    )
    parser.add_argument("--cut", default=GLOBAL_CUT, help=f"Thickness cut (default {GLOBAL_CUT}).")
    parser.add_argument(
        "--feature-space",
        default=FEATURE_SPACE_FULL,
        choices=[FEATURE_SPACE_CATCH22, FEATURE_SPACE_FULL],
        help=f"Feature space (default {FEATURE_SPACE_FULL}).",
    )
    parser.add_argument(
        "--n-jobs",
        type=int,
        default=DEFAULT_N_JOBS,
        help=f"catch22 joblib jobs (default {DEFAULT_N_JOBS}).",
    )
    parser.add_argument(
        "--estimator",
        default=TABPFN_ESTIMATOR,
        choices=[TABPFN_ESTIMATOR, *BASELINE_MODELS],
        help=f"Estimator (default {TABPFN_ESTIMATOR}).",
    )
    parser.add_argument(
        "--run-dir",
        default=None,
        help="Output root folder (default <RESULTS_DIR>/axes/axis3/context_scaling_<date>).",
    )
    parser.add_argument(
        "--main-run-dir",
        default=None,
        help="Optional uncapped main-run folder to append the D-HI endpoint when aggregating.",
    )
    parser.add_argument("--out-csv", default=None, help="Optional destination path for the curve-point CSV.")
    parser.add_argument("--force", action="store_true", help="Rerun training bases already marked ok.")
    parser.add_argument("--dry-run", action="store_true", help="Draw sample ids and write overviews only.")
    parser.add_argument(
        "--drop-class",
        action="append",
        default=None,
        metavar="CLASS",
        help="Class removed from train and test, repeatable; Critical Error uses context_scaling_no_ce_<date>.",
    )
    args = parser.parse_args(argv)

    classes = classes_after_drop(args.drop_class)
    assert_baseline_classes(args.estimator, classes)
    root = cs.default_context_scaling_root(args.estimator, classes) if args.run_dir is None else Path(args.run_dir)
    root.mkdir(parents=True, exist_ok=True)
    configure_root(log_file=str(root / CONTEXT_SCALING_LOG_FILE))
    limit_blas_threads(args.n_jobs)

    run_context_scaling(
        run_dir=root,
        cut=args.cut,
        feature_space=args.feature_space,
        context_sizes=args.context_sizes,
        seeds=args.seeds,
        n_jobs=args.n_jobs,
        force=args.force,
        dry_run=args.dry_run,
        classes=classes,
        estimator=args.estimator,
        main_run_dir=Path(args.main_run_dir) if args.main_run_dir else None,
        out_csv=Path(args.out_csv) if args.out_csv else None,
    )


if __name__ == "__main__":
    main()
