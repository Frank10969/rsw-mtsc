"""Resumable axis 3 run that fits and predicts each training base."""

from __future__ import annotations

import argparse
import functools
import json
import time
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from axes.axis3_heterogeneity.core.base_features import (
    FEATURE_SPACE_CATCH22,
    FEATURE_SPACE_FULL,
    FEATURE_SPACE_NONE,
    limit_blas_threads,
)
from axes.axis3_heterogeneity.core.training_base import (
    all_bases,
    assert_baseline_classes,
    classes_after_drop,
    default_out_dir,
    parse_training_base_id,
    run_base,
)
from axes.axis3_heterogeneity.core.training_base_io import BASE_FAILURE_ERRORS, TABPFN_ESTIMATOR, training_base_id
from lib.constants import BASELINE_MODELS, RANDOM_STATE
from lib.io import read_json, write_text_atomic
from lib.logging_setup import configure_root, get_logger
from lib.run_status import METRICS_FILE, RUN_STATUS_FILE, load_run_status
from lib.run_status import RESULTS_CSV_FILE as RESULTS_CSV_FILE
from lib.run_status import persist as persist_record
from lib.run_status import restore_prior_record as restore_record
from lib.run_status import upsert_results_csv as upsert_csv
from lib.run_status import upsert_run_status as upsert_status
from lib.runlog import now_iso
from lib.splits.axis3 import GLOBAL_CUT, SPLITS_KIND
from models.tabpfn.models import TABPFN_ICL_FIT_MODE, TABPFN_PREPROCESSORS_FIT_MODE

logger = get_logger(__name__)

RUNTIME_OVERVIEW_FILE = "runtime_overview.json"
RUN_LOG_FILE = "run_axis3.log"

CSV_FIELDS = (
    "training_base",
    "status",
    "error_type",
    "timestamp_start",
    "timestamp_end",
    "duration_s",
    "feature_seconds",
    "fit_seconds",
    "predict_seconds",
)
CSV_KEY_FIELDS = ("training_base",)
PHASE_FIELDS = ("feature_seconds", "fit_seconds", "predict_seconds")

DEFAULT_TRAINING_BASES: tuple[str, ...] = tuple(training_base_id(base) for base in all_bases())


@dataclass
class TrainingBaseRecord:
    """Status and timings of one training base, one row of the results CSV."""

    training_base: str
    status: str
    error_type: str | None
    timestamp_start: str
    timestamp_end: str
    duration_s: float
    feature_seconds: float | None
    fit_seconds: float | None
    predict_seconds: float | None


def effective_feature_space(estimator: str, feature_space: str) -> str:
    """Return ``FEATURE_SPACE_NONE`` for baselines, else ``feature_space``."""
    return FEATURE_SPACE_NONE if estimator in BASELINE_MODELS else feature_space


def restore_prior_record(entry: object) -> TrainingBaseRecord | None:
    """Rebuild a record from a run status entry, or None if it is unusable."""
    return restore_record(entry, TrainingBaseRecord)


def assert_matching_provenance(out_dir: Path, base_id: str, cut: str, feature_space: str) -> None:
    """Refuse to resume over metrics written with another cut or feature space.

    Raises
    ------
    ValueError
        If the existing metrics file records a different cut or feature space.
    """
    metrics = read_json(out_dir / METRICS_FILE, default=None)
    if not isinstance(metrics, dict):
        return
    recorded_cut = metrics.get("cut")
    recorded_space = metrics.get("feature_space", FEATURE_SPACE_FULL)
    mismatched = []
    if recorded_cut is not None and recorded_cut != cut:
        mismatched.append(f"cut={recorded_cut!r} != {cut!r}")
    if recorded_space != feature_space:
        mismatched.append(f"feature_space={recorded_space!r} != {feature_space!r}")
    if mismatched:
        raise ValueError(f"{base_id}: {out_dir / METRICS_FILE} from another run ({', '.join(mismatched)})")


def resolve_training_base_action(
    out_dir: Path, status_path: Path, base_id: str, force: bool
) -> tuple[bool, TrainingBaseRecord | None]:
    """Decide whether a training base runs or is skipped.

    Returns
    -------
    should_run : bool
        True if the base has no metrics, ``force`` is set, or its recorded status is not ok.
    prior : TrainingBaseRecord or None
        Record to keep for a skipped base. None if the base runs.
    """
    metrics_path = out_dir / METRICS_FILE
    if force or not metrics_path.exists():
        return True, None
    recorded = load_run_status(status_path)
    prior = restore_prior_record(recorded.get(base_id))
    if base_id in recorded and prior is None:
        logger.warning("%s: run_status entry unusable -> rerun", base_id)
        return True, None
    if prior is None:
        stamp = now_iso()
        # metrics exist but the status entry is missing, so the base counts as finished
        prior = TrainingBaseRecord(
            training_base=base_id,
            status="ok",
            error_type=None,
            timestamp_start=stamp,
            timestamp_end=stamp,
            duration_s=0.0,
            feature_seconds=None,
            fit_seconds=None,
            predict_seconds=None,
        )
        logger.info("%s: metrics.json without status -> ok, skip", base_id)
        return False, prior
    if prior.status == "ok":
        logger.info("%s: already ok -> skip", base_id)
        return False, prior
    logger.info("%s: metrics.json, status %s -> rerun", base_id, prior.status)
    return True, None


def upsert_results_csv(csv_path: Path, record: TrainingBaseRecord) -> None:
    """Replace or append the row of one training base in the results CSV."""
    upsert_csv(csv_path, record, CSV_FIELDS, CSV_KEY_FIELDS)


def upsert_run_status(status_path: Path, record: TrainingBaseRecord) -> None:
    """Replace or add the entry of one training base in the run status JSON."""
    upsert_status(status_path, record.training_base, record)


def persist(root: Path, record: TrainingBaseRecord) -> None:
    """Write a record to the results CSV and the run status JSON."""
    persist_record(root, record.training_base, record, CSV_FIELDS, CSV_KEY_FIELDS)


def build_runtime_overview(records: Sequence[TrainingBaseRecord], cut: str, feature_space: str) -> dict[str, Any]:
    """Summarize status counts and phase times of the ok records."""
    ok_records = [r for r in records if r.status == "ok"]
    phase_totals_s = {phase: sum(getattr(r, phase) or 0.0 for r in ok_records) for phase in PHASE_FIELDS}
    return {
        "written_at_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "cut": cut,
        "feature_space": feature_space,
        "splits_version": SPLITS_KIND,
        "n_models": len(records),
        "status_counts": dict(Counter(r.status for r in records)),
        "phase_totals_s": phase_totals_s,
        "total_duration_s": sum(r.duration_s for r in records),
        "per_model": [asdict(r) for r in records],
    }


def write_runtime_overview(root: Path, records: Sequence[TrainingBaseRecord], cut: str, feature_space: str) -> None:
    """Write the runtime overview JSON to the run folder."""
    overview = build_runtime_overview(records, cut, feature_space)
    write_text_atomic(root / RUNTIME_OVERVIEW_FILE, json.dumps(overview, indent=2))


def fit_training_base(
    root: Path,
    base_id: str,
    *,
    cut: str,
    seed: int,
    n_jobs: int,
    fit_mode: str,
    feature_space: str,
    predict_train: bool,
    estimator: str,
    run_base_fn: Callable[..., tuple[dict[str, Any], pd.DataFrame]],
) -> TrainingBaseRecord:
    """Fit and evaluate one training base and persist its record.

    A failure is recorded with status ``error``.

    Parameters
    ----------
    root : Path
        Run folder.
    base_id : str
        Id of the training base.
    cut : str
        Thickness cut, a key of ``CUTS``.
    seed : int
        Seed of TabPFN and subsampling.
    n_jobs : int
        Joblib workers of the catch22 extraction. -1 uses all cores.
    fit_mode : str
        TabPFN fit mode.
    feature_space : str
        Feature space. Baselines use none.
    predict_train : bool
        Also predict the train side.
    estimator : str
        ``TABPFN_ESTIMATOR`` or one of ``BASELINE_MODELS``.
    run_base_fn : callable
        Fits one training base. Takes the arguments of ``run_base``.

    Returns
    -------
    TrainingBaseRecord
        Outcome of the training base, already persisted.
    """
    out_dir = root / base_id
    started = now_iso()
    t0 = time.perf_counter()
    try:
        base = parse_training_base_id(base_id)
        # no metrics file, so a crashed base never passes for a finished one
        (out_dir / METRICS_FILE).unlink(missing_ok=True)
        metrics, _predictions = run_base_fn(
            base,
            cut,
            seed,
            out_dir,
            None,
            n_jobs,
            fit_mode,
            feature_space,
            predict_train=predict_train,
            estimator=estimator,
        )
    except BASE_FAILURE_ERRORS as exc:
        record = TrainingBaseRecord(
            training_base=base_id,
            status="error",
            error_type=type(exc).__name__,
            timestamp_start=started,
            timestamp_end=now_iso(),
            duration_s=time.perf_counter() - t0,
            feature_seconds=None,
            fit_seconds=None,
            predict_seconds=None,
        )
        persist(root, record)
        logger.warning("%s: failed (%s: %s)", base_id, type(exc).__name__, exc)
        return record

    record = TrainingBaseRecord(
        training_base=base_id,
        status="ok",
        error_type=None,
        timestamp_start=started,
        timestamp_end=now_iso(),
        duration_s=time.perf_counter() - t0,
        feature_seconds=metrics.get("feature_seconds"),
        fit_seconds=metrics.get("fit_seconds"),
        predict_seconds=metrics.get("predict_seconds"),
    )
    persist(root, record)
    logger.info("%s: ok (duration=%.1fs)", base_id, record.duration_s)
    return record


def run_experiment(
    training_bases: Sequence[str] = DEFAULT_TRAINING_BASES,
    cut: str = GLOBAL_CUT,
    feature_space: str = FEATURE_SPACE_FULL,
    seed: int = RANDOM_STATE,
    run_dir: str | Path | None = None,
    force: bool = False,
    fit_mode: str = TABPFN_ICL_FIT_MODE,
    n_jobs: int = -1,
    predict_train: bool = False,
    estimator: str = TABPFN_ESTIMATOR,
    run_base_fn: Callable[..., tuple[dict[str, Any], pd.DataFrame]] = run_base,
) -> list[TrainingBaseRecord]:
    """Run the selected training bases in order, skipping completed ones.

    A failing base is recorded with status ``error`` and the run continues.

    Parameters
    ----------
    training_bases : sequence of str, default=DEFAULT_TRAINING_BASES
        Training base ids.
    cut : str, default=GLOBAL_CUT
        Thickness cut, a key of ``CUTS``.
    feature_space : {"full", "catch22"}, default="full"
        Feature space. Baselines use none.
    seed : int, default=RANDOM_STATE
        Seed of TabPFN and subsampling.
    run_dir : str or Path, default=None
        Run folder. None uses the dated default folder of the estimator.
    force : bool, default=False
        Rerun bases already marked ok.
    fit_mode : str, default=TABPFN_ICL_FIT_MODE
        TabPFN fit mode.
    n_jobs : int, default=-1
        Joblib workers of the catch22 extraction. -1 uses all cores.
    predict_train : bool, default=False
        Also predict the train side.
    estimator : str, default=TABPFN_ESTIMATOR
        ``TABPFN_ESTIMATOR`` or one of ``BASELINE_MODELS``.
    run_base_fn : callable, default=run_base
        Fits one training base. Takes the arguments of ``run_base``.

    Returns
    -------
    list of TrainingBaseRecord
        One record per training base, in input order.
    """
    feature_space = effective_feature_space(estimator, feature_space)
    root = default_out_dir(estimator) if run_dir is None else Path(run_dir)
    status_path = root / RUN_STATUS_FILE

    records: list[TrainingBaseRecord] = []
    for base_id in training_bases:
        # skip bases already ok unless forced
        # refuse to mix outputs of another cut or feature space
        out_dir = root / base_id
        assert_matching_provenance(out_dir, base_id, cut, feature_space)
        should_rerun, skip_record = resolve_training_base_action(out_dir, status_path, base_id, force)
        if not should_rerun:
            persist(root, skip_record)
            records.append(skip_record)
            continue

        # a failed base is recorded and the run continues with the next one
        record = fit_training_base(
            root,
            base_id,
            cut=cut,
            seed=seed,
            n_jobs=n_jobs,
            fit_mode=fit_mode,
            feature_space=feature_space,
            predict_train=predict_train,
            estimator=estimator,
            run_base_fn=run_base_fn,
        )
        records.append(record)

    # one runtime table over the skipped and the fitted bases
    write_runtime_overview(root, records, cut, feature_space)
    counts = Counter(r.status for r in records)
    logger.info("Axis 3 done: %d training bases %s (root=%s)", len(records), dict(counts), root)
    return records


def add_shared_cli_args(parser: argparse.ArgumentParser) -> None:
    """Add the cut, seed and catch22 job arguments."""
    parser.add_argument("--cut", default=GLOBAL_CUT, help=f"Thickness cut (default {GLOBAL_CUT}).")
    parser.add_argument("--seed", type=int, default=RANDOM_STATE, help=f"Seed (default {RANDOM_STATE}).")
    parser.add_argument("--n-jobs", type=int, default=-1, help="catch22 joblib jobs (default -1).")


def main(argv: list[str] | None = None) -> None:
    """Parse arguments and run the selected training bases."""
    parser = argparse.ArgumentParser(description="Axis 3 (resume, force, ten training bases).")
    parser.add_argument(
        "--training-base",
        nargs="+",
        default=None,
        help=f"Training bases (default all: {' '.join(DEFAULT_TRAINING_BASES)}).",
    )
    add_shared_cli_args(parser)
    parser.add_argument(
        "--feature-space",
        default=FEATURE_SPACE_FULL,
        choices=[FEATURE_SPACE_CATCH22, FEATURE_SPACE_FULL],
        help=f"Feature space (default {FEATURE_SPACE_FULL}; {FEATURE_SPACE_CATCH22} without metadata).",
    )
    parser.add_argument("--force", action="store_true", help="Rerun the selected training bases, also when ok.")
    parser.add_argument(
        "--fit-mode",
        default=TABPFN_ICL_FIT_MODE,
        choices=[TABPFN_ICL_FIT_MODE, TABPFN_PREPROCESSORS_FIT_MODE],
        help=f"TabPFN fit mode (default {TABPFN_ICL_FIT_MODE}).",
    )
    parser.add_argument(
        "--run-dir", default=None, help="Run folder (default <RESULTS_DIR>/axes/axis3/heterogeneity_<date>)."
    )
    parser.add_argument(
        "--estimator",
        default=TABPFN_ESTIMATOR,
        choices=[TABPFN_ESTIMATOR, *BASELINE_MODELS],
        help=f"Estimator (default {TABPFN_ESTIMATOR}); baselines without GPU, own run folder.",
    )
    parser.add_argument(
        "--drop-class",
        action="append",
        default=None,
        metavar="CLASS",
        help="Class removed from train and test, repeatable; Critical Error: run folder heterogeneity_no_ce_<date>.",
    )
    parser.add_argument(
        "--predict-train",
        action="store_true",
        help="Predict the train side too (predictions_train.parquet, train block in metrics.json).",
    )
    args = parser.parse_args(argv)

    training_bases = args.training_base or list(DEFAULT_TRAINING_BASES)
    classes = classes_after_drop(args.drop_class)
    assert_baseline_classes(args.estimator, classes)
    root = Path(args.run_dir) if args.run_dir else default_out_dir(args.estimator, classes)
    root.mkdir(parents=True, exist_ok=True)
    configure_root(log_file=str(root / RUN_LOG_FILE))
    limit_blas_threads(args.n_jobs)
    logger.info(
        "Axis 3: training_bases=%s cut=%s feature_space=%s seed=%d force=%s fit_mode=%s estimator=%s "
        "classes=%s out_dir=%s",
        training_bases,
        args.cut,
        effective_feature_space(args.estimator, args.feature_space),
        args.seed,
        args.force,
        args.fit_mode,
        args.estimator,
        list(classes),
        root,
    )

    records = run_experiment(
        training_bases=training_bases,
        cut=args.cut,
        feature_space=args.feature_space,
        seed=args.seed,
        run_dir=root,
        force=args.force,
        fit_mode=args.fit_mode,
        n_jobs=args.n_jobs,
        predict_train=args.predict_train,
        estimator=args.estimator,
        run_base_fn=functools.partial(run_base, classes=classes),
    )
    counts = Counter(r.status for r in records)
    logger.info("finished: %d training bases, status counts %s", len(records), dict(counts))


if __name__ == "__main__":
    main()
