"""Metrics, predictions and figures of MiniRocket per axis 1 pipeline."""

from __future__ import annotations

import argparse
import json
import tempfile
import time
import zipfile
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np

from axes.axis1_preprocessing.core import run_outputs
from axes.axis1_preprocessing.core.pipelines import DEFAULT_MODEL, MINIROCKET_SEEDS, PIPELINE_IDS
from axes.axis1_preprocessing.core.point_reference import write_point_reference
from axes.axis1_preprocessing.core.population_bundle import get_or_create_split_bundle, spill_root
from axes.axis1_preprocessing.core.seed_runs import (
    METRICS_FILE,
    PREDICTIONS_FILE,
    RERUN_PREFIX,
    EstimatorFactory,
    Manifest,
    default_estimator,
    environment,
    extend_record,
    heal_interrupted_pipelines,
    load_inputs,
    pipeline_done,
    predict_chunked,
    prepare_pipeline,
    read_json,
    seed_record,
    sync_summary,
    write_factorial_effects,
    write_json_atomic,
    write_predictions_atomic,
)
from axes.axis1_preprocessing.plots.figures import plot_cross_pipeline, plot_pipeline
from axes.system_info import git_revision, process_peak_ram_mb
from lib.constants import RANDOM_STATE
from lib.evaluation.seed_metrics import aggregate_seed_metrics, pipeline_metrics
from lib.io import serialize
from lib.logging_setup import configure_root, get_logger
from lib.runlog import current_rss_mb, now_iso
from lib.splits.split_bundle import (
    POOLED_DATASET,
    SPLIT_META_FILE,
    SPLIT_TRAIN_FILE,
    frozen_split_dir,
    pooled_datasets,
)
from lib.splits.subsample import (
    SUBSAMPLE_FILE,
    log_prior_match,
    proportional_subsample,
    save_subsample_npz,
)

logger = get_logger(__name__)

MANIFEST_FILE = "run_manifest.json"
LOG_FILE = "training.log"
NPZ_READ_BLOCK_ROWS = 20_000


def read_npz_rows(path: Path, member: str, rows: np.ndarray) -> np.ndarray:
    """Read selected rows of one ``.npz`` array without loading it whole.

    Parameters
    ----------
    path : Path
        Archive file.
    member : str
        Array name inside the archive.
    rows : ndarray of int
        Unique row indices in ascending order.

    Returns
    -------
    out : ndarray of shape (len(rows), ...)
        Selected rows in the order of ``rows``.

    Raises
    ------
    ValueError
        If the array is Fortran-ordered or a row index lies outside the array.
    """
    with zipfile.ZipFile(path) as archive, archive.open(f"{member}.npy") as handle:
        version = np.lib.format.read_magic(handle)
        if version == (1, 0):
            shape, fortran_order, dtype = np.lib.format.read_array_header_1_0(handle)
        else:
            shape, fortran_order, dtype = np.lib.format.read_array_header_2_0(handle)
        if fortran_order:
            raise ValueError(f"{path.name}/{member} is Fortran-ordered; row streaming needs C order")
        row_shape = tuple(shape[1:])
        row_bytes = dtype.itemsize * int(np.prod(row_shape))
        out = np.empty((len(rows), *row_shape), dtype=dtype)
        filled = 0
        # Stream fixed-size blocks so that only one block of the full array is in memory.
        for start in range(0, shape[0], NPZ_READ_BLOCK_ROWS):
            n_rows = min(NPZ_READ_BLOCK_ROWS, shape[0] - start)
            block = np.frombuffer(handle.read(n_rows * row_bytes), dtype=dtype).reshape(n_rows, *row_shape)
            wanted = rows[(rows >= start) & (rows < start + n_rows)] - start
            out[filled : filled + len(wanted)] = block[wanted]
            filled += len(wanted)
    if filled != len(rows):
        raise ValueError(f"{path.name}/{member} has {shape[0]} rows; {len(rows) - filled} requested rows lie outside")
    return out


def ensure_subsample(run_dir: Path, train_size: int) -> None:
    """Create the class-proportional train subsample of a run unless it exists.

    Raises
    ------
    ValueError
        If a stored subsample has another size than ``train_size``.
    """
    path = run_dir / SUBSAMPLE_FILE
    if path.exists():
        with np.load(path) as archive:
            n_rows = len(archive["y"])
        if n_rows != train_size:
            raise ValueError(f"{path} holds {n_rows} rows, not the requested train size {train_size}")
        return
    train_path = frozen_split_dir() / SPLIT_TRAIN_FILE
    with np.load(train_path) as archive:
        y, point = archive["y"], archive["point"].astype(str)
    subsample_indices = proportional_subsample(np.arange(len(y)), y, train_size, RANDOM_STATE)
    logger.info("Train subsample: %d of %d train welds (size target %d)", len(subsample_indices), len(y), train_size)
    log_prior_match(y, y[subsample_indices])
    X = read_npz_rows(train_path, "X", subsample_indices)
    save_subsample_npz(X, y[subsample_indices], point[subsample_indices], subsample_indices, path)


def close_memmap(array: Any) -> None:
    """Close the underlying mmap handle when ``array`` is a numpy memmap."""
    mmap_handle = getattr(array, "_mmap", None)
    if mmap_handle is not None:
        mmap_handle.close()


def run_pipeline(
    pipeline_id: str,
    run_dir: Path,
    inputs: dict[str, Any],
    seeds: list[int],
    estimator_factory: EstimatorFactory,
    manifest: Manifest,
    spill_dir: Path,
    train_size: int,
) -> None:
    """Train, predict and score one pipeline for every seed and save the results.

    Parameters
    ----------
    pipeline_id : str
        One of ``PIPELINE_IDS``.
    run_dir : Path
        Run directory. Results go to its ``pipeline_id`` subfolder.
    inputs : dict
        Output of ``load_inputs``.
    seeds : list of int
        Estimator seeds.
    estimator_factory : callable
        Maps a seed to an unfitted estimator.
    manifest : Manifest
        Run manifest, updated after every seed.
    spill_dir : Path
        Directory for temporary test tensors.
    train_size : int
        Requested train subsample size.
    """
    entry: dict[str, Any] = {"status": "running", "started_at": now_iso(), "seeds": {}}
    manifest.data["pipelines"][pipeline_id] = entry
    manifest.save()
    pipeline_start = time.perf_counter()
    X_train_t, X_test_t, aux, pipeline_spill = prepare_pipeline(pipeline_id, inputs, spill_dir)
    y_train, y_test = inputs["y_train"], inputs["y_test"]
    per_seed, reruns, preds_train, preds_test = [], [], [], []
    try:
        for seed in seeds:
            seed_start = time.perf_counter()
            # Training on the transformed train split
            estimator = estimator_factory(seed)
            estimator.fit(X_train_t, y_train)
            fit_s = time.perf_counter() - seed_start
            # Prediction on both splits
            pred_train = predict_chunked(estimator, X_train_t)
            pred_test = predict_chunked(estimator, X_test_t)
            proba_test = predict_chunked(estimator, X_test_t, "predict_proba")
            del estimator
            # Scoring of this seed
            per_seed.append(
                pipeline_metrics(
                    pipeline_id, y_train, pred_train, y_test, pred_test, proba_test, inputs["classes_raw"]
                )
            )
            reruns.append(seed_record(y_train, pred_train, y_test, pred_test, inputs["n_classes"]))
            preds_train.append(pred_train)
            preds_test.append(pred_test)
            seed_entry = {
                "runtime_s": time.perf_counter() - seed_start,
                "fit_s": fit_s,
                "rss_mb": current_rss_mb(),
                "peak_rss_mb": process_peak_ram_mb(),
            }
            entry["seeds"][str(seed)] = seed_entry
            # Saved per seed so that the manifest of a killed run shows its progress.
            manifest.save()
            logger.info(
                "%s seed %d: %.0f s (fit %.0f s), test_f1_macro=%.4f, test_bacc=%.4f, rss=%s MB, peak rss=%.0f MB",
                pipeline_id,
                seed,
                seed_entry["runtime_s"],
                fit_s,
                per_seed[-1]["test_f1_macro"],
                reruns[-1]["rerun_test_balanced_accuracy"],
                seed_entry["rss_mb"],
                seed_entry["peak_rss_mb"],
            )
    finally:
        if X_test_t is not inputs["X_test"]:
            close_memmap(X_test_t)
        del X_test_t
        pipeline_spill.unlink(missing_ok=True)
    record = aggregate_seed_metrics(per_seed, tuple(seeds))
    record.update(aux)
    record.update(n_train=len(y_train), n_test=len(y_test), train_size=int(train_size))

    # Saving figures, predictions and metrics
    pipeline_dir = run_dir / pipeline_id
    pipeline_dir.mkdir(parents=True, exist_ok=True)
    class_names = [str(raw_class) for raw_class in inputs["classes_raw"]]
    plot_pipeline(y_test, preds_test[0], class_names, pipeline_dir)
    write_predictions_atomic(pipeline_dir / PREDICTIONS_FILE, list(seeds), np.stack(preds_train), np.stack(preds_test))
    stored = json.loads(json.dumps(serialize(record)))
    write_json_atomic(pipeline_dir / METRICS_FILE, extend_record(stored, reruns))
    entry.update(status="done", runtime_s=time.perf_counter() - pipeline_start)
    manifest.save()


def base_record(record: dict[str, Any]) -> dict[str, Any]:
    """Return a copy of a record without rerun keys, also inside ``per_seed``."""
    base = {key: value for key, value in record.items() if not key.startswith(RERUN_PREFIX)}
    base["per_seed"] = [
        {key: value for key, value in entry.items() if not key.startswith(RERUN_PREFIX)}
        for entry in record["per_seed"]
    ]
    return base


def write_run_files(run_dir: Path, inputs: dict[str, Any], train_size: int) -> None:
    """Write the cross-pipeline figures and the run-level result files."""
    records = [base_record(read_json(run_dir / pipeline_id / METRICS_FILE)) for pipeline_id in PIPELINE_IDS]
    predictions = {}
    for pipeline_id in PIPELINE_IDS:
        with np.load(run_dir / pipeline_id / PREDICTIONS_FILE) as archive:
            predictions[pipeline_id] = archive["pred_test"][0]
    class_names = [str(raw_class) for raw_class in inputs["classes_raw"]]
    plot_cross_pipeline(predictions, inputs["y_test"], inputs["point_test"], records, train_size, class_names, run_dir)
    run_outputs.write_run_files(records, train_size, POOLED_DATASET, run_dir, DEFAULT_MODEL, class_names)
    sync_summary(run_dir)
    write_factorial_effects(run_dir)
    write_point_reference(run_dir)


def run_scope(pipelines: list[str] | None, seeds: list[int] | None) -> tuple[list[str], list[int]]:
    """Return the pipelines and seeds to run, in canonical order.

    Parameters
    ----------
    pipelines : list of str or None
        Requested pipeline ids. None selects all ``PIPELINE_IDS``. Unknown ids are ignored.
    seeds : list of int or None
        Requested seeds. None selects all ``MINIROCKET_SEEDS``.

    Returns
    -------
    run_pipelines : list of str
        Selected pipeline ids.
    run_seeds : list of int
        Selected seeds.

    Raises
    ------
    ValueError
        If a seed is not in ``MINIROCKET_SEEDS``.
    """
    unknown = sorted(set(seeds or []) - set(MINIROCKET_SEEDS))
    if unknown:
        raise ValueError(f"Seeds {unknown} are not among {list(MINIROCKET_SEEDS)}")
    run_pipelines = [pipeline_id for pipeline_id in PIPELINE_IDS if pipelines is None or pipeline_id in pipelines]
    run_seeds = [seed for seed in MINIROCKET_SEEDS if seeds is None or seed in seeds]
    return run_pipelines, run_seeds


def pipeline_resumable(pipeline_dir: Path, seeds: list[int]) -> bool:
    """Return whether a pipeline with metrics can be continued with ``seeds``.

    Parameters
    ----------
    pipeline_dir : Path
        Output directory of one pipeline that holds a metrics file.
    seeds : list of int
        Seeds of the current run.

    Returns
    -------
    bool
        True if the pipeline has stored predictions and rerun metrics and its metrics list the same seeds.
    """
    if not pipeline_done(pipeline_dir):
        return False
    return read_json(pipeline_dir / METRICS_FILE)["seeds"] == seeds


def check_run_dir(run_dir: Path, train_size: int, seeds: list[int]) -> None:
    """Raise if the run directory holds results that this run cannot continue.

    Raises
    ------
    FileExistsError
        If an earlier run used another train size, or a pipeline has metrics that are incomplete, lack a
        manifest or come from other seeds.
    """
    manifest_path = run_dir / MANIFEST_FILE
    earlier = read_json(manifest_path)["runs"] if manifest_path.exists() else []
    if any(entry["train_size"] != train_size for entry in earlier):
        raise FileExistsError(f"{run_dir} belongs to a run with another train size")
    taken = [pipeline_id for pipeline_id in PIPELINE_IDS if (run_dir / pipeline_id / METRICS_FILE).exists()]
    blocked = [
        pipeline_id for pipeline_id in taken if not earlier or not pipeline_resumable(run_dir / pipeline_id, seeds)
    ]
    if blocked:
        raise FileExistsError(
            f"{run_dir} holds results for {blocked} that this run cannot continue (another run or other seeds)"
        )


def run(
    run_dir: str | Path,
    train_size: int,
    pipelines: list[str] | None = None,
    seeds: list[int] | None = None,
    estimator_factory: EstimatorFactory = default_estimator,
) -> None:
    """Run the requested pipelines, skip finished ones and write the run files.

    The run-level files are written only once every pipeline is done with all seeds.

    Parameters
    ----------
    run_dir : str or Path
        Run directory.
    train_size : int
        Train subsample size.
    pipelines : list of str, default=None
        Pipeline ids. None runs all.
    seeds : list of int, default=None
        Seeds. None runs all ``MINIROCKET_SEEDS``.
    estimator_factory : callable, default=default_estimator
        Maps a seed to an unfitted estimator.
    """
    run_dir = Path(run_dir)
    run_pipelines, run_seeds = run_scope(pipelines, seeds)
    check_run_dir(run_dir, train_size, run_seeds)

    run_dir.mkdir(parents=True, exist_ok=True)
    manifest = Manifest(run_dir / MANIFEST_FILE)
    entry: dict[str, Any] = {
        "status": "running",
        "started_at": now_iso(),
        "train_size": train_size,
        "pipelines": run_pipelines,
        "seeds": run_seeds,
        **git_revision(),
        **environment(),
    }
    manifest.data["runs"].append(entry)
    heal_interrupted_pipelines(run_dir, manifest)
    try:
        ensure_subsample(run_dir, train_size)
        with tempfile.TemporaryDirectory(prefix="axis1_run_", dir=spill_root()) as spill_name:
            spill_dir = Path(spill_name)
            inputs = load_inputs(run_dir, spill_dir)
            try:
                for pipeline_id in run_pipelines:
                    if pipeline_done(run_dir / pipeline_id):
                        logger.info("Pipeline %s already done, skipping", pipeline_id)
                        continue
                    run_pipeline(
                        pipeline_id, run_dir, inputs, run_seeds, estimator_factory, manifest, spill_dir, train_size
                    )
                full_seeds = len(run_seeds) == len(MINIROCKET_SEEDS)
                if full_seeds and all(pipeline_done(run_dir / pipeline_id) for pipeline_id in PIPELINE_IDS):
                    write_run_files(run_dir, inputs, train_size)
            finally:
                close_memmap(inputs.pop("X_test", None))
    # BaseException so that an interrupt also marks the run as failed.
    except BaseException as exc:
        entry.update(status="failed", error=f"{type(exc).__name__}: {exc}", finished_at=now_iso())
        manifest.save()
        raise
    entry.update(status="completed", finished_at=now_iso(), peak_rss_mb=process_peak_ram_mb())
    manifest.save()


def main(argv: list[str] | None = None) -> None:
    """Run axis 1 from the command line."""
    matplotlib.use("Agg")
    parser = argparse.ArgumentParser(description="Axis 1 MiniROCKET run over the trim x norm pipelines.")
    parser.add_argument("--run-dir", required=True, help="New run folder.")
    parser.add_argument("--train-size", type=int, required=True, help="Train subsample size, e.g. 10000.")
    args = parser.parse_args(argv)
    run_dir = Path(args.run_dir).expanduser().resolve()
    check_run_dir(run_dir, args.train_size, list(MINIROCKET_SEEDS))
    run_dir.mkdir(parents=True, exist_ok=True)
    configure_root(log_file=run_dir / LOG_FILE)
    logger.info("Axis 1 run in %s (train n=%d)", run_dir, args.train_size)
    if not (frozen_split_dir() / SPLIT_META_FILE).exists():
        get_or_create_split_bundle(pooled_datasets()[POOLED_DATASET], frozen_split_dir(), RANDOM_STATE)
    run(run_dir, args.train_size, estimator_factory=default_estimator)
    logger.info("Axis 1 run finished")


if __name__ == "__main__":
    main()
