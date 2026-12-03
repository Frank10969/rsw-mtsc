"""Standalone Axis 1 XAI attribution and force-normalization pipeline."""

from __future__ import annotations

import tempfile
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from axes.axis1_preprocessing.core.normalization import DEFAULT_CHANNELS, compute_norm_quartiles, separation_ratio
from axes.axis1_preprocessing.core.population_bundle import spill_root
from axes.axis1_preprocessing.core.seed_runs import (
    EstimatorFactory,
    default_estimator,
    load_inputs,
    predict_chunked,
    prepare_pipeline,
)
from lib.constants import RANDOM_STATE
from lib.io import close_memmap
from lib.logging_setup import get_logger
from lib.preprocessing import PRE_PHASE_LENGTH
from lib.xai import (
    MAX_INSTANCES_PER_CLASS,
    METHODS,
    N_LIME_PERTURBATIONS,
    WINDOW_WIDTH,
    load_attributions,
    save_attributions,
    select_instances,
    summarize_phase_shares,
    window_attribution,
    window_mask,
)

logger = get_logger(__name__)

ATTRIBUTION_PIPELINES: tuple[str, str] = ("pad_global_z", "main_global_z")
ATTRIBUTION_FILE = "attribution_{pipeline}_{method}.npz"
PHASE_SHARES_FILE = "phase_shares.csv"
QUARTILES_FILE = "normalization_quartiles.csv"
SEPARATION_FILE = "separation_ratios.csv"
BURNT_SPOT_CURVES_FILE = "burnt_spot_curves.npz"
BURNT_SPOT_CLASS = "Burnt Spot"


def pipeline_offset(pipeline_id: str) -> int:
    """Return the timeline start offset of ``pipeline_id`` on the 800-step axis."""
    return PRE_PHASE_LENGTH if pipeline_id.startswith("main") else 0


def attribute_pipeline(
    pipeline_id: str,
    inputs: dict[str, Any],
    spill_dir: Path,
    out_dir: Path,
    estimator_factory: EstimatorFactory | None = None,
    seed: int = RANDOM_STATE,
    max_per_class: int = MAX_INSTANCES_PER_CLASS,
    n_perturbations: int = N_LIME_PERTURBATIONS,
    width: int = WINDOW_WIDTH,
) -> tuple[dict[str, dict[str, Any]], NDArray[np.float64] | None, int]:
    """Fit an N2 estimator and compute Occlusion and LIME attributions.

    Parameters
    ----------
    pipeline_id : {"pad_global_z", "main_global_z"}
        Pipeline identifier selecting trim and normalization.
    inputs : dict
        Loaded Axis 1 arrays from ``load_inputs``.
    spill_dir : Path
        Temporary directory for spilled memmap arrays.
    out_dir : Path
        Destination directory for attribution NPZ archives.
    estimator_factory : callable or None, default=None
        Maps a seed to an unfitted classifier. None uses ``default_estimator``.
    seed : int, default=RANDOM_STATE
        Random seed for fitting, instance selection, and LIME.
    max_per_class : int, default=MAX_INSTANCES_PER_CLASS
        Maximum selected correctly classified test welds per class.
    n_perturbations : int, default=N_LIME_PERTURBATIONS
        Number of LIME perturbations per weld.
    width : int, default=WINDOW_WIDTH
        Non-overlapping window width in timesteps.

    Returns
    -------
    attributions : dict of str to dict
        Saved attribution records keyed by method name.
    burnt_spot_mean : ndarray of shape (n_channels, n_timepoints) or None
        Raw mean curve across selected Burnt Spot test welds, or None if absent.
    burnt_spot_n : int
        Number of selected Burnt Spot test welds.
    """
    start = time.perf_counter()
    factory = default_estimator if estimator_factory is None else estimator_factory
    X_train_t, X_test_t, _, pipeline_spill = prepare_pipeline(pipeline_id, inputs, spill_dir)
    try:
        y_train = inputs["y_train"]
        y_test = inputs["y_test"]
        train_mean = np.asarray(X_train_t).mean(axis=0)
        estimator = factory(seed)
        estimator.fit(X_train_t, y_train)
        del X_train_t

        y_pred = predict_chunked(estimator, X_test_t)
        indices = select_instances(y_test, y_pred, max_per_class=max_per_class, seed=seed)
        X_selected = np.asarray(X_test_t[indices])
        y_selected = y_test[indices]
    finally:
        if X_test_t is not inputs["X_test"]:
            close_memmap(X_test_t)
        del X_test_t
        pipeline_spill.unlink(missing_ok=True)

    windows = window_mask(X_selected.shape[2], width=width)
    records: dict[str, dict[str, Any]] = {}
    for method in METHODS:
        path = out_dir / ATTRIBUTION_FILE.format(pipeline=pipeline_id, method=method)
        scores = window_attribution(
            method,
            X_selected,
            y_selected,
            estimator.predict_proba,
            train_mean,
            width=width,
            n_perturbations=n_perturbations,
            seed=seed,
        )
        save_attributions(path, method, scores, indices, y_selected, windows)
        records[method] = load_attributions(path)
        logger.info("%s %s: %d welds in %.1f s", pipeline_id, method, len(X_selected), time.perf_counter() - start)

    class_names = [str(name) for name in inputs["classes_raw"]]
    burnt_spot_mean: NDArray[np.float64] | None = None
    burnt_spot_n = 0
    if BURNT_SPOT_CLASS in class_names:
        burnt_idx = class_names.index(BURNT_SPOT_CLASS)
        burnt_spot_mask = y_selected == burnt_idx
        burnt_spot_n = int(burnt_spot_mask.sum())
        if burnt_spot_n:
            burnt_spot_mean = np.asarray(inputs["X_test"][indices[burnt_spot_mask]], dtype=np.float64).mean(axis=0)
    return records, burnt_spot_mean, burnt_spot_n


def save_burnt_spot_curves(
    path: Path,
    curves: dict[str, NDArray[np.float64]],
    counts: dict[str, int],
) -> Path:
    """Write mean raw Burnt Spot curves and weld counts per pipeline to NPZ."""
    payload: dict[str, Any] = {}
    for pipeline_id, curve in curves.items():
        payload[f"{pipeline_id}_mean"] = curve
        payload[f"{pipeline_id}_n"] = np.int64(counts[pipeline_id])
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **payload)
    return path


def run_xai_analysis(
    run_dir: Path,
    out_dir: Path,
    estimator_factory: EstimatorFactory | None = None,
    channels: Sequence[str] = DEFAULT_CHANNELS,
    seed: int = RANDOM_STATE,
    max_per_class: int = MAX_INSTANCES_PER_CLASS,
    n_perturbations: int = N_LIME_PERTURBATIONS,
    width: int = WINDOW_WIDTH,
) -> dict[str, Any]:
    """Run Axis 1 attribution (N2 pad/main) and N1-to-N4 quartile normalization.

    Parameters
    ----------
    run_dir : Path
        Axis 1 run directory containing ``subsample.npz``.
    out_dir : Path
        Destination directory for NPZ attributions, phase shares, quartiles and
        separation ratios.
    estimator_factory : callable or None, default=None
        Maps a seed to an unfitted classifier. None uses ``default_estimator``.
    channels : sequence of str, default=DEFAULT_CHANNELS
        Channels included in normalization quartile and separation outputs.
    seed : int, default=RANDOM_STATE
        Seed used for direct N2 fitting and instance selection.
    max_per_class : int, default=MAX_INSTANCES_PER_CLASS
        Maximum selected correctly classified test welds per class.
    n_perturbations : int, default=N_LIME_PERTURBATIONS
        Number of LIME perturbations per instance.
    width : int, default=WINDOW_WIDTH
        Window width in timesteps.

    Returns
    -------
    dict
        Keys ``attributions``, ``phase_shares``, ``quartiles``,
        ``separation_ratios``.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="axis1_xai_", dir=spill_root()) as spill_name:
        spill_dir = Path(spill_name)
        inputs = load_inputs(run_dir, spill_dir)
        try:
            class_names = [str(name) for name in inputs["classes_raw"]]
            attributions: dict[str, dict[str, dict[str, Any]]] = {}
            burnt_spot_curves: dict[str, NDArray[np.float64]] = {}
            burnt_spot_counts: dict[str, int] = {}
            for pipeline_id in ATTRIBUTION_PIPELINES:
                records, burnt_spot_mean, burnt_spot_n = attribute_pipeline(
                    pipeline_id,
                    inputs,
                    spill_dir,
                    out_dir,
                    estimator_factory=estimator_factory,
                    seed=seed,
                    max_per_class=max_per_class,
                    n_perturbations=n_perturbations,
                    width=width,
                )
                attributions[pipeline_id] = records
                if burnt_spot_mean is not None:
                    burnt_spot_curves[pipeline_id] = burnt_spot_mean
                    burnt_spot_counts[pipeline_id] = burnt_spot_n

            if burnt_spot_curves:
                save_burnt_spot_curves(out_dir / BURNT_SPOT_CURVES_FILE, burnt_spot_curves, burnt_spot_counts)

            shares = summarize_phase_shares(attributions, class_names)
            shares.to_csv(out_dir / PHASE_SHARES_FILE, index=False)

            quartiles = compute_norm_quartiles(
                inputs["X_train"], inputs["y_train"], inputs["point_train"], class_names, channels=channels
            )
            quartiles.to_csv(out_dir / QUARTILES_FILE, index=False)

            ratios = separation_ratio(quartiles)
            ratios.to_csv(out_dir / SEPARATION_FILE)
        finally:
            close_memmap(inputs.pop("X_test", None))

    return {
        "attributions": attributions,
        "phase_shares": shares,
        "quartiles": quartiles,
        "separation_ratios": ratios,
    }
