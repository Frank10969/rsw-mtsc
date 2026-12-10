"""Window-based Occlusion and LIME attribution for multivariate time series."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from lib.constants import PHASE_BOUNDARIES, RANDOM_STATE
from lib.preprocessing import PRE_PHASE_LENGTH
from lib.xai.lime import PredictFn, explain_sample_lime, perturb_multivariate_windows

WINDOW_WIDTH = 25
N_LIME_PERTURBATIONS = 1000
MAX_INSTANCES_PER_CLASS = 200
METHODS = ("lime", "occlusion")
UNIFORM_METHOD = "uniform"

PHASE_TRANSITIONS: dict[str, int] = {
    "PRE|MAIN": PHASE_BOUNDARIES["MAIN"][0],
    "MAIN|POST": PHASE_BOUNDARIES["MAIN"][1],
}
REGION_BOUNDARIES: dict[str, tuple[int, int]] = {
    **PHASE_BOUNDARIES,
    **{name: (boundary - WINDOW_WIDTH, boundary + WINDOW_WIDTH) for name, boundary in PHASE_TRANSITIONS.items()},
}


def validate_inputs(
    X: NDArray[Any], classes: NDArray[Any], train_mean: NDArray[Any]
) -> tuple[NDArray[Any], NDArray[np.intp], NDArray[Any]]:
    """Validate shapes of ``X``, ``classes`` and ``train_mean``.

    Parameters
    ----------
    X : ndarray of shape (n_cases, n_channels, n_timepoints)
        Input time-series tensor.
    classes : ndarray of shape (n_cases,)
        Integer target class indices aligned with ``X``.
    train_mean : ndarray of shape (n_channels, n_timepoints)
        Channel-wise training mean matching ``X.shape[1:]``.

    Returns
    -------
    X_arr : ndarray of shape (n_cases, n_channels, n_timepoints)
        Array view of ``X``.
    classes_arr : ndarray of shape (n_cases,)
        Integer class index array with dtype ``intp``.
    train_mean_arr : ndarray of shape (n_channels, n_timepoints)
        Array view of ``train_mean``.

    Raises
    ------
    ValueError
        If ``X`` is not 3-D, ``train_mean`` mismatches ``X.shape[1:]``,
        or ``classes`` length differs from ``len(X)``.
    """
    X_arr = np.asarray(X)
    train_mean_arr = np.asarray(train_mean)
    classes_arr = np.asarray(classes, dtype=np.intp)
    if X_arr.ndim != 3:
        raise ValueError(f"X must be 3-D (n_cases, n_channels, n_timepoints), got shape {X_arr.shape}.")
    if train_mean_arr.shape != X_arr.shape[1:]:
        raise ValueError(f"train_mean must have shape {X_arr.shape[1:]}, got {train_mean_arr.shape}.")
    if len(classes_arr) != len(X_arr):
        raise ValueError(f"classes length {len(classes_arr)} does not match n_cases {len(X_arr)}.")
    return X_arr, classes_arr, train_mean_arr


def window_mask(n_timepoints: int, width: int = WINDOW_WIDTH) -> list[tuple[int, int]]:
    """Return non-overlapping ``(start, end)`` windows covering ``n_timepoints``.

    Parameters
    ----------
    n_timepoints : int
        Series length along the time axis.
    width : int, default=WINDOW_WIDTH
        Window width in timesteps. Must divide ``n_timepoints`` evenly.

    Returns
    -------
    list of tuple of (int, int)
        Half-open intervals ``(start, end)`` covering ``[0, n_timepoints)``.

    Raises
    ------
    ValueError
        If ``width`` or ``n_timepoints`` is non-positive or not divisible.
    """
    if width <= 0 or n_timepoints <= 0 or n_timepoints % width != 0:
        raise ValueError(f"Curve length {n_timepoints} must be a positive multiple of window width {width}.")
    return [(start, start + width) for start in range(0, n_timepoints, width)]


def occlusion_attribution(
    X: NDArray[Any],
    classes: NDArray[Any],
    predict_fn: PredictFn,
    train_mean: NDArray[Any],
    width: int = WINDOW_WIDTH,
) -> NDArray[np.float64]:
    """Return single-window Occlusion attributions ``scores[0] - scores[1:]``.

    Parameters
    ----------
    X : ndarray of shape (n_cases, n_channels, n_timepoints)
        Input series in the transformed model space.
    classes : ndarray of shape (n_cases,)
        Target class index explained for each case.
    predict_fn : callable
        Maps ``(batch, n_channels, n_timepoints)`` to class scores
        ``(batch, n_classes)``.
    train_mean : ndarray of shape (n_channels, n_timepoints)
        Channel-wise training mean in the same space as ``X``.
    width : int, default=WINDOW_WIDTH
        Non-overlapping window width in timesteps.

    Returns
    -------
    ndarray of shape (n_cases, n_channels, n_windows)
        Positive values indicate that keeping the window raises the target score.
    """
    X_arr, classes_arr, train_mean_arr = validate_inputs(X, classes, train_mean)
    windows = window_mask(X_arr.shape[2], width)
    n_channels = X_arr.shape[1]
    n_windows = len(windows)
    n_features = n_channels * n_windows
    # row 0 keeps every window
    # row 1 + k drops feature k in channel-major order
    masks = np.ones((1 + n_features, n_features), dtype=np.float64)
    for feature in range(n_features):
        masks[1 + feature, feature] = 0.0
    attribution = np.empty((len(X_arr), n_channels, n_windows), dtype=np.float64)
    for row, (sample, class_idx) in enumerate(zip(X_arr, classes_arr, strict=True)):
        batch = perturb_multivariate_windows(sample, windows, masks, train_mean_arr)
        scores = np.asarray(predict_fn(batch), dtype=np.float64)[:, class_idx]
        attribution[row] = (scores[0] - scores[1:]).reshape(n_channels, n_windows)
    return attribution


def lime_attribution(
    X: NDArray[Any],
    classes: NDArray[Any],
    predict_fn: PredictFn,
    train_mean: NDArray[Any],
    width: int = WINDOW_WIDTH,
    n_perturbations: int = N_LIME_PERTURBATIONS,
    seed: int = RANDOM_STATE,
) -> NDArray[np.float64]:
    """Return full multivariate LIME attributions across joint channel-windows.

    One ``default_rng(seed)`` instance drives all cases sequentially so that
    joint perturbations stay reproducible.

    Parameters
    ----------
    X : ndarray of shape (n_cases, n_channels, n_timepoints)
        Input series in the transformed model space.
    classes : ndarray of shape (n_cases,)
        Target class index explained for each case.
    predict_fn : callable
        Maps ``(batch, n_channels, n_timepoints)`` to class scores
        ``(batch, n_classes)``.
    train_mean : ndarray of shape (n_channels, n_timepoints)
        Channel-wise training mean in the same space as ``X``.
    width : int, default=WINDOW_WIDTH
        Non-overlapping window width in timesteps.
    n_perturbations : int, default=N_LIME_PERTURBATIONS
        Perturbations per instance.
    seed : int, default=RANDOM_STATE
        Random seed for perturbation masks.

    Returns
    -------
    ndarray of shape (n_cases, n_channels, n_windows)
        Weighted Ridge coefficients per instance, channel and window.
    """
    X_arr, classes_arr, train_mean_arr = validate_inputs(X, classes, train_mean)
    windows = window_mask(X_arr.shape[2], width)
    rng = np.random.default_rng(seed)
    return np.stack(
        [
            explain_sample_lime(
                sample,
                predict_fn,
                windows,
                n_perturbations,
                class_idx,
                train_mean_arr,
                rng=rng,
            )
            for sample, class_idx in zip(X_arr, classes_arr, strict=True)
        ]
    )


def window_attribution(
    method: str,
    X: NDArray[Any],
    classes: NDArray[Any],
    predict_fn: PredictFn,
    train_mean: NDArray[Any],
    *,
    width: int = WINDOW_WIDTH,
    n_perturbations: int = N_LIME_PERTURBATIONS,
    seed: int = RANDOM_STATE,
) -> NDArray[np.float64]:
    """Compute window attributions via ``"lime"`` or ``"occlusion"``.

    Parameters
    ----------
    method : {"lime", "occlusion"}
        Attribution algorithm.
    X : ndarray of shape (n_cases, n_channels, n_timepoints)
        Input series in the transformed model space.
    classes : ndarray of shape (n_cases,)
        Target class index per case.
    predict_fn : callable
        Maps ``(batch, n_channels, n_timepoints)`` to class scores
        ``(batch, n_classes)``.
    train_mean : ndarray of shape (n_channels, n_timepoints)
        Channel-wise training mean in the same space as ``X``.
    width : int, default=WINDOW_WIDTH
        Window width in timesteps.
    n_perturbations : int, default=N_LIME_PERTURBATIONS
        Number of LIME perturbations per instance. Ignored for Occlusion.
    seed : int, default=RANDOM_STATE
        Random seed for LIME perturbations. Ignored for Occlusion.

    Returns
    -------
    ndarray of shape (n_cases, n_channels, n_windows)
        Window attributions in ``X`` channel and window order.
    """
    if method == "lime":
        return lime_attribution(
            X,
            classes,
            predict_fn,
            train_mean,
            width=width,
            n_perturbations=n_perturbations,
            seed=seed,
        )
    if method == "occlusion":
        return occlusion_attribution(X, classes, predict_fn, train_mean, width=width)
    raise ValueError(f"Unknown method {method!r}. Expected one of {METHODS}.")


def select_instances(
    y_true: NDArray[Any],
    y_pred: NDArray[Any],
    max_per_class: int = MAX_INSTANCES_PER_CLASS,
    seed: int = RANDOM_STATE,
    eligible: NDArray[np.bool_] | None = None,
) -> NDArray[np.intp]:
    """Return sorted indices of up to ``max_per_class`` correct test welds.

    Parameters
    ----------
    y_true : ndarray of shape (n_cases,)
        True class indices.
    y_pred : ndarray of shape (n_cases,)
        Predicted class indices.
    max_per_class : int, default=MAX_INSTANCES_PER_CLASS
        Maximum selected instances per true class.
    seed : int, default=RANDOM_STATE
        Random seed used when subsampling classes above ``max_per_class``.
    eligible : ndarray of bool of shape (n_cases,), default=None
        Optional extra inclusion mask intersected with correct predictions.

    Returns
    -------
    ndarray of intp
        Sorted selected row indices.
    """
    y_true_arr = np.asarray(y_true)
    y_pred_arr = np.asarray(y_pred)
    picked: list[NDArray[np.intp]] = []
    for label in np.unique(y_true_arr):
        correct = (y_true_arr == label) & (y_pred_arr == label)
        if eligible is not None:
            correct &= np.asarray(eligible, dtype=bool)
        indices = np.flatnonzero(correct)
        if len(indices) > max_per_class:
            indices = np.random.default_rng(seed).choice(indices, size=max_per_class, replace=False)
        picked.append(indices)
    if not picked:
        return np.array([], dtype=np.intp)
    return np.sort(np.concatenate(picked).astype(np.intp, copy=False))


def phase_shares(
    attribution: NDArray[Any],
    windows: Sequence[tuple[int, int]],
    time_offset: int = 0,
) -> dict[str, float]:
    """Return shares of ``|attribution|`` per phase and phase-transition region.

    Parameters
    ----------
    attribution : ndarray of shape (n_cases, n_channels, n_windows)
        Attribution values over ``windows``.
    windows : sequence of tuple of (int, int)
        Local ``(start, end)`` window bounds.
    time_offset : int, default=0
        Start position of local index 0 on the common timeline.

    Returns
    -------
    dict of str to float
        Shares for ``PRE``, ``MAIN``, ``POST``, ``PRE|MAIN`` and ``MAIN|POST``.
    """
    per_window = np.abs(np.asarray(attribution, dtype=np.float64)).sum(axis=(0, 1))
    total = float(per_window.sum())
    if total == 0.0:
        return dict.fromkeys(REGION_BOUNDARIES, 0.0)
    return {
        # python floats, sum adds in window order
        name: sum(
            float(weight)
            for weight, (start, end) in zip(per_window, windows, strict=True)
            if a <= start + time_offset and end + time_offset <= b
        )
        / total
        for name, (a, b) in REGION_BOUNDARIES.items()
    }


def window_pairs(record: dict[str, Any]) -> list[tuple[int, int]]:
    """Extract fixed-length ``(start, end)`` pairs from an attribution record."""
    return [(int(pair[0]), int(pair[1])) for pair in record["windows"].tolist()]


def pipeline_rows(
    pipeline_id: str,
    by_method: dict[str, dict[str, Any]],
    class_names: Sequence[str],
    offset: int,
) -> list[dict[str, Any]]:
    """Return the class-wise phase-share rows of one pipeline and its uniform row.

    Parameters
    ----------
    pipeline_id : str
        Pipeline name written to the ``pipeline`` column.
    by_method : dict
        Mapping ``{method: attribution_dict}``. Must not be empty.
    class_names : sequence of str
        Class names ordered by integer class index.
    offset : int
        Start position of local index 0 on the common timeline.

    Returns
    -------
    list of dict
        One row per method and present class, then the uniform row.
    """
    rows: list[dict[str, Any]] = []
    for method, record in by_method.items():
        windows = window_pairs(record)
        for class_idx, class_name in enumerate(class_names):
            mask = record["classes"] == class_idx
            if mask.any():
                shares = phase_shares(record["attribution"][mask], windows, offset)
                rows.append(
                    {
                        "pipeline": pipeline_id,
                        "method": method,
                        "quality_class": class_name,
                        "n": int(mask.sum()),
                        **shares,
                    }
                )
    # uniform row reuses the window layout of the first method
    first_windows = window_pairs(next(iter(by_method.values())))
    uniform_shares = phase_shares(np.ones((1, 1, len(first_windows))), first_windows, offset)
    rows.append({"pipeline": pipeline_id, "method": UNIFORM_METHOD, **uniform_shares})
    return rows


def summarize_phase_shares(
    attributions_by_pipeline: dict[str, dict[str, dict[str, Any]]],
    class_names: Sequence[str],
    time_offsets: dict[str, int] | None = None,
) -> pd.DataFrame:
    """Summarize class-wise phase shares and the uniform baseline per pipeline.

    Parameters
    ----------
    attributions_by_pipeline : dict
        Nested mapping ``{pipeline_id: {method: attribution_dict}}``.
    class_names : sequence of str
        Class names ordered by integer class index.
    time_offsets : dict of str to int, default=None
        Optional mapping from pipeline id to timeline offset. None sets
        ``PRE_PHASE_LENGTH`` for ``main_*`` pipelines and 0 otherwise.

    Returns
    -------
    DataFrame
        Columns ``pipeline, method, quality_class, n, PRE, MAIN, POST,
        PRE|MAIN, MAIN|POST``.
    """
    rows: list[dict[str, Any]] = []
    for pipeline_id, by_method in attributions_by_pipeline.items():
        offset = (
            time_offsets[pipeline_id]
            if time_offsets is not None
            else (PRE_PHASE_LENGTH if pipeline_id.startswith("main") else 0)
        )
        rows.extend(pipeline_rows(pipeline_id, by_method, class_names, offset))
    return cast("pd.DataFrame", pd.DataFrame(rows).astype({"n": "Int64"}))


def save_attributions(
    path: str | Path,
    method: str,
    attribution: NDArray[Any],
    indices: NDArray[Any],
    classes: NDArray[Any],
    windows: Sequence[tuple[int, int]],
) -> Path:
    """Write attributions, instance indices, classes and window bounds to NPZ."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_path,
        method=method,
        attribution=np.asarray(attribution, dtype=np.float64),
        indices=np.asarray(indices, dtype=np.int64),
        classes=np.asarray(classes, dtype=np.int64),
        windows=np.asarray(windows, dtype=np.int64),
    )
    return out_path


def load_attributions(path: str | Path) -> dict[str, Any]:
    """Read an attribution archive written by :func:`save_attributions`."""
    with np.load(path) as stored:
        loaded: dict[str, Any] = {key: stored[key] for key in stored.files}
    loaded["method"] = str(loaded["method"])
    return loaded
