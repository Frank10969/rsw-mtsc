"""Full multivariate LIME window attribution for time-series classifiers."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
from numpy.typing import NDArray
from sklearn.linear_model import Ridge

from lib.constants import RANDOM_STATE

LIME_KERNEL_SCALE = 0.75
LIME_RIDGE_ALPHA = 1.0

PredictFn = Callable[[NDArray[Any]], NDArray[Any]]


def make_lime_masks(
    n_perturbations: int,
    n_features: int,
    rng: np.random.Generator,
) -> NDArray[np.float64]:
    """Draw Bernoulli(0.5) window masks with the unperturbed instance at row 0.

    Parameters
    ----------
    n_perturbations : int
        Number of perturbation rows including the original instance.
    n_features : int
        Total number of ``(channel, window)`` features.
    rng : numpy.random.Generator
        Random generator used for sampling the binary mask matrix.

    Returns
    -------
    ndarray of shape (n_perturbations, n_features)
        Binary mask matrix where 1 keeps the sample window and 0 replaces it.
    """
    if n_perturbations < 1:
        raise ValueError(f"n_perturbations must be at least 1, got {n_perturbations}.")
    if n_features < 1:
        raise ValueError(f"n_features must be at least 1, got {n_features}.")
    masks = rng.integers(0, 2, size=(n_perturbations, n_features)).astype(np.float64)
    masks[0] = 1.0
    return masks


def perturb_multivariate_windows(
    X_sample: NDArray[Any],
    windows: Sequence[tuple[int, int]],
    masks: NDArray[Any],
    train_mean: NDArray[Any],
) -> NDArray[Any]:
    """Replace masked ``(channel, window)`` pairs with ``train_mean``.

    Parameters
    ----------
    X_sample : ndarray of shape (n_channels, n_timepoints)
        Single transformed time series to explain.
    windows : sequence of tuple of (int, int)
        Half-open window bounds ``(start, end)``.
    masks : ndarray of shape (n_perturbations, n_channels * len(windows))
        Binary feature matrix ordered as ``[ch0_w0, ch0_w1, ..., ch1_w0, ...]``.
        A 0 replaces the window with ``train_mean``, a 1 keeps the sample window.
    train_mean : ndarray of shape (n_channels, n_timepoints)
        Channel-wise training mean in the same transformed space.

    Returns
    -------
    ndarray of shape (n_perturbations, n_channels, n_timepoints)
        Perturbed batch ready for ``predict_fn``.
    """
    n_channels = X_sample.shape[0]
    n_windows = len(windows)
    X_perturbed = np.tile(X_sample, (len(masks), 1, 1))
    for channel in range(n_channels):
        for window_idx, (start, end) in enumerate(windows):
            # mask columns run channel-major, matching the documented feature order
            masked = masks[:, channel * n_windows + window_idx] == 0
            if masked.any():
                X_perturbed[masked, channel, start:end] = train_mean[channel, start:end]
    return X_perturbed


def compute_lime_weights(masks: NDArray[Any], kernel_width: float | None = None) -> NDArray[np.float64]:
    """Return exponential L2 kernel weights relative to the all-ones mask.

    Parameters
    ----------
    masks : ndarray of shape (n_perturbations, n_features)
        Binary interpretable mask matrix.
    kernel_width : float, default=None
        Kernel width. None uses ``sqrt(n_features) * LIME_KERNEL_SCALE``.

    Returns
    -------
    ndarray of shape (n_perturbations,)
        Non-negative sample weights ``sqrt(exp(-d^2 / kernel_width^2))``.

    Notes
    -----
    Kernel and default width follow the tabular explainer of the lime package,
    https://github.com/marcotcr/lime.

    References
    ----------
    Ribeiro, M. T., Singh, S., & Guestrin, C. (2016). "Why should I trust you?":
    Explaining the predictions of any classifier. KDD.
    """
    masks_arr = np.asarray(masks, dtype=np.float64)
    n_features = masks_arr.shape[1]
    width = float(np.sqrt(n_features) * LIME_KERNEL_SCALE) if kernel_width is None else kernel_width
    distances_sq = np.sum((1.0 - masks_arr) ** 2, axis=1)
    return np.asarray(np.sqrt(np.exp(-distances_sq / (width**2))), dtype=np.float64)


def explain_sample_lime(
    X_sample: NDArray[Any],
    predict_fn: PredictFn,
    windows: Sequence[tuple[int, int]],
    n_perturbations: int,
    class_idx: int,
    train_mean: NDArray[Any],
    rng: np.random.Generator | None = None,
    alpha: float = LIME_RIDGE_ALPHA,
) -> NDArray[np.float64]:
    """Fit a weighted Ridge surrogate over joint ``(channel, window)`` masks.

    Parameters
    ----------
    X_sample : ndarray of shape (n_channels, n_timepoints)
        Single transformed instance.
    predict_fn : callable
        Maps ``(batch, n_channels, n_timepoints)`` to class scores
        ``(batch, n_classes)``.
    windows : sequence of tuple of (int, int)
        Non-overlapping window intervals ``(start, end)``.
    n_perturbations : int
        Number of perturbations per instance.
    class_idx : int
        Target class index.
    train_mean : ndarray of shape (n_channels, n_timepoints)
        Channel-wise training mean in the same transformed space.
    rng : numpy.random.Generator, default=None
        Random generator. None initializes ``default_rng(RANDOM_STATE)``.
    alpha : float, default=LIME_RIDGE_ALPHA
        L2 penalty of ``Ridge``.

    Returns
    -------
    ndarray of shape (n_channels, len(windows))
        Ridge coefficients per channel and window.
    """
    generator = np.random.default_rng(RANDOM_STATE) if rng is None else rng
    masks = make_lime_masks(n_perturbations, X_sample.shape[0] * len(windows), generator)
    X_perturbed = perturb_multivariate_windows(X_sample, windows, masks, train_mean)
    predictions = np.asarray(predict_fn(X_perturbed), dtype=np.float64)
    weights = compute_lime_weights(masks)
    surrogate = Ridge(alpha=alpha)
    surrogate.fit(masks, predictions[:, class_idx], sample_weight=weights)
    return np.asarray(surrogate.coef_, dtype=np.float64).reshape(X_sample.shape[0], len(windows))
