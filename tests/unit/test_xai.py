from __future__ import annotations

import numpy as np
from sklearn.linear_model import Ridge

from lib.xai import (
    N_LIME_PERTURBATIONS,
    lime_attribution,
    occlusion_attribution,
)


def test_occlusion_attribution_replaces_one_window_with_train_mean() -> None:
    n_channels, n_timepoints, width = 3, 50, 25
    X = np.arange(2 * n_channels * n_timepoints, dtype=np.float64).reshape(2, n_channels, n_timepoints)
    train_mean = np.full((n_channels, n_timepoints), 10.0)
    weights = np.array(
        [
            [1.0, 2.0],
            [-0.5, 0.25],
            [0.1, -0.3],
        ]
    )
    batches_seen: list[np.ndarray] = []

    def linear_predictor(batch: np.ndarray) -> np.ndarray:
        batches_seen.append(batch.copy())
        window_means = batch.reshape(len(batch), n_channels, 2, width).mean(axis=3)
        score_c0 = np.einsum("ncw,cw->n", window_means, weights)
        score_c1 = -score_c0
        return np.column_stack([score_c0, score_c1])

    classes = np.array([0, 1])
    attr = occlusion_attribution(X, classes, linear_predictor, train_mean, width=width)

    assert attr.shape == (2, n_channels, 2)
    assert len(batches_seen) == 2
    assert batches_seen[0].shape == (1 + n_channels * 2, n_channels, n_timepoints)
    np.testing.assert_allclose(batches_seen[0][0], X[0])
    np.testing.assert_allclose(batches_seen[0][1, 0, :25], train_mean[0, :25])
    np.testing.assert_allclose(batches_seen[0][1, 0, 25:], X[0, 0, 25:])
    np.testing.assert_allclose(batches_seen[0][1, 1:], X[0, 1:])

    x_means = X.reshape(2, n_channels, 2, width).mean(axis=3)
    m_means = train_mean.reshape(n_channels, 2, width).mean(axis=2)
    expected_c0 = (x_means[0] - m_means) * weights
    expected_c1 = (x_means[1] - m_means) * (-weights)
    np.testing.assert_allclose(attr[0], expected_c0)
    np.testing.assert_allclose(attr[1], expected_c1)


def test_lime_attribution_includes_original_uses_train_mean_and_fits_ridge() -> None:
    assert N_LIME_PERTURBATIONS == 1000
    n_channels, n_timepoints, width, n_perturbations = 3, 50, 25, 120
    rng = np.random.default_rng(7)
    X = rng.normal(loc=2.0, scale=0.5, size=(1, n_channels, n_timepoints))
    train_mean = np.zeros((n_channels, n_timepoints))
    weights_true = np.array(
        [
            [3.0, -1.0],
            [0.2, 0.0],
            [0.0, 0.5],
        ]
    )
    observed_batches: list[np.ndarray] = []

    def linear_predictor(batch: np.ndarray) -> np.ndarray:
        observed_batches.append(batch.copy())
        window_means = batch.reshape(len(batch), n_channels, 2, width).mean(axis=3)
        score = np.einsum("ncw,cw->n", window_means, weights_true)
        return np.column_stack([score, 1.0 - score])

    attr = lime_attribution(
        X,
        np.array([0]),
        linear_predictor,
        train_mean,
        width=width,
        n_perturbations=n_perturbations,
        seed=42,
    )

    assert attr.shape == (1, n_channels, 2)
    batch = observed_batches[0]
    assert batch.shape == (n_perturbations, n_channels, n_timepoints)
    np.testing.assert_allclose(batch[0], X[0])

    reconstructed = np.empty((n_perturbations, n_channels * 2), dtype=np.float64)
    for ch in range(n_channels):
        for w_idx, (s, e) in enumerate([(0, 25), (25, 50)]):
            kept = np.all(np.isclose(batch[:, ch, s:e], X[0, ch, s:e]), axis=1)
            replaced = np.all(np.isclose(batch[:, ch, s:e], train_mean[ch, s:e]), axis=1)
            assert np.all(kept | replaced)
            reconstructed[:, ch * 2 + w_idx] = kept.astype(np.float64)

    assert np.all(reconstructed[0] == 1.0)
    assert 0.35 < reconstructed[1:].mean() < 0.65
    y_scores = linear_predictor(batch)[:, 0]
    kw = np.sqrt(n_channels * 2) * 0.75
    d_sq = ((1.0 - reconstructed) ** 2).sum(axis=1)
    ridge = Ridge(alpha=1.0).fit(reconstructed, y_scores, sample_weight=np.sqrt(np.exp(-d_sq / kw**2)))
    np.testing.assert_allclose(attr[0], ridge.coef_.reshape(n_channels, 2))
    assert np.unravel_index(np.argmax(np.abs(attr[0])), attr[0].shape) == (0, 0)
