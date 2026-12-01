from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import Ridge

from lib.xai import (
    MAX_INSTANCES_PER_CLASS,
    N_LIME_PERTURBATIONS,
    WINDOW_WIDTH,
    compute_lime_weights,
    lime_attribution,
    load_attributions,
    occlusion_attribution,
    phase_shares,
    save_attributions,
    select_instances,
    summarize_phase_shares,
    window_attribution,
    window_mask,
)


def test_window_mask_partitions_pad_and_main_lengths() -> None:
    pad_windows = window_mask(800)
    main_windows = window_mask(550)

    assert WINDOW_WIDTH == 25
    assert len(pad_windows) == 32
    assert pad_windows[0] == (0, 25)
    assert pad_windows[-1] == (775, 800)
    assert len(main_windows) == 22
    assert main_windows[0] == (0, 25)
    assert main_windows[-1] == (525, 550)


def test_window_mask_rejects_invalid_lengths() -> None:
    with pytest.raises(ValueError):
        window_mask(801)
    with pytest.raises(ValueError):
        window_mask(0)
    with pytest.raises(ValueError):
        window_mask(100, width=0)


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
    # Perturbation 1 replaces channel 0, window [0, 25) with train_mean and leaves the rest untouched.
    np.testing.assert_allclose(batches_seen[0][1, 0, :25], train_mean[0, :25])
    np.testing.assert_allclose(batches_seen[0][1, 0, 25:], X[0, 0, 25:])
    np.testing.assert_allclose(batches_seen[0][1, 1:], X[0, 1:])

    x_means = X.reshape(2, n_channels, 2, width).mean(axis=3)
    m_means = train_mean.reshape(n_channels, 2, width).mean(axis=2)
    expected_c0 = (x_means[0] - m_means) * weights
    expected_c1 = (x_means[1] - m_means) * (-weights)
    np.testing.assert_allclose(attr[0], expected_c0)
    np.testing.assert_allclose(attr[1], expected_c1)


def test_compute_lime_weights_matches_exponential_l2_kernel() -> None:
    masks = np.array(
        [
            [1.0, 1.0, 1.0, 1.0],
            [0.0, 1.0, 1.0, 1.0],
            [0.0, 0.0, 0.0, 0.0],
        ]
    )
    weights = compute_lime_weights(masks)

    kernel_width_sq = 4 * (0.75**2)
    expected = np.array(
        [
            1.0,
            np.sqrt(np.exp(-1.0 / kernel_width_sq)),
            np.sqrt(np.exp(-4.0 / kernel_width_sq)),
        ]
    )
    np.testing.assert_allclose(weights, expected)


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

    # Recover observed binary masks directly from which windows kept sample vs train_mean.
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


def test_window_attribution_dispatches_and_rejects_unknown_method() -> None:
    X = np.ones((1, 3, 25))
    train_mean = np.zeros((3, 25))

    def predict(batch: np.ndarray) -> np.ndarray:
        return np.column_stack([batch.mean(axis=(1, 2)), np.zeros(len(batch))])

    occ = window_attribution("occlusion", X, np.array([0]), predict, train_mean, width=25)
    lime = window_attribution("lime", X, np.array([0]), predict, train_mean, width=25, n_perturbations=40, seed=0)

    assert occ.shape == (1, 3, 1)
    assert lime.shape == (1, 3, 1)
    with pytest.raises(ValueError, match="Unknown method"):
        window_attribution("gradcam", X, np.array([0]), predict, train_mean)


def test_select_instances_caps_per_class_respects_eligible_and_sorts() -> None:
    assert MAX_INSTANCES_PER_CLASS == 200
    y_true = np.array([0, 0, 0, 0, 1, 1, 2, 2, 2])
    y_pred = np.array([0, 0, 1, 0, 1, 0, 2, 2, 2])
    eligible = np.array([True, False, True, True, True, True, True, True, True])

    selected = select_instances(y_true, y_pred, max_per_class=2, seed=42, eligible=eligible)

    assert np.array_equal(selected, np.sort(selected))
    assert set(selected).issubset({0, 3, 4, 6, 7, 8})
    assert len(selected[y_true[selected] == 0]) == 2
    assert len(selected[y_true[selected] == 1]) == 1
    assert len(selected[y_true[selected] == 2]) == 2


def test_phase_shares_and_summarize_match_pad_and_main_geometry() -> None:
    pad_windows = window_mask(800)
    main_windows = window_mask(550)
    uniform_pad = phase_shares(np.ones((1, 1, len(pad_windows))), pad_windows, time_offset=0)
    uniform_main = phase_shares(np.ones((1, 1, len(main_windows))), main_windows, time_offset=100)

    assert uniform_pad == pytest.approx(
        {"PRE": 4 / 32, "MAIN": 22 / 32, "POST": 6 / 32, "PRE|MAIN": 2 / 32, "MAIN|POST": 2 / 32}
    )
    assert uniform_main == pytest.approx(
        {"PRE": 0.0, "MAIN": 1.0, "POST": 0.0, "PRE|MAIN": 1 / 22, "MAIN|POST": 1 / 22}
    )

    pad_attr = np.zeros((2, 3, len(pad_windows)))
    pad_attr[0, 1, 3] = -2.0  # [75, 100): PRE and PRE|MAIN
    pad_attr[1, 0, 4] = 6.0  # [100, 125): MAIN and PRE|MAIN
    pad_attr[1, 2, 30] = 2.0  # [750, 775): POST
    assert phase_shares(pad_attr, pad_windows, time_offset=0) == pytest.approx(
        {"PRE": 0.2, "MAIN": 0.6, "POST": 0.2, "PRE|MAIN": 0.8, "MAIN|POST": 0.0}
    )

    summary = summarize_phase_shares(
        {
            "pad_global_z": {
                "occlusion": {
                    "attribution": pad_attr,
                    "classes": np.array([0, 1]),
                    "windows": np.asarray(pad_windows),
                }
            },
            "main_global_z": {
                "occlusion": {
                    "attribution": np.ones((1, 3, len(main_windows))),
                    "classes": np.array([0]),
                    "windows": np.asarray(main_windows),
                }
            },
        },
        class_names=["OK", "Burnt Spot"],
    )
    uniform_rows = summary[summary["method"] == "uniform"].set_index("pipeline")
    assert pd.isna(uniform_rows.loc["pad_global_z", "n"])
    assert uniform_rows.loc["main_global_z", "MAIN"] == pytest.approx(1.0)
    assert summary[(summary["pipeline"] == "pad_global_z") & (summary["quality_class"] == "OK")].iloc[0][
        "PRE"
    ] == pytest.approx(1.0)


def test_save_and_load_attributions_roundtrip(tmp_path: Path) -> None:
    path = tmp_path / "attr.npz"
    attr = np.arange(12, dtype=np.float64).reshape(2, 3, 2)
    indices = np.array([4, 9])
    classes = np.array([1, 2])
    windows = [(0, 25), (25, 50)]

    save_attributions(path, "occlusion", attr, indices, classes, windows)
    loaded = load_attributions(path)

    assert loaded["method"] == "occlusion"
    np.testing.assert_allclose(loaded["attribution"], attr)
    np.testing.assert_array_equal(loaded["indices"], indices)
    np.testing.assert_array_equal(loaded["classes"], classes)
    np.testing.assert_array_equal(loaded["windows"], np.asarray(windows))
