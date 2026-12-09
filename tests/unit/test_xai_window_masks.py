from __future__ import annotations

import numpy as np
import pytest

from lib.constants import PHASE_BOUNDARIES
from lib.xai import (
    REGION_BOUNDARIES,
    WINDOW_WIDTH,
    lime_attribution,
    make_lime_masks,
    occlusion_attribution,
    phase_shares,
    window_mask,
)

WIDTH = 25
N_CHANNELS = 2
N_TIMEPOINTS = 75
N_WINDOWS = N_TIMEPOINTS // WIDTH


def batch_recorder() -> tuple[list[np.ndarray], object]:
    seen: list[np.ndarray] = []

    def predict(batch: np.ndarray) -> np.ndarray:
        seen.append(batch.copy())
        score = batch.reshape(len(batch), -1).sum(axis=1)
        return np.column_stack([score, -score])

    return seen, predict


def sample_cases(dtype: type) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(5)
    X = rng.normal(2.0, 1.0, (2, N_CHANNELS, N_TIMEPOINTS)).astype(dtype)
    train_mean = rng.normal(-1.0, 0.5, (N_CHANNELS, N_TIMEPOINTS)).astype(dtype)
    return X, train_mean


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_occlusion_batches_drop_one_window_at_a_time_in_channel_major_order(dtype: type) -> None:
    X, train_mean = sample_cases(dtype)
    seen, predict = batch_recorder()

    occlusion_attribution(X, np.array([0, 1]), predict, train_mean, width=WIDTH)  # type: ignore[arg-type]

    windows = window_mask(N_TIMEPOINTS, WIDTH)
    for sample, batch in zip(X, seen, strict=True):
        assert batch.dtype == dtype
        assert batch.shape == (1 + N_CHANNELS * N_WINDOWS, N_CHANNELS, N_TIMEPOINTS)
        np.testing.assert_array_equal(batch[0], sample)
        for channel in range(N_CHANNELS):
            for window_idx, (start, end) in enumerate(windows):
                expected = sample.copy()
                expected[channel, start:end] = train_mean[channel, start:end]
                np.testing.assert_array_equal(batch[1 + channel * N_WINDOWS + window_idx], expected)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_lime_batches_follow_the_seeded_masks_across_cases(dtype: type) -> None:
    X, train_mean = sample_cases(dtype)
    n_perturbations, seed = 12, 3
    seen, predict = batch_recorder()

    lime_attribution(
        X,
        np.array([0, 1]),
        predict,  # type: ignore[arg-type]
        train_mean,
        width=WIDTH,
        n_perturbations=n_perturbations,
        seed=seed,
    )

    rng = np.random.default_rng(seed)
    windows = window_mask(N_TIMEPOINTS, WIDTH)
    for sample, batch in zip(X, seen, strict=True):
        masks = make_lime_masks(n_perturbations, N_CHANNELS * N_WINDOWS, rng)
        expected = np.tile(sample, (n_perturbations, 1, 1))
        for channel in range(N_CHANNELS):
            for window_idx, (start, end) in enumerate(windows):
                dropped = masks[:, channel * N_WINDOWS + window_idx] == 0
                expected[dropped, channel, start:end] = train_mean[channel, start:end]
        assert batch.dtype == dtype
        np.testing.assert_array_equal(batch, expected)


def timeline_windows() -> list[tuple[int, int]]:
    return window_mask(PHASE_BOUNDARIES["POST"][1], WINDOW_WIDTH)


def region_share(
    per_window: np.ndarray, windows: list[tuple[int, int]], offset: int, bounds: tuple[int, int]
) -> float:
    inside = [bounds[0] <= start + offset and end + offset <= bounds[1] for start, end in windows]
    return float(per_window[np.array(inside)].sum() / per_window.sum())


def test_phase_shares_split_the_absolute_attribution_by_region() -> None:
    windows = timeline_windows()
    attribution = np.random.default_rng(1).normal(size=(3, 2, len(windows)))
    per_window = np.abs(attribution).sum(axis=(0, 1))

    shares = phase_shares(attribution, windows)

    assert list(shares) == list(REGION_BOUNDARIES)
    for name, bounds in REGION_BOUNDARIES.items():
        assert shares[name] == pytest.approx(region_share(per_window, windows, 0, bounds), rel=1e-12)
        assert isinstance(shares[name], float)
    assert shares["PRE"] + shares["MAIN"] + shares["POST"] == pytest.approx(1.0)


def test_phase_shares_shift_the_windows_by_the_time_offset() -> None:
    windows = window_mask(WIDTH * 4, WIDTH)
    attribution = np.array([[[1.0, 2.0, 3.0, 4.0]]])
    per_window = np.abs(attribution).sum(axis=(0, 1))
    offset = PHASE_BOUNDARIES["PRE"][1]

    shares = phase_shares(attribution, windows, offset)

    for name, bounds in REGION_BOUNDARIES.items():
        assert shares[name] == pytest.approx(region_share(per_window, windows, offset, bounds), rel=1e-12)
    assert shares["MAIN"] == pytest.approx(1.0)
    assert shares["PRE"] == 0.0


def test_phase_shares_are_zero_without_attribution() -> None:
    windows = timeline_windows()

    shares = phase_shares(np.zeros((2, 1, len(windows))), windows)

    assert shares == dict.fromkeys(REGION_BOUNDARIES, 0.0)
