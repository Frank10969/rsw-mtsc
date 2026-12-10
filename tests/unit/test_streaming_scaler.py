from __future__ import annotations

import numpy as np
import pytest
import torch

from models.hydra.monster_ridge import FLOAT32_EPS, SCALER_EPS_FACTOR, StreamingScaler

N_ROWS = 9
N_FEATURES = 4
BLOCK_ROWS = (5, 4)
TOLERANCE = {"rtol": 1e-5, "atol": 1e-6}


@pytest.fixture
def rows() -> torch.Tensor:
    rng = np.random.default_rng(0)
    return torch.as_tensor(rng.normal(2.0, 3.0, (N_ROWS, N_FEATURES)).astype(np.float32))


@pytest.fixture
def weights() -> torch.Tensor:
    return torch.as_tensor(np.linspace(0.5, 2.5, N_ROWS).astype(np.float32))


def blocks_of(rows: torch.Tensor) -> list[torch.Tensor]:
    return list(torch.split(rows, BLOCK_ROWS))


def test_unweighted_blocks_give_the_pooled_mean_and_the_size_weighted_mean_of_block_stds(rows: torch.Tensor) -> None:
    scaler = StreamingScaler()

    for block in blocks_of(rows):
        scaler.partial_fit(block)

    expected_std = sum(block.std(0) * len(block) for block in blocks_of(rows)) / N_ROWS
    torch.testing.assert_close(scaler.mean_, rows.mean(0), **TOLERANCE)
    torch.testing.assert_close(scaler.std_, expected_std, **TOLERANCE)
    assert scaler.count_ == N_ROWS
    assert scaler.weight_sum_ == float(N_ROWS)


def test_weighted_blocks_give_the_weighted_mean_and_an_unweighted_std(
    rows: torch.Tensor, weights: torch.Tensor
) -> None:
    scaler = StreamingScaler()

    for block, block_weights in zip(blocks_of(rows), torch.split(weights, BLOCK_ROWS), strict=True):
        scaler.partial_fit(block, block_weights)

    expected_mean = (rows * weights[:, None]).sum(0) / weights.sum()
    expected_std = sum(block.std(0) * len(block) for block in blocks_of(rows)) / N_ROWS
    torch.testing.assert_close(scaler.mean_, expected_mean, **TOLERANCE)
    torch.testing.assert_close(scaler.std_, expected_std, **TOLERANCE)
    assert scaler.count_ == N_ROWS
    assert scaler.weight_sum_ == pytest.approx(float(weights.sum()))


def test_fit_without_weights_uses_the_plain_mean_and_std(rows: torch.Tensor) -> None:
    scaler = StreamingScaler()

    scaler.fit(rows)

    torch.testing.assert_close(scaler.mean_, rows.mean(0), **TOLERANCE)
    torch.testing.assert_close(scaler.std_, rows.std(0), **TOLERANCE)
    assert scaler.count_ == N_ROWS
    assert scaler.weight_sum_ == float(N_ROWS)


def test_fit_with_weights_weights_only_the_mean(rows: torch.Tensor, weights: torch.Tensor) -> None:
    scaler = StreamingScaler()

    scaler.fit(rows, weights)

    torch.testing.assert_close(scaler.mean_, (rows * weights[:, None]).sum(0) / weights.sum(), **TOLERANCE)
    torch.testing.assert_close(scaler.std_, rows.std(0), **TOLERANCE)
    assert scaler.count_ == N_ROWS
    assert scaler.weight_sum_ == pytest.approx(float(weights.sum()))


@pytest.mark.parametrize("use_weights", [False, True])
def test_one_block_fit_matches_partial_fit_on_a_fresh_scaler(
    rows: torch.Tensor, weights: torch.Tensor, use_weights: bool
) -> None:
    given = weights if use_weights else None
    fitted, streamed = StreamingScaler(), StreamingScaler()

    fitted.fit(rows, given)
    streamed.partial_fit(rows, given)

    torch.testing.assert_close(fitted.mean_, streamed.mean_, **TOLERANCE)
    torch.testing.assert_close(fitted.std_, streamed.std_, **TOLERANCE)
    assert fitted.count_ == streamed.count_
    assert fitted.weight_sum_ == pytest.approx(streamed.weight_sum_)


@pytest.mark.filterwarnings("ignore:.*degrees of freedom is <= 0")
def test_a_single_row_gives_zero_std_when_streamed_and_nan_when_fitted(rows: torch.Tensor) -> None:
    single = rows[:1]
    fitted, streamed = StreamingScaler(), StreamingScaler()

    fitted.fit(single)
    streamed.partial_fit(single)

    torch.testing.assert_close(fitted.mean_, single[0])
    torch.testing.assert_close(streamed.mean_, single[0])
    assert torch.isnan(fitted.std_).all()
    assert torch.equal(streamed.std_, torch.zeros(N_FEATURES))
    assert fitted.count_ == streamed.count_ == 1


def test_scale_centers_and_divides_by_the_std_plus_eps_only_with_std(rows: torch.Tensor) -> None:
    with_std, mean_only = StreamingScaler(), StreamingScaler(with_std=False)
    with_std.fit(rows)
    mean_only.fit(rows)

    eps = FLOAT32_EPS * SCALER_EPS_FACTOR
    torch.testing.assert_close(with_std.scale(rows), (rows - rows.mean(0)) / (rows.std(0) + eps), **TOLERANCE)
    torch.testing.assert_close(mean_only.scale(rows), rows - rows.mean(0), **TOLERANCE)
