from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from models.hydra.monster_ridge import (
    FLOAT32_EPS,
    MONSTER_VAL_FRACTION,
    SCALER_EPS_FACTOR,
    MonsterRidgeClassifier,
    binarize,
    monster_lambdas,
    stratified_split,
)

CHANNELS = 3


MAX_VAL_SIZE = 40


CLASS_COUNTS = {10: 90, 20: 60, 30: 50}


CLASS_OFFSET = 0.8


COEF_TOL = 2e-3


STREAMING_TIMEPOINTS = 16


class FlattenTransform:
    def __init__(self, n_timepoints: int, n_channels: int = CHANNELS) -> None:
        self.num_features = n_channels * n_timepoints

    def __call__(self, x_block: np.ndarray) -> Any:
        import torch

        return torch.as_tensor(np.asarray(x_block, dtype=np.float32).reshape(len(x_block), -1))


def make_xy(n_timepoints: int, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    y = np.concatenate([np.full(count, label, dtype=np.int64) for label, count in CLASS_COUNTS.items()])
    X = rng.normal(0.0, 1.0, (len(y), CHANNELS, n_timepoints)).astype(np.float32)
    for position, label in enumerate(CLASS_COUNTS):
        X[y == label] += CLASS_OFFSET * float(position)
    order = rng.permutation(len(y))
    return X[order], y[order]


def fit_head(X: np.ndarray, y: np.ndarray, n_timepoints: int, batch_rows: int) -> MonsterRidgeClassifier:
    head = MonsterRidgeClassifier(
        FlattenTransform(n_timepoints), batch_rows=batch_rows, max_val_size=MAX_VAL_SIZE, device="cpu"
    )
    return head.fit(X, y)


def test_chunked_prediction_equals_unchunked():
    X, y = make_xy(STREAMING_TIMEPOINTS, seed=8)
    head = fit_head(X, y, STREAMING_TIMEPOINTS, batch_rows=len(X))
    unchunked = head.decision_function(X)
    head.batch_rows = 13
    chunked = head.decision_function(X)
    assert np.array_equal(unchunked, chunked)


def balanced_weights(y: np.ndarray) -> np.ndarray:
    classes, counts = np.unique(y, return_counts=True)
    per_class = len(y) / (len(classes) * counts)
    return per_class[np.searchsorted(classes, y)]


def test_weighted_accumulation_matches_a_direct_weighted_solve():
    import torch

    X, y = make_xy(STREAMING_TIMEPOINTS, seed=15)
    head = MonsterRidgeClassifier(
        FlattenTransform(STREAMING_TIMEPOINTS),
        batch_rows=17,
        max_val_size=MAX_VAL_SIZE,
        device="cpu",
        class_weight="balanced",
    ).fit(X, y)

    classes = np.unique(y)
    y_index = np.searchsorted(classes, y)
    weights = torch.as_tensor(balanced_weights(y), dtype=torch.float32)
    val_size = min(int(len(X) * MONSTER_VAL_FRACTION), MAX_VAL_SIZE)
    train_idx, val_idx = stratified_split(y_index, val_size, head.random_state)
    train_idx, val_idx = np.sort(train_idx), np.sort(val_idx)

    features = FlattenTransform(STREAMING_TIMEPOINTS)(X)
    root_w = weights[train_idx].sqrt()[:, None]
    mean_x, std_x = head.x_scaler_.mean_, head.x_scaler_.std_ + FLOAT32_EPS * SCALER_EPS_FACTOR
    x_scaled = ((features[train_idx] - mean_x) / std_x) * root_w
    y_train = (binarize(y_index[train_idx], len(classes), "cpu") - head.y_scaler_.mean_) * root_w
    xtx, xty = x_scaled.T @ x_scaled, x_scaled.T @ y_train

    singvals_sq, v_mat = torch.linalg.eigh(xtx)
    singvals_sq = singvals_sq.clip(FLOAT32_EPS)
    x_val = (features[val_idx] - mean_x) / std_x
    y_val = torch.as_tensor(y_index[val_idx], dtype=torch.int64)

    best_error, expected, expected_lambda = np.inf, None, np.nan
    for lambda_ in monster_lambdas() * np.sqrt(len(train_idx)):
        coefficients = ((v_mat * (1 / (singvals_sq + lambda_))) @ v_mat.T) @ xty
        predicted = ((x_val @ coefficients) + head.y_scaler_.mean_).argmax(-1)
        error = head.selection_error(y_val, predicted, len(classes))
        if error < best_error:
            best_error, expected, expected_lambda = error, coefficients.clone(), float(lambda_)

    assert head.alpha_ == pytest.approx(expected_lambda, rel=1e-6)
    assert np.allclose(head.B.numpy(), expected.numpy(), rtol=COEF_TOL, atol=COEF_TOL)
