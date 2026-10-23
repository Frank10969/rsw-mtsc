from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from models.hydra.monster_ridge import (
    FLOAT32_EPS,
    MONSTER_VAL_FRACTION,
    SCALER_EPS_FACTOR,
    MonsterRidgeClassifier,
    StreamingScaler,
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


DENSE_TIMEPOINTS = 512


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


def reference_solve(
    features: Any, y_index: np.ndarray, n_classes: int, train_idx: np.ndarray, val_idx: np.ndarray, stats: Any
) -> tuple[Any, float]:
    import torch

    mean_x, std_x, mean_y = stats
    x_scaled = (features[train_idx] - mean_x) / std_x
    y_train = binarize(y_index[train_idx], n_classes, "cpu")
    xtx = x_scaled.T @ x_scaled
    xty = x_scaled.T @ (y_train - mean_y)

    singvals_sq, v_mat = torch.linalg.eigh(xtx)
    singvals_sq = singvals_sq.clip(FLOAT32_EPS)

    x_val = (features[val_idx] - mean_x) / std_x
    y_val = torch.as_tensor(y_index[val_idx], dtype=torch.int64)

    best_error, best_coefficients, best_lambda = np.inf, None, np.nan
    for lambda_ in monster_lambdas() * np.sqrt(len(train_idx)):
        coefficients = ((v_mat * (1 / (singvals_sq + lambda_))) @ v_mat.T) @ xty
        error = float((y_val != ((x_val @ coefficients) + mean_y).argmax(-1)).float().mean())
        if error < best_error:
            best_error, best_coefficients, best_lambda = error, coefficients.clone(), float(lambda_)
    return best_coefficients, best_lambda


def compare_against_reference(X: np.ndarray, y: np.ndarray, batch_rows: int) -> None:
    head = fit_head(X, y, STREAMING_TIMEPOINTS, batch_rows=batch_rows)
    classes = np.unique(y)
    y_index = np.searchsorted(classes, y)
    val_size = min(int(len(X) * MONSTER_VAL_FRACTION), MAX_VAL_SIZE)
    train_idx, val_idx = stratified_split(y_index, val_size, head.random_state)
    stats = (head.x_scaler_.mean_, head.x_scaler_.std_ + FLOAT32_EPS * SCALER_EPS_FACTOR, head.y_scaler_.mean_)
    expected, expected_lambda = reference_solve(
        FlattenTransform(STREAMING_TIMEPOINTS)(X), y_index, len(classes), np.sort(train_idx), np.sort(val_idx), stats
    )
    assert head.alpha_ == pytest.approx(expected_lambda, rel=1e-6)
    assert np.allclose(head.B.numpy(), expected.numpy(), rtol=COEF_TOL, atol=COEF_TOL)


def test_binarize_writes_exactly_one_plus_one_per_row():
    encoded = binarize(np.array([0, 1, 2, 1]), 3, "cpu").numpy()
    assert set(np.unique(encoded)) == {-1.0, 1.0}
    assert (encoded == 1.0).sum(axis=1).tolist() == [1, 1, 1, 1]
    assert np.argmax(encoded, axis=1).tolist() == [0, 1, 2, 1]


def test_stratified_split_keeps_at_least_one_of_every_class():
    y_index = np.concatenate([np.zeros(990, dtype=np.int64), np.ones(10, dtype=np.int64)])
    train_idx, val_idx = stratified_split(y_index, 20, seed=0)
    assert (y_index[val_idx] == 1).sum() >= 1
    assert set(np.concatenate([train_idx, val_idx])) == set(range(len(y_index)))
    assert len(np.intersect1d(train_idx, val_idx)) == 0


def test_single_block_accumulation_matches_direct_solve():
    X, y = make_xy(STREAMING_TIMEPOINTS, seed=1)
    compare_against_reference(X, y, batch_rows=len(X))


def test_multi_block_accumulation_matches_direct_solve():
    X, y = make_xy(STREAMING_TIMEPOINTS, seed=1)
    compare_against_reference(X, y, batch_rows=17)


def test_streaming_branch_is_taken_when_rows_exceed_features():
    X, y = make_xy(STREAMING_TIMEPOINTS, seed=2)
    head = fit_head(X, y, STREAMING_TIMEPOINTS, batch_rows=64)
    assert head.branch_ == "streaming"


def test_dense_branch_is_taken_when_features_exceed_rows():
    X, y = make_xy(DENSE_TIMEPOINTS, seed=3)
    head = fit_head(X, y, DENSE_TIMEPOINTS, batch_rows=64)
    assert head.branch_ == "dense"
    assert np.isfinite(head.alpha_)
    assert (head.predict(X) == y).mean() > 0.9


def test_dense_branch_is_block_size_independent():
    X, y = make_xy(DENSE_TIMEPOINTS, seed=4)
    one_block = fit_head(X, y, DENSE_TIMEPOINTS, batch_rows=len(X))
    many_blocks = fit_head(X, y, DENSE_TIMEPOINTS, batch_rows=32)
    assert one_block.alpha_ == many_blocks.alpha_
    assert np.allclose(one_block.B.numpy(), many_blocks.B.numpy(), rtol=1e-4, atol=1e-4)


def test_streaming_branch_depends_on_block_size():
    X, y = make_xy(STREAMING_TIMEPOINTS, seed=5)
    one_block = fit_head(X, y, STREAMING_TIMEPOINTS, batch_rows=len(X))
    many_blocks = fit_head(X, y, STREAMING_TIMEPOINTS, batch_rows=17)
    drift = np.abs(one_block.B.numpy() - many_blocks.B.numpy()).max() / np.abs(one_block.B.numpy()).max()
    assert drift > 0
    assert drift < 0.05


def test_scaler_mean_is_exact_regardless_of_block_size():
    import torch

    rng = np.random.default_rng(6)
    data = torch.as_tensor(rng.normal(size=(240, 7)).astype(np.float32))
    for block in (240, 60, 16, 7):
        scaler = StreamingScaler()
        for start in range(0, len(data), block):
            scaler.partial_fit(data[start : start + block])
        assert np.allclose(scaler.mean_.numpy(), data.mean(0).numpy(), rtol=1e-5, atol=1e-5)


def test_scaler_std_is_the_running_mean_of_block_stds():
    import torch

    rng = np.random.default_rng(7)
    data = torch.as_tensor(rng.normal(size=(240, 7)).astype(np.float32))
    one_block = StreamingScaler()
    one_block.partial_fit(data)
    many_blocks = StreamingScaler()
    for start in range(0, len(data), 16):
        many_blocks.partial_fit(data[start : start + 16])

    assert np.allclose(one_block.std_.numpy(), data.std(0).numpy(), rtol=1e-5, atol=1e-5)
    assert not np.allclose(many_blocks.std_.numpy(), one_block.std_.numpy(), rtol=1e-3, atol=1e-3)


def test_chunked_prediction_equals_unchunked():
    X, y = make_xy(STREAMING_TIMEPOINTS, seed=8)
    head = fit_head(X, y, STREAMING_TIMEPOINTS, batch_rows=len(X))
    unchunked = head.decision_function(X)
    head.batch_rows = 13
    chunked = head.decision_function(X)
    assert np.array_equal(unchunked, chunked)


def test_decision_function_shape_and_predict_is_its_argmax():
    X, y = make_xy(STREAMING_TIMEPOINTS, seed=9)
    head = fit_head(X, y, STREAMING_TIMEPOINTS, batch_rows=64)
    scores = head.decision_function(X)
    assert scores.shape == (len(X), len(head.classes_))
    assert np.array_equal(head.predict(X), head.classes_[np.argmax(scores, axis=1)])


def test_predict_returns_original_labels_not_indices():
    X, y = make_xy(STREAMING_TIMEPOINTS, seed=10)
    head = fit_head(X, y, STREAMING_TIMEPOINTS, batch_rows=64)
    assert set(np.unique(head.predict(X))).issubset(set(CLASS_COUNTS))
    assert head.classes_.tolist() == sorted(CLASS_COUNTS)


def balanced_weights(y: np.ndarray) -> np.ndarray:
    classes, counts = np.unique(y, return_counts=True)
    per_class = len(y) / (len(classes) * counts)
    return per_class[np.searchsorted(classes, y)]


def test_row_weights_match_sklearns_balanced_definition():
    from sklearn.utils.class_weight import compute_sample_weight

    _, y = make_xy(STREAMING_TIMEPOINTS, seed=11)
    head = MonsterRidgeClassifier(FlattenTransform(STREAMING_TIMEPOINTS), device="cpu", class_weight="balanced")
    y_index = np.searchsorted(np.unique(y), y)
    assert np.allclose(head.row_weights(y_index, 3), compute_sample_weight("balanced", y))


def test_unweighted_head_matches_the_default():
    X, y = make_xy(STREAMING_TIMEPOINTS, seed=12)
    explicit_none = MonsterRidgeClassifier(
        FlattenTransform(STREAMING_TIMEPOINTS),
        batch_rows=64,
        max_val_size=MAX_VAL_SIZE,
        device="cpu",
        class_weight=None,
    ).fit(X, y)
    default = fit_head(X, y, STREAMING_TIMEPOINTS, batch_rows=64)
    assert explicit_none.alpha_ == default.alpha_
    assert np.array_equal(explicit_none.B.numpy(), default.B.numpy())


def test_weighting_changes_the_streaming_model_on_skewed_data():
    X, y = make_xy(STREAMING_TIMEPOINTS, seed=13)
    unweighted = fit_head(X, y, STREAMING_TIMEPOINTS, batch_rows=64)
    weighted = MonsterRidgeClassifier(
        FlattenTransform(STREAMING_TIMEPOINTS),
        batch_rows=64,
        max_val_size=MAX_VAL_SIZE,
        device="cpu",
        class_weight="balanced",
    ).fit(X, y)
    assert not np.allclose(unweighted.B.numpy(), weighted.B.numpy(), rtol=1e-4, atol=1e-4)


def test_weighting_reaches_the_dense_branch():
    X, y = make_xy(DENSE_TIMEPOINTS, seed=13)
    unweighted = fit_head(X, y, DENSE_TIMEPOINTS, batch_rows=64)
    weighted = MonsterRidgeClassifier(
        FlattenTransform(DENSE_TIMEPOINTS),
        batch_rows=64,
        max_val_size=MAX_VAL_SIZE,
        device="cpu",
        class_weight="balanced",
    ).fit(X, y)
    assert unweighted.branch_ == weighted.branch_ == "dense"
    assert not np.allclose(unweighted.x_scaler_.mean_.numpy(), weighted.x_scaler_.mean_.numpy())


def test_balanced_data_yields_unit_weights_and_an_unchanged_centre():
    rng = np.random.default_rng(14)
    y = np.concatenate([np.full(60, label, dtype=np.int64) for label in (0, 1, 2)])
    X = rng.normal(0.0, 1.0, (len(y), CHANNELS, STREAMING_TIMEPOINTS)).astype(np.float32)
    for label in (0, 1, 2):
        X[y == label] += CLASS_OFFSET * float(label)
    order = rng.permutation(len(y))
    X, y = X[order], y[order]

    assert np.allclose(balanced_weights(y), 1.0)
    unweighted = fit_head(X, y, STREAMING_TIMEPOINTS, batch_rows=64)
    weighted = MonsterRidgeClassifier(
        FlattenTransform(STREAMING_TIMEPOINTS),
        batch_rows=64,
        max_val_size=MAX_VAL_SIZE,
        device="cpu",
        class_weight="balanced",
    ).fit(X, y)
    assert np.allclose(unweighted.x_scaler_.mean_.numpy(), weighted.x_scaler_.mean_.numpy(), rtol=1e-4, atol=1e-4)
    assert weighted.x_scaler_.weight_sum_ == pytest.approx(unweighted.x_scaler_.weight_sum_)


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


def test_balanced_selection_error_weights_classes_equally():
    import torch

    y_true = torch.tensor([0] * 90 + [1] * 10)
    predicted = torch.tensor([0] * 90 + [0] * 10)
    unweighted = MonsterRidgeClassifier(FlattenTransform(8), device="cpu")
    weighted = MonsterRidgeClassifier(FlattenTransform(8), device="cpu", class_weight="balanced")
    assert unweighted.selection_error(y_true, predicted, 2) == pytest.approx(0.10)
    assert weighted.selection_error(y_true, predicted, 2) == pytest.approx(0.50)


def test_unsupported_class_weight_is_rejected():
    X, y = make_xy(STREAMING_TIMEPOINTS, seed=16)
    head = MonsterRidgeClassifier(FlattenTransform(STREAMING_TIMEPOINTS), device="cpu", class_weight="magic")
    with pytest.raises(ValueError, match="not supported"):
        head.fit(X, y)
