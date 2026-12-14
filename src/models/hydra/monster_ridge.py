"""Ridge classifier on streamed features with automatic penalty search.

Ported from ``models/non_deep/ridge.py`` and ``models/non_deep/utils.py`` of the MONSTER code,
https://github.com/Navidfoumani/monster/tree/accc5b5, which has no license file. The ported parts
equal ``code/ridge.py`` and ``code/utils.py`` of https://github.com/angus924/aaltd2024/tree/b6baa47,
licensed under GPL-3.0.
Modified in 2026 with balanced class weights, in-memory arrays and an estimator interface.
This file is licensed under GPL-3.0-only, see ``LICENSES/GPL-3.0-only.txt``.

References
----------
Dempster, A., Tan, C. W., Miller, L., Foumani, N. M., Schmidt, D. F., & Webb, G. I. (2024).
Highly scalable time series classification for very large datasets. AALTD 2024.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any, cast

import numpy as np
from numpy.typing import NDArray

from lib.constants import RANDOM_STATE
from lib.device import pick_torch_device
from lib.logging_setup import get_logger

logger = get_logger(__name__)

MONSTER_LAMBDA_LOW = -6
MONSTER_LAMBDA_HIGH = 6
MONSTER_LAMBDA_COUNT = 21
MONSTER_MAX_VAL_SIZE = 8_192
MONSTER_VAL_FRACTION = 0.2
SCALER_EPS_FACTOR = 10
FLOAT32_EPS = float(np.finfo(np.float32).eps)
DEFAULT_BATCH_ROWS = 8_192


def monster_lambdas() -> Any:
    """Return the log-spaced ridge penalty grid as a torch tensor."""
    import torch

    return torch.logspace(MONSTER_LAMBDA_LOW, MONSTER_LAMBDA_HIGH, MONSTER_LAMBDA_COUNT)


def stratified_split(y_index: NDArray[Any], validation_size: int, seed: int) -> tuple[NDArray[Any], NDArray[Any]]:
    """Draw a stratified validation subset of row indices.

    Parameters
    ----------
    y_index : ndarray of shape (n_samples,)
        Integer class indices.
    validation_size : int
        Target size of the validation subset. Rounding per class can change the total, and every
        class contributes at least one row.
    seed : int
        Seed of the draw.

    Returns
    -------
    train_idx : ndarray
        Sorted indices of the remaining rows.
    val_idx : ndarray
        Indices of the validation rows, grouped by class.
    """
    rng = np.random.default_rng(seed)
    labels, counts = np.unique(y_index, return_counts=True)
    per_class = ((counts / counts.sum()) * validation_size).round().clip(1).astype(np.int64)
    validation = np.zeros(per_class.sum(), dtype=np.int64)
    cursor = 0
    for position, label in enumerate(labels):
        take = int(per_class[position])
        candidates = (y_index == label).nonzero()[0]
        validation[cursor : cursor + take] = rng.choice(candidates, take, replace=False)
        cursor += take
    return np.setdiff1d(np.arange(len(y_index)), validation), validation


def binarize(y_index: NDArray[Any], n_classes: int, device: Any) -> Any:
    """Return one-vs-rest targets in {-1, +1} of shape (n_samples, n_classes)."""
    import torch

    index = torch.as_tensor(y_index, dtype=torch.long, device=device)[:, None]
    return -torch.ones(index.shape[0], n_classes, device=device).scatter(-1, index, -1)


def weighted_mean(x_block: Any, weights: Any) -> tuple[Any, float]:
    """Return the column mean of a block and its total row weight.

    Parameters
    ----------
    x_block : Tensor of shape (n_rows, n_features)
        Block of rows.
    weights : Tensor of shape (n_rows,) or None
        Row weights. None weights all rows equally.

    Returns
    -------
    mean : Tensor of shape (n_features,)
        Weighted column mean.
    weight_sum : float
        Sum of the row weights, the row count if ``weights`` is None.
    """
    if weights is None:
        return x_block.mean(0), float(x_block.shape[0])
    weight_sum = float(weights.sum())
    return (x_block * weights[:, None]).sum(0) / weight_sum, weight_sum


class StreamingScaler:
    """Column center and spread of torch tensors, fitted at once or per block.

    Parameters
    ----------
    with_std : bool, default=True
        If False, ``scale`` only subtracts the mean.

    Attributes
    ----------
    mean_ : Tensor of shape (n_features,)
        Weighted column mean.
    std_ : Tensor of shape (n_features,)
        Column standard deviation, unweighted.
    count_ : int
        Rows seen.
    weight_sum_ : float
        Sum of row weights seen.

    Notes
    -----
    ``partial_fit`` averages per-block standard deviations, weighted by block size. This
    approximates the pooled standard deviation without a second pass.
    """

    def __init__(self, with_std: bool = True) -> None:
        self.with_std = with_std
        self.mean_: Any = None
        self.std_: Any = None
        self.count_ = 0
        self.weight_sum_ = 0.0
        self.eps = FLOAT32_EPS * SCALER_EPS_FACTOR

    def partial_fit(self, x_block: Any, weights: Any = None) -> None:
        """Update mean and spread with one block of rows.

        Parameters
        ----------
        x_block : Tensor of shape (n_rows, n_features)
            Block of rows.
        weights : Tensor of shape (n_rows,), default=None
            Row weights for the mean. None weights all rows equally.
        """
        import torch

        batch_size = x_block.shape[0]
        batch_mean, block_weight = weighted_mean(x_block, weights)
        batch_std = x_block.std(0) if batch_size > 1 else torch.zeros_like(batch_mean)
        if self.mean_ is None:
            self.mean_ = torch.zeros_like(batch_mean)
            self.std_ = torch.zeros_like(batch_std)
        new_weight = self.weight_sum_ + block_weight
        new_count = self.count_ + batch_size
        self.mean_ = self.mean_ + (batch_mean - self.mean_) * (block_weight / new_weight)
        self.std_ = self.std_ + (batch_std - self.std_) * (batch_size / new_count)
        self.weight_sum_ = new_weight
        self.count_ = new_count

    def fit(self, x_all: Any, weights: Any = None) -> None:
        """Fit mean and spread on all rows at once.

        Parameters
        ----------
        x_all : Tensor of shape (n_rows, n_features)
            All rows.
        weights : Tensor of shape (n_rows,), default=None
            Row weights for the mean. None weights all rows equally.

        Notes
        -----
        Equals ``partial_fit`` on a fresh scaler, except for a single row, where the
        standard deviation is nan here and 0 in ``partial_fit``.
        """
        self.mean_, self.weight_sum_ = weighted_mean(x_all, weights)
        self.std_ = x_all.std(0)
        self.count_ = int(x_all.shape[0])

    def scale(self, x_block: Any) -> Any:
        """Center the block and, if ``with_std``, divide by the spread."""
        if not self.with_std:
            return x_block - self.mean_
        return (x_block - self.mean_) / (self.std_ + self.eps)


class MonsterRidgeClassifier:
    """Ridge classifier on streamed features with automatic penalty selection.

    Parameters
    ----------
    transform : callable
        Maps an ndarray block of raw rows to a torch tensor of shape (n_block, num_features) and
        exposes ``num_features``.
    batch_rows : int, default=DEFAULT_BATCH_ROWS
        Rows per transformed block.
    max_val_size : int, default=MONSTER_MAX_VAL_SIZE
        Upper bound on the hold-out size of the streaming branch.
    random_state : int, default=RANDOM_STATE
        Seed of the hold-out split.
    device : torch.device, default=None
        Device for the solve. None picks the device with ``pick_torch_device``.
    class_weight : {None, "balanced"}, default=None
        "balanced" weights rows inversely to class frequency and, in the streaming branch, selects
        the penalty by mean per-class error.

    Attributes
    ----------
    classes_ : ndarray of shape (n_classes,)
        Sorted class labels.
    branch_ : {"dense", "streaming"}
        Solver used in ``fit``.
    alpha_ : float
        Selected penalty.
    B : Tensor of shape (num_features, n_classes)
        Ridge coefficients on standardized features.
    B0 : Tensor of shape (n_classes,)
        Intercept, the mean of the one-vs-rest targets.
    x_scaler_, y_scaler_ : StreamingScaler
        Feature and target scalers.

    Notes
    -----
    With fewer rows than features, the dense branch holds all features in memory and selects the
    penalty by closed-form leave-one-out error. Otherwise the streaming branch accumulates the
    Gram matrix block by block and selects the penalty on a stratified hold-out split. The penalty
    grid scales with the square root of the number of training rows.

    References
    ----------
    Dempster, A., et al. (2025). MONSTER: Monash Scalable Time Series Evaluation
    Repository.
    """

    def __init__(
        self,
        transform: Any,
        batch_rows: int = DEFAULT_BATCH_ROWS,
        max_val_size: int = MONSTER_MAX_VAL_SIZE,
        random_state: int = RANDOM_STATE,
        device: Any = None,
        class_weight: str | None = None,
    ) -> None:
        self.transform = transform
        self.batch_rows = batch_rows
        self.max_val_size = max_val_size
        self.random_state = random_state
        self.device = device
        self.class_weight = class_weight

    def resolve_device(self) -> Any:
        """Return the configured device, or the default torch device if None."""
        return pick_torch_device() if self.device is None else self.device

    def row_weights(self, y_index: NDArray[Any], n_classes: int) -> NDArray[Any] | None:
        """Return balanced row weights of shape (n_samples,), or None without weights.

        Raises
        ------
        ValueError
            If ``class_weight`` is neither None nor "balanced".
        """
        if self.class_weight is None:
            return None
        if self.class_weight != "balanced":
            raise ValueError(f"class_weight={self.class_weight!r} not supported; allowed: None, 'balanced'.")
        counts = np.bincount(y_index, minlength=n_classes).astype(np.float64)
        per_class = len(y_index) / (n_classes * np.maximum(counts, 1.0))
        return cast("NDArray[Any]", per_class[y_index])

    def selection_error(self, y_true: Any, y_pred: Any, n_classes: int) -> float:
        """Return the error rate, averaged per class if class weights are set."""
        wrong = y_true != y_pred
        if self.class_weight is None:
            return float(wrong.float().mean())
        per_class = []
        for label in range(n_classes):
            mask = y_true == label
            if bool(mask.any()):
                per_class.append(float(wrong[mask].float().mean()))
        return float(np.mean(per_class))

    def feature_blocks(self, X: NDArray[Any], indices: NDArray[Any], device: Any) -> Iterator[Any]:
        """Yield transformed blocks of the selected rows on the device."""
        for start in range(0, len(indices), self.batch_rows):
            yield self.transform(X[indices[start : start + self.batch_rows]]).to(device)

    def fill_feature_matrix(self, X: NDArray[Any], indices: NDArray[Any], n_features: int, device: Any) -> Any:
        """Return the full feature matrix of the selected rows on the device."""
        import torch

        matrix = torch.zeros((len(indices), n_features), device=device)
        cursor = 0
        for block in self.feature_blocks(X, indices, device):
            matrix[cursor : cursor + block.shape[0]] = block
            cursor += block.shape[0]
        return matrix

    def fit(self, X: NDArray[Any], y: NDArray[Any]) -> MonsterRidgeClassifier:
        """Fit scalers and ridge coefficients and select the penalty.

        Parameters
        ----------
        X : ndarray
            Raw rows accepted by ``transform``.
        y : ndarray of shape (n_samples,)
            Class labels.

        Returns
        -------
        self : MonsterRidgeClassifier
            Fitted classifier.
        """
        device = self.resolve_device()
        X = np.asarray(X)
        y_raw = np.asarray(y)
        self.classes_ = np.unique(y_raw)
        n_classes = len(self.classes_)
        y_index = np.searchsorted(self.classes_, y_raw)

        n_rows = len(X)
        n_features = int(self.transform.num_features)
        self.x_scaler_ = StreamingScaler()
        self.y_scaler_ = StreamingScaler(with_std=False)
        # with n < p the n x n Gram matrix is cheaper than the p x p one
        self.branch_ = "dense" if n_rows < n_features else "streaming"
        weights = self.row_weights(y_index, n_classes)

        if self.branch_ == "dense":
            self.fit_dense(X, y_index, n_classes, n_features, device, weights)
        else:
            self.fit_streaming(X, y_index, n_classes, n_features, device, weights)
        logger.info(
            "MonsterRidge fitted: n=%d, p=%d, k=%d, branch=%s, alpha=%g",
            n_rows,
            n_features,
            n_classes,
            self.branch_,
            self.alpha_,
        )
        return self

    def fit_dense(
        self,
        X: NDArray[Any],
        y_index: NDArray[Any],
        n_classes: int,
        n_features: int,
        device: Any,
        weights: NDArray[Any] | None,
    ) -> None:
        """Solve on the full feature matrix with leave-one-out penalty selection.

        Parameters
        ----------
        X : ndarray
            Raw rows accepted by ``transform``.
        y_index : ndarray of shape (n_samples,)
            Class index of each row.
        n_classes : int
            Number of classes.
        n_features : int
            Number of transformed feature columns.
        device : torch.device
            Device of the solve.
        weights : ndarray of shape (n_samples,) or None
            Row weights. None means unweighted.
        """
        import torch

        n_rows = len(X)
        x_all = self.fill_feature_matrix(X, np.arange(n_rows), n_features, device)
        y_all = binarize(y_index, n_classes, device)
        weight_tensor = None if weights is None else torch.as_tensor(weights, dtype=x_all.dtype, device=device)

        self.x_scaler_.fit(x_all, weight_tensor)
        x_all = self.x_scaler_.scale(x_all)
        self.y_scaler_.fit(y_all, weight_tensor)
        self.B0 = self.y_scaler_.mean_
        y_all = self.y_scaler_.scale(y_all)
        # weighted least squares
        # scale rows of X and Y by the square root of the weight
        if weight_tensor is not None:
            root_w = weight_tensor.sqrt()[:, None]
            x_all = x_all * root_w
            y_all = y_all * root_w

        singvals_sq, u_mat = torch.linalg.eigh(x_all @ x_all.T)
        singvals_sq = singvals_sq.clip(FLOAT32_EPS)
        v_mat = (x_all.T @ u_mat) * (1 / singvals_sq.sqrt())
        r_mat = u_mat * singvals_sq.sqrt()
        r_sq = r_mat**2
        rty = r_mat.T @ y_all

        best_alpha_hat = None
        best_error = np.inf
        best_lambda = np.nan
        # leave-one-out residuals from the hat-matrix diagonal, no refit per row
        for lambda_ in monster_lambdas() * np.sqrt(n_rows):
            alpha_hat = (1 / (singvals_sq[:, None] + lambda_)) * rty
            residual = y_all - (r_mat @ alpha_hat)
            diag_h = (r_sq / (singvals_sq + lambda_)).sum(1)
            loocv = residual / (1 - diag_h[:, None]).clip(FLOAT32_EPS)
            error = float((loocv**2).mean())
            if error < best_error:
                best_error = error
                best_alpha_hat = alpha_hat
                best_lambda = float(lambda_)
        self.B = v_mat @ best_alpha_hat
        self.alpha_ = best_lambda

    def fit_streaming(
        self,
        X: NDArray[Any],
        y_index: NDArray[Any],
        n_classes: int,
        n_features: int,
        device: Any,
        weights: NDArray[Any] | None,
    ) -> None:
        """Build the Gram matrix in blocks and pick the penalty on a hold-out set.

        Parameters
        ----------
        X : ndarray
            Raw rows accepted by ``transform``.
        y_index : ndarray of shape (n_samples,)
            Class index of each row.
        n_classes : int
            Number of classes.
        n_features : int
            Number of transformed feature columns.
        device : torch.device
            Device of the solve.
        weights : ndarray of shape (n_samples,) or None
            Row weights. None means unweighted.
        """
        import torch

        n_rows = len(X)
        val_size = min(int(n_rows * MONSTER_VAL_FRACTION), self.max_val_size)
        train_idx, val_idx = stratified_split(y_index, val_size, self.random_state)
        train_idx = np.sort(train_idx)
        val_idx = np.sort(val_idx)
        n_train = len(train_idx)

        # hold-out rows stay out of the accumulated moments and the scaler statistics
        xtx = torch.zeros((n_features, n_features), device=device)
        xty = torch.zeros((n_features, n_classes), device=device)
        y_train_index = y_index[train_idx]
        weights_train = None if weights is None else weights[train_idx]
        cursor = 0
        for block in self.feature_blocks(X, train_idx, device):
            stop = cursor + block.shape[0]
            y_block = binarize(y_train_index[cursor:stop], n_classes, device)
            if weights_train is None:
                weight_block = None
                weighted_block_t = block.T
            else:
                weight_block = torch.as_tensor(weights_train[cursor:stop], dtype=block.dtype, device=device)
                weighted_block_t = (block * weight_block[:, None]).T
            self.x_scaler_.partial_fit(block, weight_block)
            self.y_scaler_.partial_fit(y_block, weight_block)
            xtx = xtx + (weighted_block_t @ block)
            xty = xty + (weighted_block_t @ y_block)
            cursor = stop
            del block, weighted_block_t, y_block

        # center and standardize the raw moments with the streamed scaler statistics
        mean_x = self.x_scaler_.mean_
        std_x = self.x_scaler_.std_ + self.x_scaler_.eps
        self.B0 = self.y_scaler_.mean_
        mean_y = self.B0
        total_weight = np.float32(n_train if weights_train is None else float(weights_train.sum()))
        xtx = (xtx - (mean_x[:, None] @ mean_x[None, :] * total_weight)) / (std_x[:, None] @ std_x[None, :])
        xty = (xty - (mean_x[:, None] @ mean_y[None, :] * total_weight)) / std_x[:, None]

        singvals_sq, v_mat = torch.linalg.eigh(xtx)
        singvals_sq = singvals_sq.clip(FLOAT32_EPS)

        x_val = self.x_scaler_.scale(self.fill_feature_matrix(X, val_idx, n_features, device))
        y_val = torch.as_tensor(y_index[val_idx], dtype=torch.int64, device=device)

        best_error = np.inf
        best_lambda = np.nan
        for lambda_ in monster_lambdas() * np.sqrt(n_train):
            coefficients = ((v_mat * (1 / (singvals_sq + lambda_))) @ v_mat.T) @ xty
            error = self.selection_error(y_val, ((x_val @ coefficients) + self.B0).argmax(-1), n_classes)
            if error < best_error:
                best_error = error
                self.B = coefficients.clone()
                best_lambda = float(lambda_)
        self.alpha_ = best_lambda

    def decision_function(self, X: NDArray[Any]) -> NDArray[Any]:
        """Return ridge scores of shape (n_samples, n_classes), computed in blocks."""
        device = self.resolve_device()
        X = np.asarray(X)
        scores = np.empty((len(X), len(self.classes_)), dtype=np.float32)
        cursor = 0
        for block in self.feature_blocks(X, np.arange(len(X)), device):
            stop = cursor + block.shape[0]
            scores[cursor:stop] = ((self.x_scaler_.scale(block) @ self.B) + self.B0).cpu().numpy()
            cursor = stop
            del block
        return scores

    def predict(self, X: NDArray[Any]) -> NDArray[Any]:
        """Return the label with the highest ridge score per sample."""
        return cast("NDArray[Any]", self.classes_[np.argmax(self.decision_function(X), axis=1)])


__all__ = [
    "DEFAULT_BATCH_ROWS",
    "FLOAT32_EPS",
    "MONSTER_LAMBDA_COUNT",
    "MONSTER_LAMBDA_HIGH",
    "MONSTER_LAMBDA_LOW",
    "MONSTER_MAX_VAL_SIZE",
    "MONSTER_VAL_FRACTION",
    "SCALER_EPS_FACTOR",
    "MonsterRidgeClassifier",
    "StreamingScaler",
    "binarize",
    "monster_lambdas",
    "stratified_split",
]
