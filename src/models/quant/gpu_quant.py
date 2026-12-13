"""QUANT transform and classifier with the transform on a torch device.

Transform and classifier are adapted from ``aeon/transformations/collection/interval_based/_quant.py``
and ``aeon/classification/interval_based/_quant.py`` of aeon 1.5.0,
https://github.com/aeon-toolkit/aeon/tree/e5c37bb, which credits https://github.com/angus924/quant
as original code. Modified in 2026 to compute the four representations and the interval
quantiles in row batches on a torch device and to fit the extra trees on all CPU cores.
aeon is licensed under BSD-3-Clause, see ``LICENSES/aeon-BSD-3-Clause.txt``.
Copyright (c) The aeon developers. Copyright (c) 2022 The sktime developers.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import numpy as np
from aeon.classification.interval_based import QUANTClassifier
from aeon.transformations.collection.interval_based import QUANTTransformer
from numpy.typing import NDArray

from lib.device import pick_torch_device

if TYPE_CHECKING:
    import torch as torch_types

EXTRA_TREES_N_JOBS = -1

GPU_TRANSFORM_BATCH_ROWS = 100_000


class QUANTTransformerGPU(QUANTTransformer):  # type: ignore[misc]
    """aeon QUANT transform that computes interval quantiles on a torch device."""

    def _transform(self, X: NDArray[Any], y: NDArray[Any] | None = None) -> NDArray[Any]:
        """Transform X in row batches on the device to shape (n_rows, n_features)."""
        import torch

        device = pick_torch_device()
        num_rows = X.shape[0]
        blocks: list[NDArray[Any]] = []
        for start in range(0, num_rows, GPU_TRANSFORM_BATCH_ROWS):
            X_batch = torch.from_numpy(X[start : start + GPU_TRANSFORM_BATCH_ROWS]).float().to(device)
            blocks.append(self.transform_on_device(X_batch))
            del X_batch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return np.concatenate(blocks, axis=0)

    def transform_on_device(self, X_t: torch_types.Tensor) -> NDArray[Any]:
        """Return QUANT features of one batch, of shape (n_rows, n_features)."""
        import torch
        import torch.nn.functional as F

        # four views of each series, so level, change and frequency content all enter the quantile features
        # raw, smoothed first difference, second difference and FFT magnitude
        reps: tuple[Callable[[torch_types.Tensor], torch_types.Tensor], ...] = (
            lambda z: z,
            lambda z: F.avg_pool1d(F.pad(z.diff(), (2, 2), "replicate"), 5, 1),
            lambda z: z.diff(n=2),
            lambda z: torch.fft.rfft(z).abs(),
        )

        parts: list[Any] = []
        for rep_index, fn in enumerate(reps):
            Z = fn(X_t)
            features = [self.find_quantiles_gpu(Z[..., a:b]).squeeze(1) for a, b in self.intervals_[rep_index]]
            parts.append(torch.cat(features, -1))
            del Z, features

        Xt = torch.cat(parts, -1)
        del parts
        result = Xt.cpu().numpy()
        del Xt

        if result.ndim == 2:
            return result
        return result.reshape(result.shape[0], result.shape[1] * result.shape[2])

    def find_quantiles_gpu(self, X: torch_types.Tensor) -> torch_types.Tensor:
        """Return interval quantiles, every second one minus its interval mean."""
        import torch

        n = X.shape[-1]
        if n == 1:
            return X
        # 1 + (n - 1) // divisor equals ceil(n / divisor), the quantile count of aeon's QUANT
        num_quantiles = 1 + (n - 1) // self.quantile_divisor
        if num_quantiles == 1:
            probs = torch.tensor([0.5], device=X.device)
            return X.quantile(probs, dim=-1).permute(1, 2, 0)
        probs = torch.linspace(0, 1, num_quantiles, device=X.device)
        quantiles = X.quantile(probs, dim=-1).permute(1, 2, 0)
        quantiles[..., 1::2] = quantiles[..., 1::2] - X.mean(-1, keepdims=True)  # type: ignore[call-overload]
        return quantiles


class QUANTClassifierGPU(QUANTClassifier):  # type: ignore[misc]
    """aeon QUANT classifier that uses the device transform."""

    def _fit(self, X: NDArray[Any], y: NDArray[Any]) -> QUANTClassifierGPU:
        """Fit the device transform and the extra-trees head with the QUANT defaults."""
        from aeon.base._base import _clone_estimator
        from sklearn.ensemble import ExtraTreesClassifier

        self._transformer = QUANTTransformerGPU(
            interval_depth=self.interval_depth,
            quantile_divisor=self.quantile_divisor,
        )
        self._estimator = _clone_estimator(
            ExtraTreesClassifier(
                n_estimators=200,
                max_features=0.1,
                criterion="entropy",
                class_weight=self.class_weight,
                random_state=self.random_state,
                n_jobs=EXTRA_TREES_N_JOBS,
            )
            if self.estimator is None
            else self.estimator,
            self.random_state,
        )

        X_t = self._transformer.fit_transform(X, y)
        self._estimator.fit(X_t, y)
        return self


__all__ = ["GPU_TRANSFORM_BATCH_ROWS", "QUANTClassifierGPU", "QUANTTransformerGPU"]
