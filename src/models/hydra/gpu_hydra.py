"""Hydra transform on a torch device with a streaming ridge head.

The transform code is adapted from ``aeon/transformations/collection/convolution_based/_hydra.py``
of aeon 1.5.0, https://github.com/aeon-toolkit/aeon/tree/e5c37bb, which credits
https://github.com/angus924/hydra as original code. Modified in 2026 to run in batches on a torch
device. aeon is licensed under BSD-3-Clause, see ``LICENSES/aeon-BSD-3-Clause.txt``.
Copyright (c) The aeon developers. Copyright (c) 2022 The sktime developers.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
from aeon.transformations.collection.convolution_based import HydraTransformer
from numpy.typing import NDArray

from lib.constants import RANDOM_STATE
from lib.device import pick_torch_device

if TYPE_CHECKING:
    import torch as torch_types

GPU_TRANSFORM_BATCH_SIZE = 256


def hydra_forward_on_device(
    hydra: Any,
    X_batch: torch_types.Tensor,
    weights: torch_types.Tensor,
    channel_idx: list[torch_types.Tensor],
) -> torch_types.Tensor:
    """Return Hydra counts for one batch, computed on the batch's device.

    Parameters
    ----------
    hydra : object
        Fitted aeon Hydra internals with kernels, dilations and paddings.
    X_batch : Tensor of shape (n_examples, n_channels, n_timepoints)
        Input batch.
    weights : Tensor
        Kernel weights on the same device as ``X_batch``.
    channel_idx : list of Tensor
        Channel selection per dilation and input on the same device.

    Returns
    -------
    Tensor of shape (n_examples, n_features)
        Concatenated max and min counts over dilations and inputs.
    """
    import torch
    import torch.nn.functional as F

    n_examples, n_channels, _ = X_batch.shape
    device = X_batch.device
    diff_x = torch.diff(X_batch) if hydra.divisor > 1 else None

    z_parts: list[torch_types.Tensor] = []
    for dilation_index in range(hydra.num_dilations):
        dilation = hydra.dilations[dilation_index].item()
        p = hydra.paddings[dilation_index].item()

        for diff_index in range(hydra.divisor):
            source = X_batch if diff_index == 0 else diff_x
            assert source is not None
            if n_channels > 1:
                conv_in = source[:, channel_idx[dilation_index][diff_index]].sum(2)
                conv_out = F.conv1d(
                    conv_in,
                    weights[dilation_index][diff_index],
                    dilation=dilation,
                    padding=p,
                    groups=hydra.h,
                ).view(n_examples, hydra.h, hydra.k, -1)
            else:
                conv_out = F.conv1d(
                    source,
                    weights[dilation_index, diff_index],
                    dilation=dilation,
                    padding=p,
                ).view(n_examples, hydra.h, hydra.k, -1)

            max_values, max_indices = conv_out.max(2)
            count_max = torch.zeros(n_examples, hydra.h, hydra.k, device=device)
            min_values, min_indices = conv_out.min(2)
            count_min = torch.zeros(n_examples, hydra.h, hydra.k, device=device)

            # Hydra features per group
            # sum of a kernel's responses where it is the largest
            # count of time points where it is the smallest (Dempster et al., 2023)
            count_max.scatter_add_(-1, max_indices, max_values)
            count_min.scatter_add_(-1, min_indices, torch.ones_like(min_values))

            z_parts.append(count_max)
            z_parts.append(count_min)

    return torch.cat(z_parts, 1).view(n_examples, -1)


class HydraTransformerGPU(HydraTransformer):  # type: ignore[misc]
    """aeon Hydra transform that runs the forward pass on a torch device."""

    def _transform(self, X: NDArray[Any], y: NDArray[Any] | None = None) -> Any:
        """Transform X in row batches on the device into ``output_type``."""
        import torch

        device = pick_torch_device()
        hydra = self._hydra
        weights = hydra.W.to(device)
        channel_idx = [t.to(device) for t in hydra.idx]

        X_all = torch.as_tensor(X).float()
        num_examples = X_all.shape[0]
        parts: list[torch_types.Tensor] = []
        for start in range(0, num_examples, GPU_TRANSFORM_BATCH_SIZE):
            X_batch = X_all[start : start + GPU_TRANSFORM_BATCH_SIZE].to(device)
            z_batch = hydra_forward_on_device(hydra, X_batch, weights, channel_idx)
            parts.append(z_batch.cpu())
            del X_batch, z_batch

        transformed: Any = torch.cat(parts)
        del parts, weights, channel_idx
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        if self.output_type in ("numpy", "dataframe"):
            transformed = transformed.detach().numpy()
        if self.output_type == "dataframe":
            import pandas as pd

            transformed = pd.DataFrame(transformed)
        return transformed


class HydraFeatureTransform:
    """Callable that maps blocks of raw series to Hydra features.

    Parameters
    ----------
    transformer : HydraTransformerGPU
        Fitted transform with tensor output.

    Attributes
    ----------
    num_features : int
        Number of output features per series.
    """

    KERNEL_INIT_ROWS = 2
    COUNTS_PER_GROUP = 2

    def __init__(self, transformer: Any) -> None:
        self.transformer = transformer
        hydra = transformer._hydra
        self.num_features = hydra.num_dilations * hydra.divisor * hydra.h * hydra.k * self.COUNTS_PER_GROUP

    @classmethod
    def fitted_on(
        cls, X: NDArray[Any], n_kernels: int | None, n_groups: int | None, random_state: int, n_jobs: int
    ) -> HydraFeatureTransform:
        """Fit a device Hydra transform on X and wrap it.

        Parameters
        ----------
        X : ndarray of shape (n_samples, n_channels, n_timepoints)
            Training series. Only the shape is used.
        n_kernels : int or None
            Kernels per group. None keeps the aeon default.
        n_groups : int or None
            Number of kernel groups. None keeps the aeon default.
        random_state : int
            Seed of the random kernels.
        n_jobs : int
            Parallel jobs of the transform.

        Returns
        -------
        HydraFeatureTransform
            Wrapper around the fitted transform.
        """
        overrides: dict[str, int] = {}
        if n_kernels is not None:
            overrides["n_kernels"] = n_kernels
        if n_groups is not None:
            overrides["n_groups"] = n_groups
        transformer = HydraTransformerGPU(random_state=random_state, n_jobs=n_jobs, **overrides)
        # Hydra kernels are random
        # fitting only reads the input shape, so a few rows suffice
        transformer.fit(np.asarray(X)[: cls.KERNEL_INIT_ROWS])
        return cls(transformer)

    def __call__(self, X_block: NDArray[Any]) -> Any:
        """Return square roots of the clipped counts, shape (n_block, num_features)."""
        return self.transformer.transform(np.asarray(X_block)).clamp(0).sqrt()


class HydraClassifierMonster:
    """Hydra features with the streaming ridge head of MONSTER.

    Parameters
    ----------
    n_kernels : int, default=None
        Kernels per group. None keeps the aeon default.
    n_groups : int, default=None
        Number of kernel groups. None keeps the aeon default.
    random_state : int, default=RANDOM_STATE
        Seed of the kernels and of the ridge hold-out split.
    n_jobs : int, default=1
        Parallel jobs of the transform.
    batch_rows : int, default=None
        Rows per feature block. None means ``DEFAULT_BATCH_ROWS``.
    class_weight : {None, "balanced"}, default=None
        Row weighting of the ridge head.

    Attributes
    ----------
    head_ : MonsterRidgeClassifier
        Fitted ridge head.
    classes_ : ndarray of shape (n_classes,)
        Sorted class labels.

    References
    ----------
    Dempster, A., Schmidt, D. F., & Webb, G. I. (2023). Hydra: Competing convolutional kernels
    for fast and accurate time series classification. Data Mining and Knowledge Discovery.

    Dempster, A., et al. (2025). MONSTER: Monash Scalable Time Series Evaluation
    Repository.
    """

    def __init__(
        self,
        n_kernels: int | None = None,
        n_groups: int | None = None,
        random_state: int = RANDOM_STATE,
        n_jobs: int = 1,
        batch_rows: int | None = None,
        class_weight: str | None = None,
    ) -> None:
        self.n_kernels = n_kernels
        self.n_groups = n_groups
        self.random_state = random_state
        self.n_jobs = n_jobs
        self.batch_rows = batch_rows
        self.class_weight = class_weight

    def fit(self, X: NDArray[Any], y: NDArray[Any]) -> HydraClassifierMonster:
        """Fit the transform and ridge head on X of shape (n, n_channels, t)."""
        from models.hydra.monster_ridge import DEFAULT_BATCH_ROWS, MonsterRidgeClassifier

        transform = HydraFeatureTransform.fitted_on(X, self.n_kernels, self.n_groups, self.random_state, self.n_jobs)
        self.head_ = MonsterRidgeClassifier(
            transform,
            batch_rows=DEFAULT_BATCH_ROWS if self.batch_rows is None else self.batch_rows,
            random_state=self.random_state,
            class_weight=self.class_weight,
        ).fit(X, y)
        self.classes_ = self.head_.classes_
        return self

    def decision_function(self, X: NDArray[Any]) -> NDArray[Any]:
        """Return ridge scores of shape (n_samples, n_classes)."""
        return self.head_.decision_function(X)

    def predict(self, X: NDArray[Any]) -> NDArray[Any]:
        """Return predicted labels of shape (n_samples,)."""
        return self.head_.predict(X)


__all__ = [
    "GPU_TRANSFORM_BATCH_SIZE",
    "HydraClassifierMonster",
    "HydraFeatureTransform",
    "HydraTransformerGPU",
]
