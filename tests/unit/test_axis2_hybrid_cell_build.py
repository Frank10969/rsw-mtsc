from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from axes.axis2_architecture_scaling.core.cell_context import CellContext
from axes.axis2_architecture_scaling.core.hybrid_cell import (
    HybridCellEstimator,
    build_hybrid,
    build_hybrid_base_learners,
)
from models.hybrid_ensemble.routing import ChannelViewEstimator, KnownTensorViews

SEED = 7
TRAIN_SIZE = 10
CHANNEL_LEARNERS = ("hydra", "quant")


def make_context() -> CellContext:
    return CellContext(
        train_size=TRAIN_SIZE,
        seed=SEED,
        data_dir=Path("data"),
        split_dir=Path("split"),
        local_indices=np.arange(TRAIN_SIZE),
    )


@pytest.mark.usefixtures("empty_exclusions")
def test_base_learners_share_the_given_tensor_map_between_the_channel_learners() -> None:
    known_tensors = KnownTensorViews()

    learners = dict(build_hybrid_base_learners(SEED, known_tensors))

    assert list(learners) == [*CHANNEL_LEARNERS, "xgboost_meta"]
    for name in CHANNEL_LEARNERS:
        assert isinstance(learners[name], ChannelViewEstimator)
        assert learners[name].known_tensors is known_tensors


def test_cell_estimator_keeps_the_given_tensor_map() -> None:
    known_tensors = KnownTensorViews()

    estimator = HybridCellEstimator(object(), make_context(), known_tensors)

    assert estimator.known_tensors is known_tensors
    assert estimator.fit_X is None
    assert estimator.fit_view is None


@pytest.mark.usefixtures("empty_exclusions")
def test_build_hybrid_wires_one_tensor_map_through_cell_estimator_and_channel_learners() -> None:
    estimator = build_hybrid(SEED, TRAIN_SIZE, make_context())

    assert isinstance(estimator, HybridCellEstimator)
    assert isinstance(estimator.known_tensors, KnownTensorViews)
    learners = dict(estimator.inner.base_learners)
    assert list(learners) == [*CHANNEL_LEARNERS, "xgboost_meta"]
    for name in CHANNEL_LEARNERS:
        assert learners[name].known_tensors is estimator.known_tensors
