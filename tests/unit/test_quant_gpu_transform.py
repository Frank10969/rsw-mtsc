from __future__ import annotations

import numpy as np
from aeon.transformations.collection.interval_based import QUANTTransformer

from models.quant import gpu_quant
from models.quant.gpu_quant import QUANTTransformerGPU

N_CASES = 12
N_CHANNELS = 2
N_TIMEPOINTS = 40
N_CLASSES = 3
INTERVAL_DEPTH = 2
QUANTILE_DIVISOR = 4
SEED = 0


def make_xy() -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(SEED)
    return rng.normal(size=(N_CASES, N_CHANNELS, N_TIMEPOINTS)).astype(np.float32), np.arange(N_CASES) % N_CLASSES


def test_device_transform_matches_the_aeon_transform_on_the_available_device() -> None:
    X, y = make_xy()

    expected = QUANTTransformer(interval_depth=INTERVAL_DEPTH, quantile_divisor=QUANTILE_DIVISOR).fit_transform(X, y)
    observed = QUANTTransformerGPU(interval_depth=INTERVAL_DEPTH, quantile_divisor=QUANTILE_DIVISOR).fit_transform(
        X, y
    )

    assert observed.shape == expected.shape
    assert observed.dtype == expected.dtype
    np.testing.assert_allclose(observed, expected, rtol=1e-5, atol=1e-6)


def test_batches_of_a_few_rows_give_the_same_features_as_one_batch(monkeypatch) -> None:
    X, y = make_xy()
    transformer = QUANTTransformerGPU(interval_depth=INTERVAL_DEPTH, quantile_divisor=QUANTILE_DIVISOR).fit(X, y)
    whole = transformer.transform(X)

    monkeypatch.setattr(gpu_quant, "GPU_TRANSFORM_BATCH_ROWS", 5)
    batched = transformer.transform(X)

    np.testing.assert_allclose(batched, whole, rtol=1e-5, atol=1e-6)
