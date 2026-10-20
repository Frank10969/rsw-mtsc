from __future__ import annotations

import numpy as np
import pytest


def make_tiny_dataset(n_cases: int, n_channels: int, n_timepoints: int, n_classes: int = 3):
    rng = np.random.default_rng(42)
    X = rng.standard_normal((n_cases, n_channels, n_timepoints)).astype(np.float32)
    y = rng.integers(0, n_classes, size=n_cases)
    return X, y


def test_make_quant_returns_aeon_classifier():
    from aeon.classification.interval_based import QUANTClassifier

    from models.quant.models import make_quant

    clf = make_quant(random_state=42, n_jobs=1)
    assert isinstance(clf, QUANTClassifier)


def test_make_quant_accepts_overrides():
    from models.quant.models import make_quant

    clf = make_quant(random_state=42, n_jobs=1, interval_depth=5, quantile_divisor=4)
    params = clf.get_params()
    assert params.get("interval_depth") == 5
    assert params.get("quantile_divisor") == 4


def test_quant_fit_predict_four_channels():
    from models.quant.models import make_quant

    X_train, y_train = make_tiny_dataset(n_cases=18, n_channels=4, n_timepoints=64)
    X_test, _ = make_tiny_dataset(n_cases=6, n_channels=4, n_timepoints=64)

    clf = make_quant(random_state=42, n_jobs=1, interval_depth=3, quantile_divisor=3)
    clf.fit(X_train, y_train)

    y_pred = clf.predict(X_test)
    assert y_pred.shape == (6,)
    assert y_pred.dtype.kind in {"i", "u"}


def test_quant_predict_proba_four_channels():
    from models.quant.models import make_quant

    X_train, y_train = make_tiny_dataset(n_cases=18, n_channels=4, n_timepoints=64)
    X_test, _ = make_tiny_dataset(n_cases=6, n_channels=4, n_timepoints=64)

    clf = make_quant(random_state=42, n_jobs=1, interval_depth=3, quantile_divisor=3)
    clf.fit(X_train, y_train)

    if not hasattr(clf, "predict_proba"):
        pytest.skip("QUANTClassifier instance does not expose predict_proba")
    y_proba = clf.predict_proba(X_test)
    assert y_proba.shape[0] == 6
    assert y_proba.shape[1] >= 2
    np.testing.assert_allclose(y_proba.sum(axis=1), 1.0, atol=1e-5)


def test_quant_fit_predict_three_channels():
    from models.quant.models import make_quant

    X_train, y_train = make_tiny_dataset(n_cases=18, n_channels=3, n_timepoints=125)
    X_test, _ = make_tiny_dataset(n_cases=6, n_channels=3, n_timepoints=125)

    clf = make_quant(random_state=42, n_jobs=1, interval_depth=3, quantile_divisor=3)
    clf.fit(X_train, y_train)

    y_pred = clf.predict(X_test)
    assert y_pred.shape == (6,)


def test_quant_predict_deterministic_with_fixed_seed():
    from models.quant.models import make_quant

    X_train, y_train = make_tiny_dataset(n_cases=18, n_channels=3, n_timepoints=64)
    X_test, _ = make_tiny_dataset(n_cases=6, n_channels=3, n_timepoints=64)

    clf1 = make_quant(random_state=42, n_jobs=1, interval_depth=3, quantile_divisor=3)
    clf1.fit(X_train, y_train)
    pred1 = clf1.predict(X_test)

    clf2 = make_quant(random_state=42, n_jobs=1, interval_depth=3, quantile_divisor=3)
    clf2.fit(X_train, y_train)
    pred2 = clf2.predict(X_test)

    np.testing.assert_array_equal(pred1, pred2)
