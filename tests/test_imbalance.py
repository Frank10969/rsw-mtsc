from __future__ import annotations

import numpy as np
import pytest

from lib.imbalance import p2p_priors, prior_shift
from lib.imbalance.pipeline import apply_ccv_p2p, fit_ccv_p2p


def test_uniform_train_prior_is_identity() -> None:
    proba = np.array([[0.7, 0.2, 0.1], [0.25, 0.5, 0.25]])
    shifted = prior_shift(proba, np.array([1 / 3, 1 / 3, 1 / 3]))
    np.testing.assert_allclose(shifted, proba)


def test_shifted_rows_sum_to_one() -> None:
    proba = np.array([[0.7, 0.2, 0.1], [0.05, 0.15, 0.8]])
    shifted = prior_shift(proba, np.array([0.6, 0.3, 0.1]))
    np.testing.assert_allclose(shifted.sum(axis=1), np.array([1.0, 1.0]))


def test_extreme_prior_lifts_minority_to_argmax() -> None:
    shifted = prior_shift(np.array([[0.7, 0.3]]), np.array([0.9, 0.1]))
    np.testing.assert_allclose(shifted, np.array([[7 / 34, 27 / 34]]))
    assert shifted.argmax(axis=1)[0] == 1


def test_non_2d_proba_raises() -> None:
    with pytest.raises(ValueError):
        prior_shift(np.array([0.7, 0.3]), np.array([0.5, 0.5]))


def test_prior_length_mismatch_raises() -> None:
    with pytest.raises(ValueError):
        prior_shift(np.array([[0.7, 0.3]]), np.array([0.5, 0.3, 0.2]))


def test_p2p_priors_mean_and_degeneration_to_prior_shift() -> None:
    from lib.imbalance import p2p_priors, prior_shift

    train_priors = np.array([0.9, 0.06, 0.04])
    proba_val = np.tile(train_priors, (50, 1))
    np.testing.assert_allclose(p2p_priors(proba_val), train_priors)

    rng = np.random.default_rng(5)
    proba_test = rng.random((20, 3))
    proba_test = proba_test / proba_test.sum(axis=1, keepdims=True)
    np.testing.assert_allclose(prior_shift(proba_test, p2p_priors(proba_val)), prior_shift(proba_test, train_priors))
    with pytest.raises(ValueError):
        p2p_priors(np.array([0.5, 0.5]))


def test_prior_shift_matches_tabpfn_balance_probabilities() -> None:
    balance = pytest.importorskip("tabpfn.utils").balance_probas_by_class_counts
    import torch

    from lib.imbalance import prior_shift

    rng = np.random.default_rng(42)
    proba = rng.dirichlet(np.ones(4), size=6)
    class_counts = np.array([10, 2, 900, 88], dtype=float)
    train_priors = class_counts / class_counts.sum()

    tabpfn_out = balance(torch.from_numpy(proba).float(), class_counts).numpy()
    prior_shift_out = prior_shift(proba, train_priors)

    np.testing.assert_allclose(tabpfn_out, prior_shift_out, atol=1e-6)


def test_fit_apply_chain_calibrates_and_shifts() -> None:
    from sklearn.linear_model import LogisticRegression

    rng = np.random.default_rng(7)
    X_train = np.vstack([rng.normal(0.0, 1.0, (200, 2)), rng.normal(2.5, 1.0, (20, 2))])
    y_train = np.array([0] * 200 + [1] * 20)
    estimator = LogisticRegression().fit(X_train, y_train)
    X_val = np.vstack([rng.normal(0.0, 1.0, (60, 2)), rng.normal(2.5, 1.0, (6, 2))])
    y_val = np.array([0] * 60 + [1] * 6)
    X_test = rng.normal(1.0, 1.0, (25, 2))

    fitted = fit_ccv_p2p(estimator, X_val, y_val)
    applied = apply_ccv_p2p(fitted, X_test)

    assert fitted.val_ccv_probas.shape == (66, 2)
    np.testing.assert_allclose(fitted.reference.sum(), 1.0)
    assert applied.ccv_probas.shape == (25, 2)
    assert applied.probas.shape == (25, 2)
    np.testing.assert_allclose(applied.probas.sum(axis=1), np.ones(25))
    np.testing.assert_array_equal(applied.predictions, applied.probas.argmax(axis=1))
    assert not np.allclose(applied.probas, applied.ccv_probas)


def test_fit_apply_chain_equals_proba_level_on_the_same_data() -> None:
    from sklearn.linear_model import LogisticRegression

    rng = np.random.default_rng(11)
    X_train = np.vstack([rng.normal(0.0, 1.0, (150, 2)), rng.normal(2.0, 1.0, (30, 2))])
    y_train = np.array([0] * 150 + [1] * 30)
    estimator = LogisticRegression().fit(X_train, y_train)
    X_val = np.vstack([rng.normal(0.0, 1.0, (40, 2)), rng.normal(2.0, 1.0, (8, 2))])
    y_val = np.array([0] * 40 + [1] * 8)
    X_test = rng.normal(1.0, 1.0, (15, 2))

    fitted = fit_ccv_p2p(estimator, X_val, y_val)
    applied = apply_ccv_p2p(fitted, X_test)
    expected_test = prior_shift(applied.ccv_probas, p2p_priors(fitted.val_ccv_probas))

    np.testing.assert_allclose(applied.probas, expected_test)
