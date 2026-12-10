from __future__ import annotations

import re

import numpy as np
import pytest

from lib.imbalance import p2p_priors, prior_shift

PROBA = [[0.6, 0.3, 0.1], [0.2, 0.2, 0.6]]
PRIORS = [0.5, 0.25, 0.25]


def test_p2p_priors_is_the_normalized_column_mean() -> None:
    result = p2p_priors(np.array(PROBA))

    np.testing.assert_allclose(result, [0.4, 0.25, 0.35])
    assert result.shape == (3,)
    assert result.dtype == np.float64


def test_p2p_priors_accepts_integer_and_nested_list_input() -> None:
    np.testing.assert_allclose(p2p_priors([[1, 0], [0, 1]]), [0.5, 0.5])
    np.testing.assert_allclose(p2p_priors([[3, 1]]), [0.75, 0.25])


def test_prior_shift_divides_by_the_priors_and_renormalizes_each_row() -> None:
    result = prior_shift(PROBA, PRIORS)

    expected = np.array([[1.2, 1.2, 0.4], [0.4, 0.8, 2.4]])
    np.testing.assert_allclose(result, expected / expected.sum(axis=1, keepdims=True))
    np.testing.assert_allclose(result.sum(axis=1), [1.0, 1.0])


@pytest.mark.parametrize("function", [p2p_priors, lambda proba: prior_shift(proba, PRIORS)], ids=["p2p", "shift"])
@pytest.mark.parametrize("shape", [(3,), (2, 3, 1)])
def test_probabilities_that_are_not_two_dimensional_raise_the_same_message(function, shape: tuple[int, ...]) -> None:
    message = f"proba must be 2-D (n_samples, n_classes), got shape {shape}"
    with pytest.raises(ValueError, match=re.escape(message)):
        function(np.ones(shape))


def test_prior_shift_rejects_priors_of_the_wrong_length() -> None:
    with pytest.raises(ValueError, match=r"train_priors must have length n_classes=3, got shape \(2,\)"):
        prior_shift(PROBA, [0.5, 0.5])
