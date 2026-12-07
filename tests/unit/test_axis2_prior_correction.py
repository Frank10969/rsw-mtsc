from __future__ import annotations

import numpy as np

from axes.axis2_architecture_scaling.core.prior_correction import (
    reverse_balanced_prior,
)
from lib.imbalance import prior_shift


def test_reverse_balanced_prior_inverts_prior_shift() -> None:
    rng = np.random.default_rng(0)
    proba = rng.dirichlet([1.0, 1.0, 1.0], size=50)
    priors = np.array([0.7, 0.2, 0.1])

    balanced = prior_shift(proba, priors)

    assert not np.allclose(balanced, proba)
    np.testing.assert_allclose(reverse_balanced_prior(balanced, priors), proba, atol=1e-12)
