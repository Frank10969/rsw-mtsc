from __future__ import annotations

import numpy as np
import torch
from tabpfn.utils import balance_probas_by_class_counts as balance

from lib.imbalance import prior_shift


def test_prior_shift_matches_tabpfn_balance_probabilities() -> None:
    rng = np.random.default_rng(42)
    proba = rng.dirichlet(np.ones(4), size=6)
    class_counts = np.array([10, 2, 900, 88], dtype=float)
    train_priors = class_counts / class_counts.sum()

    tabpfn_out = balance(torch.from_numpy(proba).float(), class_counts).numpy()
    prior_shift_out = prior_shift(proba, train_priors)

    np.testing.assert_allclose(tabpfn_out, prior_shift_out, atol=1e-6)
