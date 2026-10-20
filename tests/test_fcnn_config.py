from __future__ import annotations

from models.fcnn.config import CONFIG

AEON_MLP_DEFAULTS = {"n_epochs": 2000, "n_layers": 3, "n_units": 500, "batch_size": 16}


def test_the_training_budget_is_the_library_default():
    assert AEON_MLP_DEFAULTS["n_epochs"] == CONFIG.N_EPOCHS


def test_only_the_batch_size_deviates_from_the_defaults():
    assert AEON_MLP_DEFAULTS["n_layers"] == CONFIG.N_LAYERS
    assert AEON_MLP_DEFAULTS["n_units"] == CONFIG.N_UNITS
    assert CONFIG.BATCH_SIZE == 256 != AEON_MLP_DEFAULTS["batch_size"]
