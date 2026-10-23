from __future__ import annotations

AEON_LITEMV_DEFAULTS = {"n_epochs": 1500, "batch_size": 64, "n_classifiers": 5, "n_filters": 32, "kernel_size": 40}


def test_litemv_config_matches_aeon_defaults_except_batch_size():
    from models.litemv.config import CONFIG

    assert AEON_LITEMV_DEFAULTS["n_epochs"] == CONFIG.N_EPOCHS
    assert AEON_LITEMV_DEFAULTS["n_classifiers"] == CONFIG.N_CLASSIFIERS
    assert AEON_LITEMV_DEFAULTS["n_filters"] == CONFIG.N_FILTERS
    assert AEON_LITEMV_DEFAULTS["kernel_size"] == CONFIG.KERNEL_SIZE
    assert CONFIG.BATCH_SIZE == 256 != AEON_LITEMV_DEFAULTS["batch_size"]
    assert CONFIG.USE_LITEMV is True


def test_litemv_declares_no_missing_value_support():
    from aeon.classification.deep_learning import LITETimeClassifier

    assert LITETimeClassifier.get_class_tags()["capability:missing_values"] is False
