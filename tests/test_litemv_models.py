from __future__ import annotations

import dataclasses

import pytest

pytest.importorskip("tensorflow")

from lib.constants import (
    EARLY_STOPPING_MIN_DELTA,
    EARLY_STOPPING_PATIENCE,
    REDUCE_LR_FACTOR,
    REDUCE_LR_MIN_LR,
    REDUCE_LR_PATIENCE,
)
from models.litemv.config import LITEMVConfig
from models.litemv.models import create_litemv_model


def base_config(tmp_path):
    return dataclasses.replace(
        LITEMVConfig(),
        MODEL_PATH=str(tmp_path / "models") + "/",
        CHECKPOINT_DIR=str(tmp_path / "ckpt") + "/",
        CHECKPOINT_EVERY_N_EPOCHS=0,
        SAVE_BEST_MODEL=False,
    )


def test_reduce_lr_callback_pinned_to_constants(tmp_path):
    import tensorflow as tf

    model = create_litemv_model(base_config(tmp_path))
    reduce_lr = [cb for cb in model.callbacks if isinstance(cb, tf.keras.callbacks.ReduceLROnPlateau)]
    assert reduce_lr
    assert reduce_lr[0].monitor == "loss"
    assert reduce_lr[0].factor == REDUCE_LR_FACTOR
    assert reduce_lr[0].patience == REDUCE_LR_PATIENCE
    assert reduce_lr[0].min_lr == REDUCE_LR_MIN_LR


def test_early_stopping_callback_present(tmp_path):
    import tensorflow as tf

    model = create_litemv_model(base_config(tmp_path))
    es = [cb for cb in model.callbacks if isinstance(cb, tf.keras.callbacks.EarlyStopping)]
    assert es
    assert es[0].monitor == "loss"
    assert es[0].patience == EARLY_STOPPING_PATIENCE
    assert abs(es[0].min_delta) == EARLY_STOPPING_MIN_DELTA


def test_predict_proba_rows_are_renormalised(monkeypatch):
    import numpy as np
    from aeon.classification.deep_learning import LITETimeClassifier

    from models.litemv.models import apply_aeon_patches

    raw = np.array([[0.61, 0.38], [0.2, 0.81], [0.0, 0.0]])
    monkeypatch.setattr(LITETimeClassifier, "rsw_proba_renormalised", False, raising=False)
    monkeypatch.setattr(LITETimeClassifier, "_predict_proba", lambda self, X: raw, raising=False)

    apply_aeon_patches()
    renormalised = LITETimeClassifier._predict_proba(object(), None)

    assert np.allclose(renormalised.sum(axis=1), 1.0)
    assert np.array_equal(renormalised[:2].argmax(axis=1), raw[:2].argmax(axis=1))
    assert np.allclose(renormalised[2], 0.5)
