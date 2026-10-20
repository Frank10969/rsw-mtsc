from __future__ import annotations

import pytest

pytest.importorskip("tensorflow")

from models.fcnn.config import FCNNConfig
from models.fcnn.models import apply_aeon_patches, create_mlp_model


def base_config():
    return FCNNConfig(
        N_LAYERS=3,
        N_UNITS=500,
        N_EPOCHS=2000,
        BATCH_SIZE=256,
        RANDOM_STATE=42,
        MODEL_PATH="./fcnn_aeon_models/",
        SAVE_BEST_MODEL=False,
        VERBOSE=0,
    )


def test_create_mlp_model_wiring():
    from aeon.classification.deep_learning import MLPClassifier

    model = create_mlp_model(base_config())
    assert isinstance(model, MLPClassifier)
    assert model.n_layers == 3
    assert model.n_units == 500
    assert model.batch_size == 256
    assert model.n_epochs == 2000


def test_early_stopping_callback_present():
    import tensorflow as tf

    model = create_mlp_model(base_config())
    es = [cb for cb in (model.callbacks or []) if isinstance(cb, tf.keras.callbacks.EarlyStopping)]
    assert es
    assert es[0].monitor == "loss"


def test_apply_aeon_patches_idempotent():
    apply_aeon_patches()
    apply_aeon_patches()


def test_fcnn_epochs_match_the_aeon_default():
    import inspect

    from aeon.classification.deep_learning import MLPClassifier

    from models.fcnn.config import CONFIG

    defaults = {k: v.default for k, v in inspect.signature(MLPClassifier.__init__).parameters.items()}
    assert defaults["n_epochs"] == CONFIG.N_EPOCHS
    assert defaults["n_layers"] == CONFIG.N_LAYERS
    assert defaults["n_units"] == CONFIG.N_UNITS
    assert defaults["batch_size"] != CONFIG.BATCH_SIZE
