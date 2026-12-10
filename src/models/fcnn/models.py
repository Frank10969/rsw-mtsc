"""Factory for the aeon MLP classifier used as FCNN baseline."""

from __future__ import annotations

import dataclasses
import os
from typing import Any

from lib.constants import EARLY_STOPPING_MIN_DELTA, EARLY_STOPPING_PATIENCE
from lib.gpu_setup_tf import AEON_PATCH_TARGET_VERSION, configure_gpu, patch_aeon_fit_retry, patch_aeon_seed_cast
from lib.logging_setup import get_logger
from models.fcnn.config import CONFIG, FCNNConfig

logger = get_logger(__name__)


def apply_aeon_patches() -> None:
    """Apply the seed-cast and fit-retry patches to aeon's MLP classifier.

    Raises
    ------
    AssertionError
        If the installed aeon version is not ``AEON_PATCH_TARGET_VERSION``, which the patches target.
    """
    import aeon
    from aeon.classification.deep_learning import MLPClassifier

    assert aeon.__version__ == AEON_PATCH_TARGET_VERSION, (
        f"aeon {AEON_PATCH_TARGET_VERSION} required, got {aeon.__version__}"
    )

    patch_aeon_seed_cast()
    patch_aeon_fit_retry(MLPClassifier)


def create_mlp_model(config: FCNNConfig) -> Any:
    """Return an unfitted aeon MLP classifier built from a configuration.

    Parameters
    ----------
    config : FCNNConfig
        Network size, training schedule and checkpoint settings.

    Returns
    -------
    MLPClassifier
        Unfitted classifier with early stopping on the training loss.
    """
    import tensorflow as tf
    from aeon.classification.deep_learning import MLPClassifier

    apply_aeon_patches()

    model_path = config.MODEL_PATH
    os.makedirs(model_path, exist_ok=True)

    callbacks: list[Any] = [
        tf.keras.callbacks.EarlyStopping(
            monitor="loss",
            patience=EARLY_STOPPING_PATIENCE,
            min_delta=EARLY_STOPPING_MIN_DELTA,
            restore_best_weights=False,
        ),
    ]

    kwargs: dict[str, Any] = {
        "n_layers": config.N_LAYERS,
        "n_units": config.N_UNITS,
        "n_epochs": config.N_EPOCHS,
        "batch_size": config.BATCH_SIZE,
        "random_state": config.RANDOM_STATE,
        "verbose": config.VERBOSE,
        "file_path": model_path,
        "callbacks": callbacks,
    }

    if config.SAVE_BEST_MODEL:
        kwargs["save_best_model"] = True
        kwargs["best_file_name"] = config.BEST_FILE_NAME

    return MLPClassifier(**kwargs)


def build_fcnn(seed: int) -> Any:
    """Configure the GPU and return an unfitted MLP classifier for one seed.

    Parameters
    ----------
    seed : int
        Random state of the network.

    Returns
    -------
    MLPClassifier
        Unfitted classifier with the default configuration.
    """
    config = dataclasses.replace(CONFIG, RANDOM_STATE=seed)
    configure_gpu(config.asdict())
    return create_mlp_model(config)
