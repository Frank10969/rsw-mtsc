"""Factory for the aeon LITETime classifier in multivariate mode."""

from __future__ import annotations

import dataclasses
import functools
import os
import warnings
from typing import Any

import numpy as np

from lib.constants import (
    EARLY_STOPPING_MIN_DELTA,
    EARLY_STOPPING_PATIENCE,
    REDUCE_LR_FACTOR,
    REDUCE_LR_MIN_LR,
    REDUCE_LR_PATIENCE,
)
from lib.gpu_setup_tf import AEON_PATCH_TARGET_VERSION, configure_gpu, patch_aeon_fit_retry, patch_aeon_seed_cast
from lib.logging_setup import get_logger
from models.litemv.config import CONFIG, LITEMVConfig

logger = get_logger(__name__)


def apply_aeon_patches() -> None:
    """Patch aeon's LITETime for seeding, fit retries and probabilities.

    The probability patch renormalizes each row to sum to one. All-zero rows become uniform.
    Each patch is applied at most once per process.

    Raises
    ------
    AssertionError
        If the installed aeon version is not ``AEON_PATCH_TARGET_VERSION``, which the patches target.
    """
    import aeon
    from aeon.classification.deep_learning import LITETimeClassifier

    assert aeon.__version__ == AEON_PATCH_TARGET_VERSION, (
        f"aeon {AEON_PATCH_TARGET_VERSION} required, got {aeon.__version__}"
    )

    patch_aeon_seed_cast()

    if not getattr(LITETimeClassifier, "rsw_proba_renormalised", False):
        original_predict_proba = LITETimeClassifier._predict_proba

        @functools.wraps(original_predict_proba)
        def renormalized_predict_proba(self: Any, X: Any) -> Any:
            probabilities = np.asarray(original_predict_proba(self, X), dtype=np.float64)
            row_sums = probabilities.sum(axis=1, keepdims=True)
            # zero-sum rows keep the uniform fill
            # np.divide skips them
            uniform = np.full_like(probabilities, 1.0 / probabilities.shape[1])
            return np.divide(probabilities, row_sums, out=uniform, where=row_sums > 0)

        LITETimeClassifier._predict_proba = renormalized_predict_proba
        LITETimeClassifier.rsw_proba_renormalised = True

    patch_aeon_fit_retry(LITETimeClassifier)


def configure_litemv_gpu(config: LITEMVConfig) -> None:
    """Configure TensorFlow for LITEMV and disable float16 mixed precision.

    Parameters
    ----------
    config : LITEMVConfig
        GPU and precision settings. ``MIXED_PRECISION=True`` or a "mixed_float16" policy emits a
        ``RuntimeWarning`` and is switched off. A "mixed_bfloat16" policy stays.
    """
    policy = config.MIXED_PRECISION_POLICY
    # mixed_bfloat16 passes unchanged
    # only float16 is switched off
    if config.MIXED_PRECISION or policy == "mixed_float16":
        warnings.warn(
            "mixed_float16 is not supported by LITEMV; use mixed_bfloat16",
            RuntimeWarning,
        )
        config = dataclasses.replace(
            config,
            MIXED_PRECISION=False,
            MIXED_PRECISION_POLICY=None if policy == "mixed_float16" else policy,
        )

    # overrides a level set outside, unlike the setdefault at import of gpu_setup_tf
    os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
    configure_gpu(config.asdict())


def create_litemv_model(config: LITEMVConfig) -> Any:
    """Return an unfitted aeon LITETime classifier built from a configuration.

    Parameters
    ----------
    config : LITEMVConfig
        Ensemble size, training schedule and checkpoint settings.

    Returns
    -------
    LITETimeClassifier
        Unfitted classifier. Learning-rate reduction and early stopping monitor the training
        loss. ``CHECKPOINT_EVERY_N_EPOCHS=0`` disables periodic checkpoints.
    """
    import tensorflow as tf
    from aeon.classification.deep_learning import LITETimeClassifier

    apply_aeon_patches()  # patches before the first classifier is built

    model_path = config.MODEL_PATH
    os.makedirs(model_path, exist_ok=True)

    kwargs: dict[str, Any] = {
        "n_classifiers": config.N_CLASSIFIERS,
        "n_epochs": config.N_EPOCHS,
        "batch_size": config.BATCH_SIZE,
        "n_filters": config.N_FILTERS,
        "kernel_size": config.KERNEL_SIZE,
        "use_litemv": config.USE_LITEMV,
        "random_state": config.RANDOM_STATE,
        "verbose": config.VERBOSE,
        "file_path": model_path,
    }

    # both callbacks sit inside the function because their base class needs the lazy tensorflow import
    class StoppedEpochLogger(tf.keras.callbacks.Callback):  # type: ignore[misc]
        """Log the epoch at which an ensemble member stopped training."""

        def on_train_begin(self, logs: dict[str, Any] | None = None) -> None:
            self.last_epoch = 0

        def on_epoch_end(self, epoch: int, logs: dict[str, Any] | None = None) -> None:
            self.last_epoch = epoch + 1

        def on_train_end(self, logs: dict[str, Any] | None = None) -> None:
            logger.info("LITE member stopped at epoch %d", self.last_epoch)

    callbacks: list[Any] = [
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="loss",
            factor=REDUCE_LR_FACTOR,
            patience=REDUCE_LR_PATIENCE,
            min_lr=REDUCE_LR_MIN_LR,
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="loss",
            patience=EARLY_STOPPING_PATIENCE,
            min_delta=EARLY_STOPPING_MIN_DELTA,
            restore_best_weights=False,
        ),
        StoppedEpochLogger(),
    ]

    interval = config.CHECKPOINT_EVERY_N_EPOCHS
    if interval > 0:
        checkpoint_dir = config.CHECKPOINT_DIR
        os.makedirs(checkpoint_dir, exist_ok=True)

        class EpochCheckpoint(tf.keras.callbacks.Callback):  # type: ignore[misc]
            """Save the Keras model every ``interval`` epochs."""

            def on_epoch_end(self, epoch: int, logs: dict[str, Any] | None = None) -> None:
                if (epoch + 1) % interval == 0:
                    self.model.save(os.path.join(checkpoint_dir, f"ckpt_epoch_{epoch + 1:03d}.keras"))

        callbacks.append(EpochCheckpoint())

    kwargs["callbacks"] = callbacks

    if config.SAVE_BEST_MODEL:
        kwargs["save_best_model"] = True
        kwargs["best_file_name"] = config.BEST_FILE_NAME

    return LITETimeClassifier(**kwargs)


def build_litemv(seed: int) -> Any:
    """Configure the GPU and return an unfitted LITEMV classifier for one seed.

    Parameters
    ----------
    seed : int
        Random state of the ensemble.

    Returns
    -------
    LITETimeClassifier
        Unfitted classifier with the default configuration.
    """
    config = dataclasses.replace(CONFIG, RANDOM_STATE=seed)
    configure_litemv_gpu(config)
    return create_litemv_model(config)
