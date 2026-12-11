"""TensorFlow GPU setup and compatibility patches for Keras and aeon."""

import functools
import os
import time
from typing import Any

from lib.logging_setup import get_logger

logger = get_logger(__name__)

AEON_FIT_RETRY_DELAY_S = 0.5

AEON_PATCH_TARGET_VERSION = "1.3.0"  # aeon of the TensorFlow container, differs from the venv pin

# set at import of this module, only effective before the first tensorflow import
# level 2 hides INFO and WARNING messages
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")


def setup_blackwell_env() -> None:
    """Point XLA and PATH at the pip-installed CUDA ``ptxas`` if present."""
    try:
        import nvidia.cuda_nvcc as nvcc

        cuda_nvcc_dir = next(iter(nvcc.__path__))
        ptxas_bin = os.path.join(cuda_nvcc_dir, "bin", "ptxas")
        if os.path.isfile(ptxas_bin):
            os.environ.setdefault(
                "XLA_FLAGS",
                f"--xla_gpu_cuda_data_dir={cuda_nvcc_dir}",
            )
            os.environ["PATH"] = os.path.join(cuda_nvcc_dir, "bin") + os.pathsep + os.environ.get("PATH", "")
    except ImportError:
        pass


def patch_cast_for_blackwell() -> None:
    """Make ``tf.cast`` retry on the CPU when the GPU kernel fails."""
    import tensorflow as tf

    # configure_gpu runs once per seed, so a wrapped tf.cast must not be wrapped again
    if getattr(tf.cast, "rsw_cpu_fallback", False):
        return
    original_cast = tf.cast

    def safe_cast(x: Any, dtype: Any, name: str | None = None) -> Any:
        try:
            return original_cast(x, dtype, name=name)
        except (tf.errors.InternalError, tf.errors.UnimplementedError):
            with tf.device("/CPU:0"):
                return original_cast(x, dtype, name=name)

    safe_cast.rsw_cpu_fallback = True  # type: ignore[attr-defined]
    tf.cast = safe_cast


def patch_tfkeras_randint() -> None:
    """Replace ``random.Random.randint`` process-wide to cast bounds to int.

    Replaces the standard-library method for the whole process so callers
    passing float bounds succeed. ``configure_gpu`` calls it even without a
    GPU.
    """
    import random

    # configure_gpu runs once per seed, so a wrapped randint must not be wrapped again
    if getattr(random.Random.randint, "rsw_int_bounds", False):
        return
    orig_randint = random.Random.randint

    def int_randint(self: random.Random, a: Any, b: Any) -> int:
        return orig_randint(self, int(a), int(b))

    int_randint.rsw_int_bounds = True  # type: ignore[attr-defined]
    random.Random.randint = int_randint  # type: ignore[method-assign]


def patch_aeon_seed_cast() -> None:
    """Patch ``tf.keras.utils.set_random_seed`` once to cast seeds to int."""
    import tensorflow as tf

    if getattr(tf.keras.utils.set_random_seed, "rsw_int_cast", False):
        return
    original_set_seed = tf.keras.utils.set_random_seed

    def safe_set_random_seed(seed: Any) -> None:
        original_set_seed(int(seed))

    safe_set_random_seed.rsw_int_cast = True  # type: ignore[attr-defined]
    tf.keras.utils.set_random_seed = safe_set_random_seed


def patch_aeon_fit_retry(classifier_cls: Any) -> None:
    """Patch ``classifier_cls._fit`` so that it retries once after an OSError.

    Before the retry, the classifier's ``file_path`` directory is recreated.
    """
    if getattr(classifier_cls, "rsw_patched", False):
        return
    original_fit = classifier_cls._fit

    @functools.wraps(original_fit)
    def fit_retry(self: Any, X: Any, y: Any) -> Any:
        try:
            return original_fit(self, X, y)
        except OSError:
            time.sleep(AEON_FIT_RETRY_DELAY_S)
            os.makedirs(self.file_path, exist_ok=True)
            return original_fit(self, X, y)

    classifier_cls._fit = fit_retry
    classifier_cls.rsw_patched = True


def enable_cast_fallback_on_blackwell(gpus: list[Any]) -> None:
    """Patch ``tf.cast`` if one of the GPUs is a Blackwell card."""
    import tensorflow as tf

    for gpu in gpus:
        details = tf.config.experimental.get_device_details(gpu)
        cc = details.get("compute_capability", (0, 0))  # (0, 0) for a device without a reported capability
        # compute capability 12 (Blackwell)
        # some cast kernels fail on the GPU
        if cc[0] >= 12:
            patch_cast_for_blackwell()
            logger.info("Blackwell GPU detected (CC %d.%d). Cast CPU-fallback enabled.", cc[0], cc[1])
            # the patch is global
            # one card is enough
            return


def set_mixed_precision(config: dict[str, Any]) -> None:
    """Set the Keras mixed-precision policy if the config asks for one."""
    policy_name = config.get("MIXED_PRECISION_POLICY")
    # the flag alone selects float16
    if config.get("MIXED_PRECISION", False) and not policy_name:
        policy_name = "mixed_float16"
    if not policy_name:
        return

    from tensorflow.keras import mixed_precision

    mixed_precision.set_global_policy(policy_name)
    logger.info("Mixed-precision policy set: %s", policy_name)


def configure_gpu(config: dict[str, Any]) -> None:
    """Configure TensorFlow devices, mixed precision and XLA.

    Also binds ``tf.keras`` to standalone Keras when installed and applies
    ``setup_blackwell_env`` and ``patch_tfkeras_randint``.

    Parameters
    ----------
    config : dict
        ``USE_GPU`` (default True, False hides all GPUs), ``GPU_MEMORY_GROWTH``
        (default True), ``MIXED_PRECISION_POLICY`` (Keras policy name, applied if
        set), ``MIXED_PRECISION`` (default False, True without a policy name
        selects ``mixed_float16``) and ``USE_XLA`` (default False).
    """
    setup_blackwell_env()  # XLA_FLAGS and PATH must be set before tensorflow loads

    import tensorflow as tf

    try:
        import keras

        tf.keras = keras
    except ImportError:
        pass

    patch_tfkeras_randint()

    if not config.get("USE_GPU", True):
        tf.config.set_visible_devices([], "GPU")
        logger.debug("GPU disabled. Using CPU.")
        return

    gpus = tf.config.list_physical_devices("GPU")
    if not gpus:
        logger.debug("No GPU found. Using CPU.")
        return

    # set_memory_growth raises RuntimeError once the GPUs are initialized, as on later seeds
    try:
        if config.get("GPU_MEMORY_GROWTH", True):
            for gpu in gpus:
                tf.config.experimental.set_memory_growth(gpu, True)
                logger.debug("GPU memory growth enabled for: %s", gpu.name)

        enable_cast_fallback_on_blackwell(gpus)
        set_mixed_precision(config)

        if config.get("USE_XLA", False):
            tf.config.optimizer.set_jit(True)
            logger.info("XLA JIT compilation enabled.")

        logger.debug("GPU configured: %d device(s) available", len(gpus))
        for gpu in gpus:
            logger.debug("  - %s", gpu.name)
    except RuntimeError as e:
        logger.warning("GPU configuration failed; memory growth may be off: %s", e)
