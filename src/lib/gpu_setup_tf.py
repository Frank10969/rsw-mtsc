import functools
import os
import time
from typing import Any

from lib.logging_setup import get_logger

logger = get_logger(__name__)

AEON_FIT_RETRY_DELAY_S = 0.5

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")


def setup_blackwell_env() -> None:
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
    import tensorflow as tf

    original_cast = tf.cast

    def safe_cast(x: Any, dtype: Any, name: str | None = None) -> Any:
        try:
            return original_cast(x, dtype, name=name)
        except (tf.errors.InternalError, tf.errors.UnimplementedError):
            with tf.device("/CPU:0"):
                return original_cast(x, dtype, name=name)

    tf.cast = safe_cast


def patch_tfkeras_randint() -> None:
    import random

    orig_randint = random.Random.randint

    def int_randint(self: random.Random, a: Any, b: Any) -> int:
        return orig_randint(self, int(a), int(b))

    random.Random.randint = int_randint  # type: ignore[method-assign]


def patch_aeon_seed_cast() -> None:
    import tensorflow as tf

    if getattr(tf.keras.utils.set_random_seed, "rsw_int_cast", False):
        return
    original_set_seed = tf.keras.utils.set_random_seed

    def safe_set_random_seed(seed: Any) -> None:
        original_set_seed(int(seed))

    safe_set_random_seed.rsw_int_cast = True  # type: ignore[attr-defined]
    tf.keras.utils.set_random_seed = safe_set_random_seed


def patch_aeon_fit_retry(classifier_cls: Any) -> None:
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


def configure_gpu(config: dict[str, Any]) -> None:
    setup_blackwell_env()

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

    if gpus:
        try:
            for gpu in gpus:
                if config.get("GPU_MEMORY_GROWTH", True):
                    tf.config.experimental.set_memory_growth(gpu, True)
                    logger.debug(f"GPU memory growth enabled for: {gpu.name}")

            for gpu in gpus:
                details = tf.config.experimental.get_device_details(gpu)
                cc = details.get("compute_capability", (0, 0))
                if cc[0] >= 12:
                    patch_cast_for_blackwell()
                    logger.info(f"Blackwell GPU detected (CC {cc[0]}.{cc[1]}). Cast CPU-fallback enabled.")
                    break

            policy_name = config.get("MIXED_PRECISION_POLICY")
            if config.get("MIXED_PRECISION", False) and not policy_name:
                policy_name = "mixed_float16"
            if policy_name:
                from tensorflow.keras import mixed_precision

                mixed_precision.set_global_policy(policy_name)
                logger.info("Mixed-precision policy set: %s", policy_name)

            if config.get("USE_XLA", False):
                tf.config.optimizer.set_jit(True)
                logger.info("XLA JIT compilation enabled.")

            logger.debug(f"GPU configured: {len(gpus)} device(s) available")
            for gpu in gpus:
                logger.debug(f"  - {gpu.name}")

        except RuntimeError as e:
            logger.warning("GPU configuration failed; memory growth may be off: %s", e)
    else:
        logger.debug("No GPU found. Using CPU.")
