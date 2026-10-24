"""Hyperparameters of the LITEMV ensemble."""

import dataclasses

from lib.config_base import ModelConfig
from lib.constants import RANDOM_STATE


@dataclasses.dataclass(frozen=True)
class LITEMVConfig(ModelConfig):
    """Frozen hyperparameters for the aeon LITETime classifier and its GPU setup."""

    RANDOM_STATE: int = RANDOM_STATE
    USE_GPU: bool = True
    GPU_MEMORY_GROWTH: bool = True
    MIXED_PRECISION: bool = False
    MIXED_PRECISION_POLICY: str | None = "mixed_bfloat16"
    USE_XLA: bool = True
    N_CLASSIFIERS: int = 5
    N_EPOCHS: int = 1500
    BATCH_SIZE: int = 256
    N_FILTERS: int = 32
    KERNEL_SIZE: int = 40
    USE_LITEMV: bool = True
    SAVE_BEST_MODEL: bool = True
    MODEL_PATH: str = "./litemv_aeon_models/"
    BEST_FILE_NAME: str = "best_litemv_model"
    CHECKPOINT_EVERY_N_EPOCHS: int = 100
    CHECKPOINT_DIR: str = "./litemv_checkpoints/"
    VERBOSE: int = 1


CONFIG = LITEMVConfig()
