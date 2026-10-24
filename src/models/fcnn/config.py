"""Hyperparameters of the FCNN baseline."""

import dataclasses

from lib.config_base import ModelConfig
from lib.constants import RANDOM_STATE


@dataclasses.dataclass(frozen=True)
class FCNNConfig(ModelConfig):
    """Frozen hyperparameters for the aeon MLP classifier and its GPU setup."""

    RANDOM_STATE: int = RANDOM_STATE
    USE_GPU: bool = True
    GPU_MEMORY_GROWTH: bool = True
    MIXED_PRECISION: bool = False
    USE_XLA: bool = False
    N_LAYERS: int = 3
    N_UNITS: int = 500
    N_EPOCHS: int = 2000
    BATCH_SIZE: int = 256
    SAVE_BEST_MODEL: bool = True
    MODEL_PATH: str = "./fcnn_aeon_models/"
    BEST_FILE_NAME: str = "best_fcnn_model"
    VERBOSE: int = 1


CONFIG = FCNNConfig()
