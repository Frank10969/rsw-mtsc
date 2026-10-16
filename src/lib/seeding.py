from __future__ import annotations

import os
import random
from collections.abc import Mapping
from typing import Any

import numpy as np


def setup_rng(config: Mapping[str, Any] | int, *, torch_deterministic: bool = False) -> None:
    if isinstance(config, int):
        seed = config
    else:
        if "RANDOM_STATE" not in config:
            raise KeyError("config must contain a 'RANDOM_STATE' key")
        seed = int(config["RANDOM_STATE"])

    random.seed(seed)
    np.random.seed(seed)  # noqa: NPY002
    os.environ["PYTHONHASHSEED"] = str(seed)

    if torch_deterministic:
        try:
            import torch

            torch.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
            if torch.cuda.is_available():
                torch.cuda.synchronize()
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
        except ImportError:
            pass
