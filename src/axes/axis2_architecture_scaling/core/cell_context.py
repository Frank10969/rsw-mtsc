from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class CellContext:
    train_size: int
    seed: int
    data_dir: Path
    split_dir: Path
    local_indices: np.ndarray
