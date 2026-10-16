from __future__ import annotations

import dataclasses
from typing import Any


@dataclasses.dataclass(frozen=True)
class ModelConfig:
    def asdict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)
