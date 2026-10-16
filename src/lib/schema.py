from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class DatasetSchema:
    name: str
    channels: tuple[str, ...]
    phases: tuple[tuple[str, int], ...]
    channel_prefix: str
    exclude_keywords: tuple[str, ...]

    @property
    def total_length(self) -> int:
        return sum(length for _, length in self.phases)


__all__ = ["DatasetSchema"]
