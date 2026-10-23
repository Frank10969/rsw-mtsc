from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class DatasetSchema:
    name: str
    channels: tuple[str, ...]
    phases: tuple[tuple[str, int], ...]
    channel_prefix: str
    exclude_keywords: tuple[str, ...]


__all__ = ["DatasetSchema"]
