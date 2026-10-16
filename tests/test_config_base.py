from __future__ import annotations

import dataclasses

import pytest

from lib.config_base import ModelConfig


@dataclasses.dataclass(frozen=True)
class DemoConfig(ModelConfig):
    TARGET_COLUMN: str = "defect_class"
    RANDOM_STATE: int = 42
    NORM_TYPE: str | None = None


def test_config_is_attribute_only() -> None:
    cfg = DemoConfig()
    assert cfg.TARGET_COLUMN == "defect_class"
    assert not hasattr(cfg, "get")
    with pytest.raises(TypeError):
        cfg["TARGET_COLUMN"]  # type: ignore[index]
    assert cfg.asdict() == {"TARGET_COLUMN": "defect_class", "RANDOM_STATE": 42, "NORM_TYPE": None}
    assert list(cfg.asdict()) == ["TARGET_COLUMN", "RANDOM_STATE", "NORM_TYPE"]


def test_replace_merge_is_typed_and_loud() -> None:
    cfg = DemoConfig()
    merged = dataclasses.replace(cfg, RANDOM_STATE=7)
    assert merged.RANDOM_STATE == 7
    assert merged.TARGET_COLUMN == "defect_class"
    with pytest.raises(TypeError):
        dataclasses.replace(cfg, UNKNOWN_FIELD=1)  # type: ignore[call-arg]
