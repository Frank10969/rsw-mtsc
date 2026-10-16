from __future__ import annotations

import dataclasses

import pytest


def test_dataset_schema_is_frozen_dataclass():
    from lib.schema import DatasetSchema

    assert dataclasses.is_dataclass(DatasetSchema)
    fields = {f.name for f in dataclasses.fields(DatasetSchema)}
    assert fields == {"name", "channels", "phases", "channel_prefix", "exclude_keywords"}

    sample = DatasetSchema(
        name="test",
        channels=("a", "b"),
        phases=(("MAIN", 100),),
        channel_prefix="ALL",
        exclude_keywords=("X",),
    )
    with pytest.raises(dataclasses.FrozenInstanceError):
        sample.name = "changed"
