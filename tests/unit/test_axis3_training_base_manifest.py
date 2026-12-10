from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from axes.axis3_heterogeneity.core.training_base_io import TrainingBase, build_training_base_manifest
from lib.splits.axis3 import GLOBAL_CUT, LEVEL_DHI

SEED = 5
MAX_AGE = timedelta(minutes=5)


@pytest.fixture
def manifest(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict:
    monkeypatch.setenv("DATA_DIR", str(tmp_path / "data"))
    return build_training_base_manifest(TrainingBase(LEVEL_DHI), GLOBAL_CUT, "full", SEED, "fit_preprocessors", {})


def test_manifest_timestamp_is_the_current_utc_time_in_iso_format(manifest: dict) -> None:
    timestamp = datetime.fromisoformat(manifest["timestamp"])

    assert manifest["timestamp"].endswith("+00:00")
    assert timestamp.utcoffset() == timedelta(0)
    assert timedelta(0) <= datetime.now(UTC) - timestamp < MAX_AGE


def test_manifest_timestamp_is_the_last_key(manifest: dict) -> None:
    assert list(manifest)[-1] == "timestamp"
    assert manifest["training_base"] == "dhi"
    assert manifest["fit_mode"] == "fit_preprocessors"
