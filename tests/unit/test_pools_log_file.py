from __future__ import annotations

from pathlib import Path

import pytest

from lib.splits.axis3 import create_pools
from lib.splits.factory_data import SplitCreationError

LOG_FILE = "create_homogeneous_pools.log"


def test_main_logs_into_the_axis3_directory_and_exits_one_without_a_population(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    axis3_root = tmp_path / "axis3"
    log_files = []

    def refuse_population() -> None:
        raise SplitCreationError("no population")

    monkeypatch.setattr(create_pools, "require_factory_files", lambda: None)
    monkeypatch.setattr(create_pools, "axis3_dir", lambda: axis3_root)
    monkeypatch.setattr(create_pools, "configure_root", lambda log_file: log_files.append(log_file))
    monkeypatch.setattr(create_pools, "load_population", refuse_population)

    with pytest.raises(SystemExit) as exit_info:
        create_pools.main()

    assert exit_info.value.code == 1
    assert log_files == [axis3_root / LOG_FILE]
    assert axis3_root.is_dir()
