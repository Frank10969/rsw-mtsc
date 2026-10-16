from __future__ import annotations

import logging

import numpy as np
import pandas as pd
import pytest

from lib.splits.factory_data import apply_factory_filters

STEEL_COL = "material_type_Mild Steel"


ALUMINIUM_COL = "material_type_Other Metal"


EXPECTED_STAGES = [
    "Non-steel welds (aluminium or unknown material)",
    "Missing label (defect_group/defect_class)",
    "Factory-specific defect groups",
    "Incomplete metadata",
    "Incomplete signals",
]


def frame() -> pd.DataFrame:
    rows = [
        ("keep_ok", 1, 0, "OK", "OK", 1.0, [0.0, 1.0]),
        ("keep_mapped", 1, 0, "Open/Loose/Small Nugget", "Example Class", 1.0, [0.0, 1.0]),
        ("drop_aluminium", 0, 1, "OK", "OK", 1.0, [0.0, 1.0]),
        ("drop_unlabelled", 1, 0, None, None, 1.0, [0.0, 1.0]),
        ("drop_excluded_group", 1, 0, "Not Evaluable", "Not Evaluable", 1.0, [0.0, 1.0]),
        ("drop_nan_metadata", 1, 0, "OK", "OK", np.nan, [0.0, 1.0]),
        ("drop_nan_signal", 1, 0, "OK", "OK", 1.0, [0.0, np.nan]),
    ]
    return pd.DataFrame(
        rows,
        columns=["point", STEEL_COL, ALUMINIUM_COL, "defect_group", "defect_class", "weld_energy", "resistance"],
    )


def run(on_step=None) -> pd.DataFrame:
    return apply_factory_filters(
        frame(),
        "B",
        {"Open/Loose/Small Nugget": "Critical Error"},
        {"Not Evaluable"},
        on_step=on_step,
    )


def test_keeps_only_the_rows_the_productive_chain_keeps():
    result = run()
    assert sorted(result["point"]) == ["keep_mapped", "keep_ok"]


def test_applies_the_defect_group_merge_map():
    result = run().set_index("point")
    assert result.loc["keep_mapped", "defect_group"] == "Critical Error"
    assert result.loc["keep_ok", "defect_group"] == "OK"


def test_on_step_reports_every_stage_in_order():
    seen: list[tuple[str, int]] = []
    run(on_step=lambda name, df: seen.append((name, len(df))))

    assert [name for name, _ in seen] == EXPECTED_STAGES
    assert [count for _, count in seen] == [6, 5, 4, 3, 2]


def test_factory_column_is_stamped():
    assert set(run()["factory"]) == {"B"}


def test_pool_runner_exits_1_with_the_library_message(monkeypatch, caplog, tmp_path):
    from lib.splits import run_create_homogeneous_pools as runner
    from lib.splits.factory_data import SplitCreationError

    def no_steel_columns():
        raise SplitCreationError("B: none of the steel material_type columns present")

    monkeypatch.setattr(runner, "require_factory_files", lambda: None)
    monkeypatch.setattr(runner, "axis3_dir", lambda: tmp_path)
    monkeypatch.setattr(runner, "configure_root", lambda **kwargs: None)
    monkeypatch.setattr(runner, "load_population", no_steel_columns)
    with caplog.at_level(logging.ERROR), pytest.raises(SystemExit) as excinfo:
        runner.main()
    assert excinfo.value.code == 1
    assert "B: none of the steel material_type columns present" in caplog.text
