from __future__ import annotations

import numpy as np
import pandas as pd

from lib.splits.factory_data import apply_factory_filters

STEEL_COL = "material_type_Mild Steel"


ALUMINIUM_COL = "material_type_Other Metal"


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
