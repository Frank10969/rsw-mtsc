from __future__ import annotations

import pandas as pd
import pytest

from lib.constants import SAMPLE_ID_COLUMN
from models.tabpfn.features import get_metadata_features_for_tabpfn

pytestmark = pytest.mark.usefixtures("empty_exclusions")

EMPTY_CONFIG = {"EXCLUDE_METADATA_COLUMNS": [], "EXCLUDE_COLUMN_KEYWORDS": []}


def synthetic_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            SAMPLE_ID_COLUMN: ["a:0", "a:1", "b:0"],
            "resistance": [[0.1, 0.2], [0.3, 0.4], [0.5, 0.6]],
            "wall_thickness": [1.2, 1.4, 1.6],
            "defect_group": ["OK", "surface", "OK"],
        }
    )


def test_sample_id_never_passes_the_default_metadata_selection():
    df = synthetic_frame()

    selected = get_metadata_features_for_tabpfn(df, "defect_group", ["resistance"])

    assert SAMPLE_ID_COLUMN not in selected.columns
    assert "wall_thickness" in selected.columns


def test_sample_id_never_passes_with_an_explicit_config():
    df = synthetic_frame()

    selected = get_metadata_features_for_tabpfn(df, "defect_group", ["resistance"], EMPTY_CONFIG)

    assert SAMPLE_ID_COLUMN not in selected.columns
