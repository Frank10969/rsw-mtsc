from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from lib.constants import SAMPLE_ID_COLUMN
from models.tabpfn.features import (
    catch22_test_cache_path,
    catch22_train_cache_path,
    category_levels,
    combine_features,
    get_metadata_features_for_tabpfn,
    get_or_extract_catch22,
    to_tabpfn_numeric,
)
from models.tabpfn.models import TABPFN_ICL_ARTIFACT_FILE, TABPFN_ICL_FIT_MODE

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


def test_tabpfn_shared_constants_and_cache_paths(tmp_path) -> None:
    assert TABPFN_ICL_FIT_MODE == "fit_with_cache"
    assert TABPFN_ICL_ARTIFACT_FILE == "tabpfn_icl_context.npz"
    assert catch22_train_cache_path(tmp_path, 500) == tmp_path / "features" / "catch22_n500.npz"
    assert catch22_test_cache_path(tmp_path) == tmp_path / "features" / "catch22_test.npz"


def test_combine_features_and_numeric_encoding_roundtrip(tmp_path) -> None:
    catch22 = np.array([[1.0, 2.0], [3.0, 4.0]])
    meta = pd.DataFrame({"defect_group": ["OK", "Burnt Spot"], "point": ["p0", "p1"], "total_thickness": [1.5, 2.0]})
    combined = combine_features(catch22, ["c0", "c1"], meta)
    assert list(combined.columns) == ["c0", "c1", "point", "total_thickness"]

    levels = category_levels(combined)
    assert levels == {"point": ["p0", "p1"]}
    encoded = to_tabpfn_numeric(combined, levels)
    assert encoded["point"].tolist() == [0.0, 1.0]

    calls = 0

    def fake_extractor(X, channel_names, progress_desc="Catch22"):
        nonlocal calls
        calls += 1
        return catch22, ["c0", "c1"]

    cache_path = tmp_path / "features" / "catch22_n2.npz"
    X = np.zeros((2, 3, 8))
    first, names_1 = get_or_extract_catch22(X, cache_path, ["a", "b", "c"], extractor=fake_extractor)
    second, names_2 = get_or_extract_catch22(X, cache_path, ["a", "b", "c"], extractor=fake_extractor)
    assert calls == 1
    assert names_1 == names_2 == ["c0", "c1"]
    np.testing.assert_array_equal(first, second)
