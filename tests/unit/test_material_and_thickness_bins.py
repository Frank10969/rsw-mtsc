from __future__ import annotations

import itertools

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from lib.splits.axis3 import pool_build
from lib.splits.axis3.binning import assign_local_thickness_bins
from lib.splits.axis3.layout import THICKNESS_COL
from lib.splits.sample_identity import (
    AHSS_COL,
    CONV_LOW_CARBON_COL,
    IF_COL,
    MATERIAL_GROUP_COL,
    MILD_COL,
    PHS_COL,
    RAW_MATERIAL_COLS,
    assign_material_group,
    consolidate_conv_material,
)

MARKER_VALUES = [0, 1, 0.5, -1, np.nan, None]


def expected_group(phs: object, ahss: object) -> str:
    if phs is not None and not np.isnan(phs) and phs > 0:
        return "phs"
    if ahss is not None and not np.isnan(ahss) and ahss > 0:
        return "ahss"
    return "conv_steel"


def marker_frame() -> pd.DataFrame:
    pairs = list(itertools.product(MARKER_VALUES, MARKER_VALUES))
    return pd.DataFrame(
        {
            PHS_COL: np.array([phs for phs, _ in pairs], dtype=float),
            AHSS_COL: np.array([ahss for _, ahss in pairs], dtype=float),
        },
        index=pd.RangeIndex(10, 10 + len(pairs)),
    )


def test_material_group_covers_every_marker_combination() -> None:
    frame = marker_frame()
    pairs = list(itertools.product(MARKER_VALUES, MARKER_VALUES))

    result = assign_material_group(frame)

    assert list(result) == [expected_group(phs, ahss) for phs, ahss in pairs]
    assert list(result.index) == list(frame.index)
    assert result.dtype == object


def test_conventional_steel_indicator_merges_mild_and_if_columns() -> None:
    pairs = list(itertools.product(MARKER_VALUES, MARKER_VALUES))
    frame = pd.DataFrame(
        {
            MILD_COL: np.array([mild for mild, _ in pairs], dtype=float),
            IF_COL: np.array([if_steel for _, if_steel in pairs], dtype=float),
            "other": range(len(pairs)),
        }
    )

    result = consolidate_conv_material(frame)

    def positive(value: object) -> bool:
        return value is not None and not np.isnan(value) and value > 0

    assert list(result[CONV_LOW_CARBON_COL]) == [int(positive(a) or positive(b)) for a, b in pairs]
    assert result[CONV_LOW_CARBON_COL].dtype == np.dtype("int8")
    assert MILD_COL not in result.columns
    assert IF_COL not in result.columns
    assert list(result["other"]) == list(range(len(pairs)))


def test_local_thickness_bins_use_the_edges_of_each_material_group() -> None:
    edges = {"conv_steel": [-np.inf, 1.5, np.inf], "ahss": [-np.inf, 2.5, np.inf]}
    frame = pd.DataFrame(
        {
            MATERIAL_GROUP_COL: ["conv_steel", "ahss", "conv_steel", "ahss", "conv_steel", "ahss"],
            THICKNESS_COL: [1.0, 1.0, 1.5, 2.5, 2.0, 3.0],
        },
        index=[5, 6, 7, 8, 9, 10],
    )

    result = assign_local_thickness_bins(frame, edges)

    assert result.to_dict() == {5: "t1", 6: "t1", 7: "t1", 8: "t1", 9: "t2", 10: "t2"}


def test_local_thickness_bins_label_missing_thickness_as_nan_text() -> None:
    edges = {"conv_steel": [-np.inf, 1.5, np.inf]}
    frame = pd.DataFrame({MATERIAL_GROUP_COL: ["conv_steel", "conv_steel"], THICKNESS_COL: [np.nan, 2.0]})

    result = assign_local_thickness_bins(frame, edges)

    assert list(result) == ["nan", "t2"]


def write_factory_file(path, columns: list[str]) -> None:
    pq.write_table(pa.table({name: [0] for name in columns}), path)


COMMON_REQUIRED = [*RAW_MATERIAL_COLS, "resistance", "displacement", "force", THICKNESS_COL]


@pytest.fixture
def factory_schemas(tmp_path, monkeypatch):
    def write(columns_b: list[str], columns_a: list[str]) -> None:
        write_factory_file(tmp_path / "b.parquet", columns_b)
        write_factory_file(tmp_path / "a.parquet", columns_a)
        monkeypatch.setenv("FACTORY_B_FILE", str(tmp_path / "b.parquet"))
        monkeypatch.setenv("FACTORY_A_FILE", str(tmp_path / "a.parquet"))

    return write


def test_common_columns_keep_factory_b_order(factory_schemas) -> None:
    required = [*COMMON_REQUIRED, "defect_group", "defect_class", "point"]
    factory_schemas([*required, "only_b", "zeta", "alpha"], ["alpha", "only_a", *reversed(required), "zeta"])

    assert pool_build.common_columns() == [*required, "zeta", "alpha"]


def test_common_columns_name_the_first_missing_required_column(factory_schemas) -> None:
    required = [*COMMON_REQUIRED, "defect_group", "defect_class", "point"]
    factory_schemas(required, [name for name in required if name not in (MILD_COL, "force")])

    with pytest.raises(KeyError, match=f"Required column '{MILD_COL}' not present in both factories"):
        pool_build.common_columns()
