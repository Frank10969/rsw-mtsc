from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from lib.splits.axis3 import create_pools
from lib.splits.axis3.layout import (
    CUTS,
    DEFECT_GROUP_COL,
    FOUR_CLASSES,
    GLOBAL_CUT,
    LOCAL_CUT,
    SAMPLE_ID_COL,
    SPLIT_COL,
    THICKNESS_BIN_COL,
    THICKNESS_LABELS,
    axis3_dir,
    cut_dir,
)
from lib.splits.sample_identity import (
    AHSS_COL,
    CONV_LOW_CARBON_COL,
    IF_COL,
    MATERIAL_GROUPS,
    MILD_COL,
    PHS_COL,
    RAW_MATERIAL_COLS,
)

ROWS_PER_CELL = 4
SIGNAL_LENGTH = 6
THICKNESS_VALUES = {"t1": 1.0, "t2": 2.0}
MATERIAL_COLUMN = {"conv_steel": MILD_COL, "ahss": AHSS_COL, "phs": PHS_COL}
POOLS_PER_CUT = len(MATERIAL_GROUPS) * len(THICKNESS_LABELS)


def factory_frame(factory: str, extra_label: str | None) -> pd.DataFrame:
    rows = []
    for material in MATERIAL_GROUPS:
        for label in FOUR_CLASSES:
            for thickness in THICKNESS_VALUES.values():
                for index in range(ROWS_PER_CELL):
                    row = dict.fromkeys(RAW_MATERIAL_COLS, 0)
                    row[MATERIAL_COLUMN[material]] = 1
                    signal = [float(index + step) for step in range(SIGNAL_LENGTH)]
                    rows.append(
                        {
                            **row,
                            "point": f"{factory}_{material}_{label}_{thickness}_{index % 2}",
                            DEFECT_GROUP_COL: label,
                            "defect_class": label,
                            "total_thickness": thickness,
                            "preimpulse": False,
                            "resistance": signal,
                            "displacement": signal,
                            "force": signal,
                        }
                    )
    frame = pd.DataFrame(rows)
    if extra_label is not None:
        frame = pd.concat([frame, frame.iloc[:2].assign(**{DEFECT_GROUP_COL: extra_label})], ignore_index=True)
    return frame


@pytest.fixture
def factory_files(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    factory_b = data_dir / "factory_b.parquet"
    factory_a = data_dir / "factory_a.parquet"
    factory_frame("b", None).to_parquet(factory_b, index=False)
    factory_frame("a", "Not Evaluable").to_parquet(factory_a, index=False)
    monkeypatch.setenv("DATA_DIR", str(data_dir))
    monkeypatch.setenv("FACTORY_B_FILE", str(factory_b))
    monkeypatch.setenv("FACTORY_A_FILE", str(factory_a))
    monkeypatch.setattr(create_pools, "configure_root", lambda **kwargs: None)
    return data_dir


def test_pipeline_writes_pools_manifests_and_levels_for_both_cuts(factory_files: Path) -> None:
    create_pools.main()

    per_factory = len(MATERIAL_GROUPS) * len(FOUR_CLASSES) * len(THICKNESS_VALUES) * ROWS_PER_CELL
    total = 2 * per_factory
    assert sorted(path.name for path in axis3_dir().iterdir() if path.is_dir()) == sorted(CUTS)
    for cut in CUTS:
        pool_files = sorted(path.name for path in cut_dir(cut, "pools").iterdir())
        assert pool_files == sorted(
            f"pool_{material}_{tbin}.parquet" for material in MATERIAL_GROUPS for tbin in THICKNESS_LABELS
        )
        assert len(pool_files) == POOLS_PER_CUT
        pools = pd.concat([pd.read_parquet(cut_dir(cut, "pools") / name) for name in pool_files], ignore_index=True)
        assert len(pools) == total
        assert pools[SAMPLE_ID_COL].is_unique
        assert set(pools["factory"]) == {"A", "B"}
        assert set(pools[DEFECT_GROUP_COL]) == set(FOUR_CLASSES)
        assert CONV_LOW_CARBON_COL in pools.columns
        assert MILD_COL not in pools.columns
        assert IF_COL not in pools.columns
        assert pools["resistance"].map(len).eq(SIGNAL_LENGTH + 250).all()
        assert pools["displacement"].map(len).eq(SIGNAL_LENGTH).all()
        assert pools["force"].map(len).eq(SIGNAL_LENGTH).all()
        for column in ("thickness_bin_global", "thickness_bin_local"):
            assert set(pools[column]) == set(THICKNESS_LABELS)

        splits = sorted(path.name for path in cut_dir(cut, "splits").iterdir())
        assert len([name for name in splits if name.startswith("datasheet_")]) == POOLS_PER_CUT
        for split in ("train", "test"):
            assert f"manifest_dhi_{split}.parquet" in splits
            for material in MATERIAL_GROUPS:
                assert f"manifest_dm_{material}_{split}.parquet" in splits

        dhi_train = pd.read_parquet(cut_dir(cut, "dhi") / "train.parquet")
        dhi_test = pd.read_parquet(cut_dir(cut, "dhi") / "test.parquet")
        assert len(dhi_train) + len(dhi_test) == total
        assert set(dhi_train[SAMPLE_ID_COL]).isdisjoint(dhi_test[SAMPLE_ID_COL])
        manifest_test = pd.read_parquet(cut_dir(cut, "splits") / "manifest_dhi_test.parquet")
        assert set(manifest_test[SAMPLE_ID_COL]) == set(dhi_test[SAMPLE_ID_COL])
        assert set(manifest_test[SPLIT_COL]) == {"test"}
        assert set(manifest_test[THICKNESS_BIN_COL]) == set(THICKNESS_LABELS)
        for material in MATERIAL_GROUPS:
            for split in ("train", "test"):
                dm = pd.read_parquet(cut_dir(cut, "dm") / f"{material}_{split}.parquet")
                assert set(dm["material_group"]) == {material}
                assert not np.isnan(dm["total_thickness"]).any()


def test_pipeline_buckets_rows_by_material_and_thickness(factory_files: Path) -> None:
    create_pools.main()

    for cut in (GLOBAL_CUT, LOCAL_CUT):
        for material in MATERIAL_GROUPS:
            for tbin, thickness in THICKNESS_VALUES.items():
                pool = pd.read_parquet(cut_dir(cut, "pools") / f"pool_{material}_{tbin}.parquet")
                assert set(pool["total_thickness"]) == {thickness}
                assert set(pool["material_group"]) == {material}
                assert len(pool) == 2 * len(FOUR_CLASSES) * ROWS_PER_CELL
