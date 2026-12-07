from __future__ import annotations

import numpy as np
import pandas as pd

from axes.axis2_architecture_scaling.core.cell_layout import load_train_meta_rows
from axes.axis2_architecture_scaling.core.hybrid_cell import build_view
from lib.columns import CHANNEL_COLUMNS
from models.tabpfn.features import combine_features


def write_train_meta(split_dir, n_rows: int) -> None:
    split_dir.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame({"row_id": [f"row{i}" for i in range(n_rows)], "point": [f"p{i}" for i in range(n_rows)]})
    df.to_parquet(split_dir / "train_meta.parquet")


def test_train_meta_alignment_selects_exact_local_indices_rows(tmp_path):
    split_dir = tmp_path / "split"
    write_train_meta(split_dir, n_rows=6)
    local_indices = np.array([4, 0, 2])

    rows = load_train_meta_rows(split_dir, local_indices)

    assert list(rows["row_id"]) == ["row4", "row0", "row2"]
    assert list(rows["point"]) == ["p4", "p0", "p2"]


def test_features_and_views_keep_each_case_with_its_own_metadata_row(empty_exclusions):
    meta = pd.DataFrame({"point": ["p0", "p1", "p2"]}, index=[7, 3, 5])
    case_ids = np.arange(3.0)

    combined = combine_features(case_ids.reshape(3, 1), ["c0"], meta)
    view = build_view(case_ids[:, None, None] * np.ones((3, len(CHANNEL_COLUMNS), 2)), meta)

    assert combined["point"].tolist() == ["p0", "p1", "p2"]
    assert view["point"].tolist() == ["p0", "p1", "p2"]
    assert combined["c0"].tolist() == [series[0] for series in view[CHANNEL_COLUMNS[0]]] == [0.0, 1.0, 2.0]
