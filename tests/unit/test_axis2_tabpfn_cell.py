from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from axes.axis2_architecture_scaling.core.cell_layout import load_train_meta_rows

pytestmark = pytest.mark.usefixtures("empty_exclusions")


def write_train_meta(split_dir, n_rows: int) -> None:
    split_dir.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(
        {
            "defect_group": ["OK"] * n_rows,
            "row_id": [f"row{i}" for i in range(n_rows)],
            "point": [f"p{i}" for i in range(n_rows)],
        }
    )
    df.to_parquet(split_dir / "train_meta.parquet")


def test_train_meta_alignment_selects_exact_local_indices_rows(tmp_path):
    split_dir = tmp_path / "split"
    write_train_meta(split_dir, n_rows=6)
    local_indices = np.array([4, 0, 2])

    rows = load_train_meta_rows(split_dir, local_indices)

    assert list(rows["row_id"]) == ["row4", "row0", "row2"]
    assert list(rows["point"]) == ["p4", "p0", "p2"]
