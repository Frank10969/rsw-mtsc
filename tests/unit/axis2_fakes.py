from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

import numpy as np

STATUS_TIMESTAMP_START = "2026-07-10T00:00:00+00:00"
STATUS_TIMESTAMP_END = "2026-07-10T00:00:01+00:00"
STATUS_DURATION_S = 1.0


def write_cell(
    tree_root: Path,
    model: str,
    train_size: int,
    record: dict | None,
    probas: dict[str, np.ndarray] | None = None,
) -> Path:
    from axes.axis2_architecture_scaling.core.cell import append_probas
    from axes.axis2_architecture_scaling.core.cell_layout import cell_out_dir
    from lib.io import write_metrics

    out_dir = cell_out_dir(tree_root, model, train_size)
    out_dir.mkdir(parents=True, exist_ok=True)
    if record is not None:
        write_metrics(out_dir, record)
    if probas is not None:
        append_probas(out_dir, probas, {})
    return out_dir


def write_status(tree_root: Path, cells: Iterable[tuple]) -> None:
    from axes.axis2_architecture_scaling.core.cell_layout import RUN_STATUS_FILE
    from axes.axis2_architecture_scaling.run_axis2 import CellRecord, upsert_run_status

    Path(tree_root).mkdir(parents=True, exist_ok=True)
    for model, train_size, status, *error_type in cells:
        record = CellRecord(
            model,
            train_size,
            status,
            error_type[0] if error_type else None,
            STATUS_TIMESTAMP_START,
            STATUS_TIMESTAMP_END,
            STATUS_DURATION_S,
        )
        upsert_run_status(Path(tree_root) / RUN_STATUS_FILE, record)


HPO_FRAME_ROWS = 60
HPO_TRAIN_ROWS = 40
HPO_N_CLASSES = 3
HPO_CHANNELS = 3
HPO_SERIES_LENGTH = 4
HPO_LABEL_COLUMN = "label_copy"


def write_hpo_inputs(root: Path, train_size: int) -> tuple[Path, Path]:
    import pandas as pd

    from lib.splits.axis2.subsample_creation import subsample_npz_path
    from lib.splits.axis2.val_creation import VAL_FILE, val_dir
    from lib.splits.split_bundle import SPLIT_TRAIN_META_FILE
    from lib.splits.subsample import save_subsample_npz

    rng = np.random.default_rng(0)
    y = np.arange(HPO_FRAME_ROWS) % HPO_N_CLASSES
    split_dir = root / "split"
    split_dir.mkdir(parents=True)
    pd.DataFrame(
        {
            HPO_LABEL_COLUMN: y,
            "noise": rng.normal(size=HPO_FRAME_ROWS),
            "point": [f"p{i % HPO_N_CLASSES}" for i in range(HPO_FRAME_ROWS)],
        }
    ).to_parquet(split_dir / SPLIT_TRAIN_META_FILE)
    axis2_dir = root / "axis2"
    train_indices = np.arange(HPO_TRAIN_ROWS)
    val_indices = np.arange(HPO_TRAIN_ROWS, HPO_FRAME_ROWS)
    for indices, path in (
        (train_indices, subsample_npz_path(train_size, axis2_dir)),
        (val_indices, val_dir(axis2_dir) / VAL_FILE),
    ):
        X = np.zeros((len(indices), HPO_CHANNELS, HPO_SERIES_LENGTH), dtype=np.float32)
        point = np.array([f"p{i}" for i in indices])
        save_subsample_npz(X, y[indices], point, indices, path)
    return split_dir, axis2_dir
