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
