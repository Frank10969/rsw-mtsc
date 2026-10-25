"""Figure tables of axis 1 as CSV, exported from the results of one run."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from axes.axis1_preprocessing.core.pipelines import PIPELINE_LEVELS
from axes.axis1_preprocessing.core.point_reference import OUTPUT_FILE as POINT_REFERENCE_FILE
from axes.axis1_preprocessing.plots import result_figures as rf
from axes.axis1_preprocessing.run_figures import DATA_DIR
from lib.logging_setup import configure_root, get_logger
from lib.visualization.confusion import confusion_row_shares

logger = get_logger(__name__)

# Keys as written by core.seed_runs, which imports the POSIX-only resource module and so is not imported here.
SUMMARY_FILE = "summary.json"
TEST_KEY = "rerun_test_{metric}"
GAP_KEY = "rerun_generalization_gap_{metric}"
TEST_MATRIX_KEY = "rerun_test_confusion_matrix"


def read_json(path: Path) -> Any:
    """Read a UTF-8 JSON file."""
    return json.loads(path.read_text(encoding="utf-8"))


def cell_table(summary: dict, key: str) -> pd.DataFrame:
    """Return mean, min and max over the seeds per metric, trim and normalization.

    Parameters
    ----------
    summary : dict
        Run summary with seed reruns under ``results[].per_seed``.
    key : str
        Seed key with a ``{metric}`` placeholder, for example ``TEST_KEY``.

    Returns
    -------
    DataFrame
        Columns ``metric``, ``trim``, ``norm``, ``mean``, ``min``, ``max``.
    """
    rows = []
    for record in summary["results"]:
        trim, norm = PIPELINE_LEVELS[record["pipeline"]]
        for metric in rf.METRICS:
            values = np.array([entry[key.format(metric=metric)] for entry in record["per_seed"]], dtype=float)
            rows.append(
                {
                    rf.METRIC_COLUMN: metric,
                    rf.TRIM_COLUMN: trim,
                    rf.NORM_COLUMN: norm,
                    rf.MEAN_COLUMN: values.mean(),
                    rf.MIN_COLUMN: values.min(),
                    rf.MAX_COLUMN: values.max(),
                }
            )
    return pd.DataFrame(rows)


def confusion_table(summary: dict) -> pd.DataFrame:
    """Return count and row share of the seed sum and the share range over seeds per cell and class pair."""
    classes = summary["class_names"]
    rows = []
    for record in summary["results"]:
        trim, norm = PIPELINE_LEVELS[record["pipeline"]]
        stack = np.array([entry[TEST_MATRIX_KEY] for entry in record["per_seed"]], dtype=float)
        counts = stack.sum(axis=0)
        shares = confusion_row_shares(counts)
        seed_shares = np.stack([confusion_row_shares(matrix) for matrix in stack])
        for (i, j), count in np.ndenumerate(counts):
            rows.append(
                {
                    rf.TRIM_COLUMN: trim,
                    rf.NORM_COLUMN: norm,
                    rf.TRUE_COLUMN: classes[i],
                    rf.PREDICTED_COLUMN: classes[j],
                    rf.COUNT_COLUMN: int(count),
                    rf.SHARE_COLUMN: shares[i, j],
                    rf.SHARE_MIN_COLUMN: seed_shares[:, i, j].min(),
                    rf.SHARE_MAX_COLUMN: seed_shares[:, i, j].max(),
                }
            )
    return pd.DataFrame(rows)


def export_figure_data(run_dir: Path, out_dir: Path) -> list[Path]:
    """Write the three axis 1 figure tables of ``run_dir`` to ``out_dir``.

    Parameters
    ----------
    run_dir : Path
        Run directory with ``summary.json`` and ``point_majority_subsample.json``.
    out_dir : Path
        Output directory, created if missing.

    Returns
    -------
    list of Path
        Written CSV files.

    Raises
    ------
    ValueError
        If the point baseline was scored on a different test set than the run.
    """
    summary = read_json(run_dir / SUMMARY_FILE)
    reference = read_json(run_dir / POINT_REFERENCE_FILE)
    if reference["n_test"] != summary["n_test"]:
        raise ValueError(f"Point baseline n_test={reference['n_test']} differs from run n_test={summary['n_test']}")
    primary = cell_table(summary, TEST_KEY)
    primary[rf.BASELINE_COLUMN] = primary[rf.METRIC_COLUMN].map(reference["metrics"])
    tables = {
        rf.STEM_PRIMARY: primary,
        rf.STEM_GAP: cell_table(summary, GAP_KEY),
        rf.STEM_CONFUSION: confusion_table(summary),
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for stem, table in tables.items():
        path = out_dir / f"{stem}{rf.CSV_SUFFIX}"
        table.to_csv(path, index=False)
        logger.info("Figure table written: %s", path)
        paths.append(path)
    return paths


def main() -> None:
    """Export the axis 1 figure tables from the command line."""
    configure_root()
    parser = argparse.ArgumentParser(description="Export the axis 1 figure tables from a run directory.")
    parser.add_argument("--run-dir", type=Path, required=True, help="axis 1 run directory with summary.json")
    parser.add_argument("--out-dir", type=Path, default=DATA_DIR, help="folder for the CSV tables")
    args = parser.parse_args()
    export_figure_data(args.run_dir, args.out_dir)


if __name__ == "__main__":
    main()
