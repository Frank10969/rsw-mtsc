"""Figure tables of axis 1 as CSV, exported from the results of one run."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from axes.axis1_preprocessing.core.pipelines import PIPELINE_LEVELS
from axes.axis1_preprocessing.core.point_reference import OUTPUT_FILE as POINT_REFERENCE_FILE
from axes.axis1_preprocessing.core.seed_runs import MATRIX_KEYS, SUMMARY_FILE
from axes.axis1_preprocessing.plots import result_figures as rf
from axes.axis1_preprocessing.run_figures import DATA_DIR
from lib.io import read_json
from lib.logging_setup import configure_root
from lib.visualization.confusion import confusion_row_shares
from lib.visualization.layout import write_table

TEST_KEY = "test_{metric}"
GAP_KEY = "generalization_gap_{metric}"
TEST_MATRIX_KEY = MATRIX_KEYS[0]


def read_seed_field(entry: dict[str, Any], field: str) -> Any:
    """Return a seed field, falling back to an archived ``rerun_`` key."""
    return entry[field] if field in entry else entry[f"rerun_{field}"]


def cell_table(summary: dict, key: str) -> pd.DataFrame:
    """Return mean, min and max over the seeds per metric, trim and normalization.

    Parameters
    ----------
    summary : dict
        Run summary with seed entries under ``results[].per_seed``.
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
            field = key.format(metric=metric)
            values = np.array([read_seed_field(entry, field) for entry in record["per_seed"]], dtype=float)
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
    """Return seed-sum count, row share and seed share range per class pair."""
    classes = summary["class_names"]
    rows = []
    for record in summary["results"]:
        trim, norm = PIPELINE_LEVELS[record["pipeline"]]
        stack = np.array([read_seed_field(entry, TEST_MATRIX_KEY) for entry in record["per_seed"]], dtype=float)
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
    if summary is None:
        raise ValueError(f"Missing or unreadable {SUMMARY_FILE} in {run_dir}")
    if reference is None:
        raise ValueError(f"Missing or unreadable {POINT_REFERENCE_FILE} in {run_dir}")
    if reference["n_test"] != summary["n_test"]:
        raise ValueError(f"Point baseline n_test={reference['n_test']} differs from run n_test={summary['n_test']}")
    primary = cell_table(summary, TEST_KEY)
    primary[rf.BASELINE_COLUMN] = primary[rf.METRIC_COLUMN].map(reference["metrics"])
    tables = {
        rf.STEM_PRIMARY: primary,
        rf.STEM_GAP: cell_table(summary, GAP_KEY),
        rf.STEM_CONFUSION: confusion_table(summary),
    }
    return [write_table(table, out_dir, stem) for stem, table in tables.items()]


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
