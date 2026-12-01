"""Writes axis 2 summary tables, summary JSON and figures for a run."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

from axes.axis2_architecture_scaling.core.cell_layout import RUN_STATUS_FILE, default_run_dir
from axes.axis2_architecture_scaling.core.summary_table import (
    build_long_table,
    build_metric_table,
    build_summary,
    discover_cell_records,
    load_cells_metrics,
)
from axes.axis2_architecture_scaling.plots.figures import write_aggregate_plots
from lib.io import save_metrics_json
from lib.logging_setup import configure_root, get_logger

logger = get_logger(__name__)

SUMMARY_CSV_FILE = "summary.csv"
SUMMARY_LONG_CSV_FILE = "summary_long.csv"
SUMMARY_JSON_FILE = "summary.json"


def summarize(run_dir: str | Path, figure_note: str = "") -> dict:
    """Aggregate the cell outputs of a run into tables, a summary and figures.

    Parameters
    ----------
    run_dir : str or Path
        Run directory with the run status file.
    figure_note : str, default=""
        Optional provenance line stamped below each aggregate figure.

    Returns
    -------
    summary : dict
        Run-level summary, as written to the summary JSON.

    Raises
    ------
    ValueError
        If the run status file is missing or empty.
    """
    root = Path(run_dir)
    records = discover_cell_records(root)
    if not records:
        raise ValueError(f"{RUN_STATUS_FILE} missing or empty: {root}")

    metrics_by_cell = load_cells_metrics(records, root)
    table = build_metric_table(records, root, metrics_by_cell=metrics_by_cell)
    summary = build_summary(table)

    table.to_csv(root / SUMMARY_CSV_FILE, index=False)
    build_long_table(table, root, metrics_by_cell=metrics_by_cell).to_csv(root / SUMMARY_LONG_CSV_FILE, index=False)
    save_metrics_json(summary, root, SUMMARY_JSON_FILE)

    write_aggregate_plots(table, root, figure_note=figure_note)

    logger.info("Axis 2 summarize done: %d cells %s (root=%s)", summary["n_cells"], summary["status_counts"], root)
    return summary


def main(argv: list[str] | None = None) -> None:
    """Summarize an axis 2 run from the command line."""
    matplotlib.use("Agg")
    parser = argparse.ArgumentParser(description="Axis 2 summarize: aggregate cell artifacts into summary + plots.")
    parser.add_argument("--run-dir", default=None, help="Axis 2 run folder (default <RESULTS_DIR>/axes/axis2/pooled).")
    parser.add_argument("--figure-note", default="", help="Provenance line stamped into every figure.")
    args = parser.parse_args(argv)

    root = default_run_dir() if args.run_dir is None else Path(args.run_dir)
    configure_root()

    summary = summarize(root, figure_note=args.figure_note)
    logger.info("best model by size: %s", summary["best_model_by_size"])


if __name__ == "__main__":
    main()
