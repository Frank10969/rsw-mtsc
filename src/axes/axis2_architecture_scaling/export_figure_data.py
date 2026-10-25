"""Figure and table CSVs of axis 2, exported from the results of one run."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from axes.axis2_architecture_scaling.core.cell_layout import cell_out_dir
from axes.axis2_architecture_scaling.core.model_groups import POSTHOC_EXCLUDED_MODELS
from axes.axis2_architecture_scaling.core.summary_table import effective_value
from axes.axis2_architecture_scaling.plots import result_figures as rf
from axes.axis2_architecture_scaling.run_figures import DATA_DIR, TABLES_DIR
from lib.io import METRICS_FILE, read_json
from lib.logging_setup import configure_root, get_logger

logger = get_logger(__name__)

SUMMARY_FILE = "summary.csv"
RUN_MODEL_COLUMN = "run_model"
RUN_DIR_COLUMN = "run_dir"
# Run tables may name the TabPFN cell after its version.
MODEL_ALIASES = {"tabpfn3_icl": "tabpfn_icl"}

STEM_CRITICAL_ERROR = "a2_critical_error_1m"
STEM_COMPUTE_TIME = "a2_compute_time"
CRITICAL_ERROR_ORDER = ("tabpfn_icl", "hybrid", "litemv", "quant", "fcnn", "minirocket")
COMPUTE_TIME_ORDER = ("minirocket", "quant", "litemv", "fcnn", "hybrid", "tabpfn_icl")
RAW_MATRIX_KEY = "confusion_matrix"
POSTHOC_MATRIX_KEY = "posthoc_confusion_matrix"
SITE_SOURCE_COLUMN = "source"
SITE_RECALL_COLUMN = f"recall_{rf.CRITICAL_ERROR.replace(' ', '_')}"
PRECISION_DECIMALS = 4
RECALL_DECIMALS = 3
SECONDS_PER_MINUTE = 60
MINUTE_DECIMALS = 1
# Cells whose stored train time is not reported.
UNREPORTED_TRAIN_TIMES = {("quant", rf.LARGEST)}


def read_cells(run_dir: Path, probe_run_dir: Path | None) -> pd.DataFrame:
    """Return the cells of ``run_dir``, cells finished in ``probe_run_dir`` replacing their main-run row.

    Parameters
    ----------
    run_dir : Path
        Axis 2 run directory with ``summary.csv``.
    probe_run_dir : Path or None
        Additional run directory, for example one cell rerun without time limit. Its finished cells are flagged
        as probe. None uses the main run only.

    Returns
    -------
    DataFrame
        One row per cell with the summary columns, ``probe``, the run-table model key and the run directory.
    """
    runs = [(run_dir, False)] + ([(probe_run_dir, True)] if probe_run_dir is not None else [])
    tables = []
    for directory, probe in runs:
        table = pd.read_csv(Path(directory) / SUMMARY_FILE)
        if probe:
            table = table[table[rf.STATUS_COLUMN] == rf.STATUS_OK]
        table[RUN_MODEL_COLUMN] = table[rf.MODEL_COLUMN]
        table[rf.MODEL_COLUMN] = table[rf.MODEL_COLUMN].replace(MODEL_ALIASES)
        table[RUN_DIR_COLUMN] = str(directory)
        table[rf.PROBE_COLUMN] = probe
        tables.append(table)
    cells = pd.concat(tables, ignore_index=True)
    return cells.drop_duplicates([rf.MODEL_COLUMN, rf.SIZE_COLUMN], keep="last").reset_index(drop=True)


def effective(row: pd.Series, column: str, posthoc_column: str) -> float:
    """Return the value of ``column`` under the imbalance mechanism of the model."""
    return effective_value(row[rf.MODEL_COLUMN], float(row[column]), float(row.get(posthoc_column, np.nan)))


def is_ok(row: pd.Series) -> bool:
    """Return whether the cell has a result."""
    return bool(row[rf.STATUS_COLUMN] == rf.STATUS_OK)


def identity(row: pd.Series) -> dict:
    """Return model, train size, status and probe flag of a cell."""
    return {column: row[column] for column in (rf.MODEL_COLUMN, rf.SIZE_COLUMN, rf.STATUS_COLUMN, rf.PROBE_COLUMN)}


def training_size_table(cells: pd.DataFrame) -> pd.DataFrame:
    """Return the effective primary metrics per cell, architectures and baselines."""
    rows = []
    for _, row in cells[cells[rf.MODEL_COLUMN].isin([*rf.ARCHITECTURES, *rf.REFERENCES])].iterrows():
        values = {
            metric: effective(row, f"test_{metric}", f"posthoc_test_{metric}") if is_ok(row) else np.nan
            for metric in rf.METRICS
        }
        rows.append({**identity(row), **values})
    return pd.DataFrame(rows)


def class_recall_table(cells: pd.DataFrame) -> pd.DataFrame:
    """Return the effective and raw recall per cell and class, architectures and baselines."""
    rows = []
    for _, row in cells[cells[rf.MODEL_COLUMN].isin([*rf.ARCHITECTURES, *rf.REFERENCES])].iterrows():
        ok = is_ok(row)
        for name in rf.CLASSES:
            rows.append(
                {
                    **identity(row),
                    rf.CORRECTED_COLUMN: ok and bool(pd.notna(row["posthoc_test_balanced_accuracy"])),
                    rf.CLASS_COLUMN: name,
                    rf.RECALL_EFFECTIVE_COLUMN: effective(row, f"recall_{name}", f"posthoc_recall_{name}")
                    if ok
                    else np.nan,
                    rf.RECALL_RAW_COLUMN: row[f"recall_{name}"] if ok else np.nan,
                    rf.SUPPORT_COLUMN: row[f"support_{name}"] if ok else np.nan,
                }
            )
    return pd.DataFrame(rows).astype({rf.SUPPORT_COLUMN: "Int64"})


def train_test_table(cells: pd.DataFrame) -> pd.DataFrame:
    """Return train, raw test and effective test value per architecture cell and metric."""
    rows = []
    for _, row in cells[cells[rf.MODEL_COLUMN].isin(rf.ARCHITECTURES)].iterrows():
        ok = is_ok(row)
        for metric in rf.METRICS:
            rows.append(
                {
                    **identity(row),
                    rf.METRIC_COLUMN: metric,
                    rf.TRAIN_COLUMN: row[f"train_{metric}"] if ok else np.nan,
                    rf.TEST_RAW_COLUMN: row[f"test_{metric}"] if ok else np.nan,
                    rf.TEST_EFFECTIVE_COLUMN: effective(row, f"test_{metric}", f"posthoc_test_{metric}")
                    if ok
                    else np.nan,
                }
            )
    return pd.DataFrame(rows)


def critical_error_counts(row: pd.Series) -> dict:
    """Return true and false positive Critical Error predictions and the precision of one cell.

    The matrix is the one behind the effective metrics: raw for post-hoc-excluded models, else post-hoc.
    Rows of the stored matrix are true classes, columns predicted classes.
    """
    metrics = read_json(cell_out_dir(row[RUN_DIR_COLUMN], row[RUN_MODEL_COLUMN], row[rf.SIZE_COLUMN]) / METRICS_FILE)
    key = RAW_MATRIX_KEY if row[rf.MODEL_COLUMN] in POSTHOC_EXCLUDED_MODELS else POSTHOC_MATRIX_KEY
    matrix = np.asarray(metrics[key], dtype=int)
    index = list(metrics["class_names"]).index(rf.CRITICAL_ERROR)
    tp, predicted = int(matrix[index, index]), int(matrix[:, index].sum())
    return {"tp": tp, "fp": predicted - tp, "precision": round(tp / predicted, PRECISION_DECIMALS)}


def site_recall(sites: pd.DataFrame | None, model: str, source: str) -> float:
    """Return the Critical Error recall of ``model`` at one site, NaN without a site table."""
    if sites is None:
        return np.nan
    rows = sites[(sites[rf.MODEL_COLUMN] == model) & (sites[SITE_SOURCE_COLUMN] == source)]
    return round(float(rows[SITE_RECALL_COLUMN].iloc[0]), RECALL_DECIMALS) if not rows.empty else np.nan


def critical_error_table(cells: pd.DataFrame, sites: pd.DataFrame | None, site_a: str, site_b: str) -> pd.DataFrame:
    """Return the Critical Error counts at the largest size and the recall per site.

    Parameters
    ----------
    cells : DataFrame
        Cells from ``read_cells``.
    sites : DataFrame or None
        Per-site metrics with ``model``, ``source`` and the Critical Error recall. None leaves the site
        columns empty.
    site_a, site_b : str
        ``source`` values of the two sites.

    Returns
    -------
    DataFrame
        One row per architecture in ``CRITICAL_ERROR_ORDER``.
    """
    rows = []
    for model in CRITICAL_ERROR_ORDER:
        row = cells[(cells[rf.MODEL_COLUMN] == model) & (cells[rf.SIZE_COLUMN] == rf.LARGEST)].iloc[0]
        counts = critical_error_counts(row) if is_ok(row) else {"tp": np.nan, "fp": np.nan, "precision": np.nan}
        recalls = {
            "recall_site_a": site_recall(sites, model, site_a) if is_ok(row) else np.nan,
            "recall_site_b": site_recall(sites, model, site_b) if is_ok(row) else np.nan,
        }
        rows.append({**identity(row), **counts, **recalls})
    return pd.DataFrame(rows).astype({"tp": "Int64", "fp": "Int64"})


def minutes(seconds: float) -> float:
    """Return ``seconds`` in minutes with one decimal."""
    return round(seconds / SECONDS_PER_MINUTE, MINUTE_DECIMALS)


def compute_time_table(run_dir: Path, probe_run_dir: Path | None) -> pd.DataFrame:
    """Return train and predict time in minutes per main-run cell, then the probe cells.

    Times of cells without a result are empty; their status gives the reason.
    """
    main = read_cells(run_dir, None)
    probes = read_cells(probe_run_dir, None).assign(**{rf.PROBE_COLUMN: True}) if probe_run_dir else main.iloc[:0]
    rows = []
    for table in (main, probes):
        for model in COMPUTE_TIME_ORDER:
            for _, row in table[table[rf.MODEL_COLUMN] == model].sort_values(rf.SIZE_COLUMN).iterrows():
                ok = is_ok(row)
                reported = ok and (model, row[rf.SIZE_COLUMN]) not in UNREPORTED_TRAIN_TIMES
                rows.append(
                    {
                        **identity(row),
                        "train_min": minutes(row["train_time_s"]) if reported else np.nan,
                        "predict_min": minutes(row["predict_time_s"]) if ok else np.nan,
                    }
                )
    return pd.DataFrame(rows)


def write_csv(table: pd.DataFrame, out_dir: Path, stem: str) -> Path:
    """Write ``table`` as ``<stem>.csv`` into ``out_dir`` and return the path."""
    path = Path(out_dir) / f"{stem}{rf.CSV_SUFFIX}"
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(path, index=False)
    logger.info("Table written: %s", path)
    return path


def export(
    run_dir: Path,
    probe_run_dir: Path | None,
    site_table: Path | None,
    site_a: str,
    site_b: str,
    data_dir: Path,
    tables_dir: Path,
) -> list[Path]:
    """Write the figure CSVs to ``data_dir`` and the table CSVs to ``tables_dir``.

    Parameters
    ----------
    run_dir : Path
        Axis 2 run directory with ``summary.csv`` and the cell folders.
    probe_run_dir : Path or None
        Additional run whose finished cells replace those of the main run (see ``read_cells``).
    site_table : Path or None
        CSV with the per-site Critical Error recall. None leaves the site columns empty.
    site_a, site_b : str
        ``source`` values of the two sites in ``site_table``.
    data_dir, tables_dir : Path
        Output folders.

    Returns
    -------
    list of Path
        Written files.
    """
    cells = read_cells(run_dir, probe_run_dir)
    sites = None
    if site_table is not None:
        sites = pd.read_csv(site_table)
        sites[rf.MODEL_COLUMN] = sites[rf.MODEL_COLUMN].replace(MODEL_ALIASES)
    return [
        write_csv(training_size_table(cells), data_dir, rf.STEM_TRAINING_SIZE),
        write_csv(class_recall_table(cells), data_dir, rf.STEM_CLASS_RECALL),
        write_csv(train_test_table(cells), data_dir, rf.STEM_TRAIN_TEST),
        write_csv(critical_error_table(cells, sites, site_a, site_b), tables_dir, STEM_CRITICAL_ERROR),
        write_csv(compute_time_table(run_dir, probe_run_dir), tables_dir, STEM_COMPUTE_TIME),
    ]


def main() -> None:
    """Export the axis 2 figure and table CSVs from the command line."""
    configure_root()
    parser = argparse.ArgumentParser(description="Export the axis 2 figure and table CSVs from a run directory.")
    parser.add_argument("--run-dir", type=Path, required=True, help="axis 2 run directory with summary.csv")
    parser.add_argument("--probe-run-dir", type=Path, help="additional run whose finished cells replace the main run")
    parser.add_argument("--site-table", type=Path, help="CSV with the Critical Error recall per site")
    parser.add_argument("--site-a", default="", help="source value of site A in the site table")
    parser.add_argument("--site-b", default="", help="source value of site B in the site table")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR, help="folder for the figure CSVs")
    parser.add_argument("--tables-dir", type=Path, default=TABLES_DIR, help="folder for the table CSVs")
    args = parser.parse_args()
    export(args.run_dir, args.probe_run_dir, args.site_table, args.site_a, args.site_b, args.data_dir, args.tables_dir)


if __name__ == "__main__":
    main()
