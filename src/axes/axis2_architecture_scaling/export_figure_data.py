"""Figure and table CSVs of axis 2, exported from the results of one run."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from axes.axis2_architecture_scaling.core.cell_layout import PROBAS_FILE, SUMMARY_CSV_FILE, cell_out_dir
from axes.axis2_architecture_scaling.core.hybrid_cell import (
    BASE_LEARNER_PRED_KEY_TEMPLATE,
    HYBRID_MODEL,
    METADATA_LEARNER,
)
from axes.axis2_architecture_scaling.core.model_groups import POSTHOC_EXCLUDED_MODELS
from axes.axis2_architecture_scaling.core.prior_correction import (
    LINE_METRICS,
    build_prior_correction_matrix,
    evaluate_tabpfn_prior_states,
    evaluate_xgboost_prior_rows,
    hard_metrics,
)
from axes.axis2_architecture_scaling.core.summary_table import effective_value
from axes.axis2_architecture_scaling.core.tabpfn_subsets import SUBSET_COLUMNS, TABPFN_SUBSETS
from axes.axis2_architecture_scaling.plots import result_figures as rf
from axes.axis2_architecture_scaling.run_figures import DATA_DIR, TABLES_DIR
from lib.columns import FACTORY_COLUMN
from lib.io import METRICS_FILE, read_json
from lib.logging_setup import configure_root
from lib.visualization.layout import write_table

RUN_MODEL_COLUMN = "run_model"
RUN_DIR_COLUMN = "run_dir"

STEM_CRITICAL_ERROR = "a2_critical_error_1m"
STEM_COMPUTE_TIME = "a2_compute_time"
STEM_HYBRID_BASE_MODEL = "a2_hybrid_base_model"
HYBRID_XGBOOST_META_MODEL = "hybrid_xgboost_meta"
META_PRED_KEY = BASE_LEARNER_PRED_KEY_TEMPLATE.format(name=METADATA_LEARNER)
CRITICAL_ERROR_ORDER = ("tabpfn_icl", "hybrid", "litemv", "quant", "fcnn")
COMPUTE_TIME_ORDER = ("minirocket", "quant", "litemv", "fcnn", "hybrid", "tabpfn_icl")
RAW_MATRIX_KEY = "confusion_matrix"
POSTHOC_MATRIX_KEY = "posthoc_confusion_matrix"
FACTORY_RECALL_COLUMN = f"recall_{rf.CRITICAL_ERROR.replace(' ', '_')}"
PRECISION_DECIMALS = 4
RECALL_DECIMALS = 3
SECONDS_PER_MINUTE = 60
MINUTE_DECIMALS = 1


def read_cells(run_dir: Path, probe_run_dir: Path | None) -> pd.DataFrame:
    """Return the run cells, finished probe cells replacing main-run rows.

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
        table = pd.read_csv(Path(directory) / SUMMARY_CSV_FILE)
        if probe:
            table = table[table[rf.STATUS_COLUMN] == rf.STATUS_OK]
        table[RUN_MODEL_COLUMN] = table[rf.MODEL_COLUMN]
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
    """Return effective and raw recall per cell and class."""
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
    """Return train, raw test and effective test value per cell and metric."""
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
    """Return Critical Error true and false positives and precision of a cell.

    The matrix is the one behind the effective metrics: raw for post-hoc-excluded models, else post-hoc.
    Rows of the stored matrix are true classes, columns predicted classes. A cell without a result has
    no matrix, and its values are empty.
    """
    if not is_ok(row):
        return {"tp": pd.NA, "fp": pd.NA, "precision": np.nan}
    metrics = read_json(cell_out_dir(row[RUN_DIR_COLUMN], row[RUN_MODEL_COLUMN], row[rf.SIZE_COLUMN]) / METRICS_FILE)
    key = RAW_MATRIX_KEY if row[rf.MODEL_COLUMN] in POSTHOC_EXCLUDED_MODELS else POSTHOC_MATRIX_KEY
    matrix = np.asarray(metrics[key], dtype=int)
    index = list(metrics["class_names"]).index(rf.CRITICAL_ERROR)
    tp, predicted = int(matrix[index, index]), int(matrix[:, index].sum())
    return {"tp": tp, "fp": predicted - tp, "precision": round(tp / predicted, PRECISION_DECIMALS)}


def factory_recall(factories: pd.DataFrame | None, model: str, factory: str) -> float:
    """Return the Critical Error recall of ``model`` at one factory or NaN."""
    if factories is None:
        return np.nan
    rows = factories[(factories[rf.MODEL_COLUMN] == model) & (factories[FACTORY_COLUMN] == factory)]
    return round(float(rows[FACTORY_RECALL_COLUMN].iloc[0]), RECALL_DECIMALS) if not rows.empty else np.nan


def critical_error_table(
    cells: pd.DataFrame, factories: pd.DataFrame | None, factory_a: str, factory_b: str
) -> pd.DataFrame:
    """Return Critical Error counts at the largest size and recall per factory.

    Parameters
    ----------
    cells : DataFrame
        Cells from ``read_cells``.
    factories : DataFrame or None
        Per-factory metrics with ``model``, ``factory`` and the Critical Error recall.
        None leaves the factory columns empty.
    factory_a, factory_b : str
        Values identifying Factory A and Factory B in ``factories``.

    Returns
    -------
    DataFrame
        One row per architecture in ``CRITICAL_ERROR_ORDER``; ``probe`` marks a cell of the probe run.
        Counts and precision of a cell without a result are empty.
    """
    rows = []
    for model in CRITICAL_ERROR_ORDER:
        row = cells[(cells[rf.MODEL_COLUMN] == model) & (cells[rf.SIZE_COLUMN] == rf.LARGEST)].iloc[0]
        rows.append(
            {
                rf.MODEL_COLUMN: model,
                rf.PROBE_COLUMN: row[rf.PROBE_COLUMN],
                **critical_error_counts(row),
                "recall_factory_a": factory_recall(factories, model, factory_a),
                "recall_factory_b": factory_recall(factories, model, factory_b),
            }
        )
    return pd.DataFrame(rows).astype({"tp": "Int64", "fp": "Int64"})


def minutes(seconds: float) -> float:
    """Return ``seconds`` in minutes with one decimal."""
    return round(seconds / SECONDS_PER_MINUTE, MINUTE_DECIMALS)


def compute_time_table(run_dir: Path, probe_run_dir: Path | None) -> pd.DataFrame:
    """Return train and predict minutes per main-run cell, then probe cells.

    Times of cells without a result are empty; their status gives the reason.
    """
    main = read_cells(run_dir, None)
    probes = read_cells(probe_run_dir, None).assign(**{rf.PROBE_COLUMN: True}) if probe_run_dir else main.iloc[:0]
    rows = []
    for table in (main, probes):
        for model in COMPUTE_TIME_ORDER:
            for _, row in table[table[rf.MODEL_COLUMN] == model].sort_values(rf.SIZE_COLUMN).iterrows():
                ok = is_ok(row)
                rows.append(
                    {
                        **identity(row),
                        "train_min": minutes(row["train_time_s"]) if ok else np.nan,
                        "predict_min": minutes(row["predict_time_s"]) if ok else np.nan,
                    }
                )
    return pd.DataFrame(rows)


def prior_correction_matrix_table(run_dir: Path, prior_cells_dir: Path) -> pd.DataFrame:
    """Return the five-line prior-correction matrix from TabPFN and XGBoost cells."""
    tabpfn_states = evaluate_tabpfn_prior_states(run_dir, sizes=rf.SIZES)
    xgb_rows = evaluate_xgboost_prior_rows(prior_cells_dir, sizes=rf.SIZES)
    return build_prior_correction_matrix(tabpfn_states, xgb_rows, sizes=rf.SIZES)


def tabpfn_subsets_table(subsets_path: Path) -> pd.DataFrame:
    """Return the five-subset TabPFN table ordered by train size and subset."""
    csv_path = subsets_path if subsets_path.is_file() else subsets_path / f"{rf.STEM_TABPFN_SUBSETS}.csv"
    table = pd.read_csv(csv_path)
    filtered = table[table[rf.SUBSET_COLUMN].isin(TABPFN_SUBSETS)].copy()
    filtered[rf.SUBSET_COLUMN] = pd.Categorical(
        filtered[rf.SUBSET_COLUMN], categories=list(TABPFN_SUBSETS), ordered=True
    )
    filtered = filtered.sort_values([rf.SIZE_COLUMN, rf.SUBSET_COLUMN], ignore_index=True)
    filtered[rf.SUBSET_COLUMN] = filtered[rf.SUBSET_COLUMN].astype(str)
    return filtered[list(SUBSET_COLUMNS)]


def hybrid_base_model_table(run_dir: Path, sizes: Sequence[int] = rf.SIZES) -> pd.DataFrame:
    """Return Hybrid-Ensemble and XGBoost metadata metrics from ``probas.npz``.

    Parameters
    ----------
    run_dir : Path
        Axis 2 run directory containing ``n<size>/hybrid/probas.npz`` archives.
    sizes : sequence of int, default=rf.SIZES
        Training subsample sizes to scan.

    Returns
    -------
    DataFrame
        Columns ``model, train_size, balanced_accuracy, f1_macro, mcc,
        worst_class_recall, n_predicted_classes``.
    """
    rows: list[dict[str, object]] = []
    for size in sizes:
        probas_path = cell_out_dir(run_dir, HYBRID_MODEL, size) / PROBAS_FILE
        if not probas_path.exists():
            continue
        with np.load(probas_path) as data:
            if META_PRED_KEY not in data:
                continue
            y_test = np.asarray(data["y_test"])
            hybrid_pred = np.asarray(data["y_pred_test"])
            meta_pred = np.asarray(data[META_PRED_KEY])
            n_classes = int(data["y_proba_test"].shape[1]) if "y_proba_test" in data else len(rf.CLASSES)
        for model, pred in ((HYBRID_MODEL, hybrid_pred), (HYBRID_XGBOOST_META_MODEL, meta_pred)):
            rows.append({rf.MODEL_COLUMN: model, rf.SIZE_COLUMN: int(size), **hard_metrics(y_test, pred, n_classes)})
    columns = [rf.MODEL_COLUMN, rf.SIZE_COLUMN, *LINE_METRICS]
    return pd.DataFrame(rows, columns=columns)


def export(
    run_dir: Path,
    probe_run_dir: Path | None,
    factory_table: Path | None,
    factory_a: str,
    factory_b: str,
    data_dir: Path,
    tables_dir: Path,
    prior_cells_dir: Path | None = None,
    tabpfn_subsets_dir: Path | None = None,
) -> list[Path]:
    """Write the figure CSVs to ``data_dir`` and the table CSVs to ``tables_dir``.

    Parameters
    ----------
    run_dir : Path
        Axis 2 run directory with ``summary.csv`` and the cell folders.
    probe_run_dir : Path or None
        Additional run whose finished cells replace those of the main run (see ``read_cells``).
    factory_table : Path or None
        CSV with the per-factory Critical Error recall. None leaves the factory columns empty.
    factory_a, factory_b : str
        Values of Factory A and Factory B in ``factory_table``.
    data_dir, tables_dir : Path
        Output folders.
    prior_cells_dir : Path or None, default=None
        Optional folder with ``xgboost_unweighted`` and ``xgboost_balanced`` cells for
        ``a2_prior_correction_matrix``.
    tabpfn_subsets_dir : Path or None, default=None
        Optional folder or CSV produced by ``run_tabpfn_subsets`` for ``a2_tabpfn_feature_subsets``.

    Returns
    -------
    list of Path
        Written files.
    """
    cells = read_cells(run_dir, probe_run_dir)
    factories = pd.read_csv(factory_table) if factory_table is not None else None
    written = [
        write_table(training_size_table(cells), data_dir, rf.STEM_TRAINING_SIZE),
        write_table(class_recall_table(cells), data_dir, rf.STEM_CLASS_RECALL),
        write_table(train_test_table(cells), data_dir, rf.STEM_TRAIN_TEST),
        write_table(critical_error_table(cells, factories, factory_a, factory_b), tables_dir, STEM_CRITICAL_ERROR),
        write_table(compute_time_table(run_dir, probe_run_dir), tables_dir, STEM_COMPUTE_TIME),
    ]
    hybrid_table = hybrid_base_model_table(run_dir, sizes=rf.SIZES)
    if not hybrid_table.empty:
        written.append(write_table(hybrid_table, tables_dir, STEM_HYBRID_BASE_MODEL))
    if prior_cells_dir is not None:
        written.append(
            write_table(prior_correction_matrix_table(run_dir, prior_cells_dir), data_dir, rf.STEM_PRIOR_MATRIX)
        )
    if tabpfn_subsets_dir is not None:
        written.append(write_table(tabpfn_subsets_table(tabpfn_subsets_dir), data_dir, rf.STEM_TABPFN_SUBSETS))
    return written


def main(argv: list[str] | None = None) -> None:
    """Export the axis 2 figure and table CSVs from the command line."""
    configure_root()
    parser = argparse.ArgumentParser(description="Export the axis 2 figure and table CSVs from a run directory.")
    parser.add_argument("--run-dir", type=Path, required=True, help="axis 2 run directory with summary.csv")
    parser.add_argument("--probe-run-dir", type=Path, help="additional run whose finished cells replace the main run")
    parser.add_argument(
        "--factory-table",
        type=Path,
        help="CSV with the Critical Error recall per factory, needs --factory-a and --factory-b",
    )
    parser.add_argument("--factory-a", default="", help="value of Factory A in the factory table")
    parser.add_argument("--factory-b", default="", help="value of Factory B in the factory table")
    parser.add_argument(
        "--prior-cells-dir",
        type=Path,
        default=None,
        help="optional folder with xgboost_unweighted and xgboost_balanced cells for a2_prior_correction_matrix",
    )
    parser.add_argument(
        "--tabpfn-subsets-dir",
        type=Path,
        default=None,
        help="optional folder or CSV with TabPFN five-subset scores for a2_tabpfn_feature_subsets",
    )
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR, help="folder for the figure CSVs")
    parser.add_argument("--tables-dir", type=Path, default=TABLES_DIR, help="folder for the table CSVs")
    args = parser.parse_args(argv)
    if args.factory_table is not None and not (args.factory_a and args.factory_b):
        parser.error("--factory-table needs --factory-a and --factory-b")
    export(
        args.run_dir,
        args.probe_run_dir,
        args.factory_table,
        args.factory_a,
        args.factory_b,
        args.data_dir,
        args.tables_dir,
        prior_cells_dir=args.prior_cells_dir,
        tabpfn_subsets_dir=args.tabpfn_subsets_dir,
    )


if __name__ == "__main__":
    main()
