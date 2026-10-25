"""Figure data and table CSVs of axis 3 from the pooled run tables."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from axes.axis2_architecture_scaling.core.cell_layout import METRICS_FILE
from axes.axis3_heterogeneity.core.artifact_layout import (
    ALL_MATERIALS,
    COMPARISON_METRICS,
    CONFUSION_TABLE,
    LEVEL_ORDER,
    LEVEL_SCOPE,
    LEVEL_TABLE,
    POOLED_SUBDIR,
    RUN_COMPARISON_SUBDIR,
    RUN_LEVEL_COMPARISON_TABLE,
)
from axes.axis3_heterogeneity.plots import figures
from lib.logging_setup import configure_root, get_logger
from lib.paths import DEFAULT_RESULTS_DIR

logger = get_logger(__name__)

AXIS_RESULTS_DIR = DEFAULT_RESULTS_DIR / "axis3"
DATA_SUBDIR = "data"
TABLES_SUBDIR = "tables"
CSV_SUFFIX = ".csv"
CRITICAL_ERROR_TABLE = "critical_error_argmax"
CRITICAL_ERROR_CLASS = "Critical Error"
LADDER_COLUMNS = ["level", "n_train_rows", "mean", "low", "high", "n_draws"]


def read_pooled(run_dir: Path, name: str) -> pd.DataFrame:
    """Read one pooled evaluation table of ``run_dir`` from its CSV."""
    return pd.read_csv(Path(run_dir) / POOLED_SUBDIR / f"{name}{CSV_SUFFIX}")


def pooled_level_rows(run_dir: Path) -> pd.DataFrame:
    """Return the level rows over all material groups in level order."""
    table = read_pooled(run_dir, LEVEL_TABLE)
    return table[table["material_group"] == ALL_MATERIALS].set_index("level").loc[list(LEVEL_ORDER)]


def level_confusion_long(run_dir: Path) -> pd.DataFrame:
    """Return the pooled confusion counts per level, classes sorted by name."""
    table = read_pooled(run_dir, CONFUSION_TABLE)
    rows = table[(table["scope"] == LEVEL_SCOPE) & (table["material_group"] == ALL_MATERIALS)]
    return rows.sort_values(["true_class", "predicted_class"], kind="stable")


def metric_comparison_data(run_dir: Path, baseline_run_dir: Path) -> pd.DataFrame:
    """Return ``level, metric, value, baseline_point`` of main and baseline run."""
    main, baseline = pooled_level_rows(run_dir), pooled_level_rows(baseline_run_dir)
    return pd.DataFrame(
        [
            {
                "level": level,
                "metric": metric,
                "value": main.loc[level, metric],
                "baseline_point": baseline.loc[level, metric],
            }
            for metric in COMPARISON_METRICS
            for level in LEVEL_ORDER
        ]
    )


def confusion_data(run_dir: Path) -> pd.DataFrame:
    """Return per-level counts, row shares, balanced accuracy and partitions."""
    levels = pooled_level_rows(run_dir)
    rows = level_confusion_long(run_dir)
    rows = rows.assign(row_share=rows["count"] / rows.groupby(["level", "true_class"])["count"].transform("sum"))
    rows = rows.assign(
        n_partitions=rows["level"].map(levels["n_partitions"]),
        balanced_accuracy=rows["level"].map(levels["balanced_accuracy"]),
    )
    ordered = pd.concat([rows[rows["level"] == level] for level in LEVEL_ORDER])
    columns = ["level", "n_partitions", "balanced_accuracy", "true_class", "predicted_class", "count", "row_share"]
    return ordered[columns].fillna({"row_share": 0.0})


def gap_data(run_dir: Path) -> pd.DataFrame:
    """Return ``level, metric, test, train, gap`` of the pooled level rows."""
    levels = pooled_level_rows(run_dir)
    return pd.DataFrame(
        [
            {
                "level": level,
                "metric": metric,
                "test": levels.loc[level, metric],
                "train": levels.loc[level, f"train_{metric}"],
                "gap": levels.loc[level, f"gap_{metric}"],
            }
            for metric in COMPARISON_METRICS
            for level in LEVEL_ORDER
        ]
    )


def material_data(run_dir: Path) -> pd.DataFrame:
    """Return ``scope, level, balanced_accuracy``, aggregated and per material."""
    table = read_pooled(run_dir, LEVEL_TABLE).rename(columns={"material_group": "scope"})
    return table[["scope", "level", "balanced_accuracy"]]


def feature_count(run_dir: Path) -> int:
    """Return the feature count shared by all training bases of ``run_dir``.

    Raises
    ------
    ValueError
        If the training bases differ in their feature count or none has metrics.
    """
    paths = Path(run_dir).glob(f"*/{METRICS_FILE}")
    counts = {json.loads(path.read_text(encoding="utf-8"))["n_features"] for path in paths}
    if len(counts) != 1:
        raise ValueError(f"{run_dir}: expected one feature count, found {sorted(counts)}")
    return int(counts.pop())


def ablation_data(run_dir: Path, ablation_run_dir: Path) -> pd.DataFrame:
    """Return ``level, feature_space, n_features, balanced_accuracy`` per space.

    Parameters
    ----------
    run_dir : Path
        Main run folder, the full feature space and reference side of the comparison.
    ablation_run_dir : Path
        Catch22-only run folder with the run comparison against ``run_dir``.

    Returns
    -------
    DataFrame
        One row per feature space and level.
    """
    path = Path(ablation_run_dir) / POOLED_SUBDIR / RUN_COMPARISON_SUBDIR / f"{RUN_LEVEL_COMPARISON_TABLE}{CSV_SUFFIX}"
    table = pd.read_csv(path).set_index("level")
    spaces = {
        figures.FEATURE_SPACE_FULL: ("balanced_accuracy_a", feature_count(run_dir)),
        figures.FEATURE_SPACE_CATCH22: ("balanced_accuracy_b", feature_count(ablation_run_dir)),
    }
    return pd.DataFrame(
        [
            {
                "level": level,
                "feature_space": space,
                "n_features": n_features,
                "balanced_accuracy": table.loc[level, column],
            }
            for space, (column, n_features) in spaces.items()
            for level in LEVEL_ORDER
        ]
    )


def ladder_data(ladder_points: Path, run_dir: Path) -> pd.DataFrame:
    """Return the ladder curve points with the main-run balanced accuracy."""
    points = pd.read_csv(ladder_points)[LADDER_COLUMNS]
    main_run = pooled_level_rows(run_dir)["balanced_accuracy"]
    return points.assign(main_run=points["level"].map(main_run))


def critical_error_table(run_dir: Path) -> pd.DataFrame:
    """Return Critical Error counts and class metrics of the argmax rule.

    Parameters
    ----------
    run_dir : Path
        Run folder with the pooled confusion table.

    Returns
    -------
    DataFrame
        Columns ``level, tp, fp, support, recall, precision, f1``. ``tp`` is the diagonal cell, ``fp`` the
        rest of the predicted column and ``support`` the true row sum.
    """
    rows = level_confusion_long(run_dir)
    records = []
    for level in LEVEL_ORDER:
        cells = rows[rows["level"] == level]
        predicted = cells["predicted_class"] == CRITICAL_ERROR_CLASS
        true = cells["true_class"] == CRITICAL_ERROR_CLASS
        tp = int(cells.loc[predicted & true, "count"].sum())
        reported = int(cells.loc[predicted, "count"].sum())
        support = int(cells.loc[true, "count"].sum())
        recall, precision = tp / support, tp / reported
        f1 = 2 * precision * recall / (precision + recall)
        records.append(
            {
                "level": level,
                "tp": tp,
                "fp": reported - tp,
                "support": support,
                "recall": recall,
                "precision": precision,
                "f1": f1,
            }
        )
    return pd.DataFrame(records)


def write_csv(frame: pd.DataFrame, out_dir: Path, stem: str) -> None:
    """Write ``frame`` as ``<out_dir>/<stem>.csv``."""
    path = out_dir / f"{stem}{CSV_SUFFIX}"
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)
    logger.info("Figure data written: %s", path)


def main(argv: list[str] | None = None) -> None:
    """Parse arguments and write the figure data and table CSVs."""
    parser = argparse.ArgumentParser(description="Axis 3 figure data and table CSVs from pooled run tables.")
    parser.add_argument("--run-dir", required=True, help="Main run folder with pooled tables.")
    parser.add_argument("--baseline-run-dir", default=None, help="Point baseline run folder (metric comparison).")
    parser.add_argument("--ablation-run-dir", default=None, help="Catch22-only run folder with run comparison.")
    parser.add_argument("--ladder-points", default=None, help="Ladder curve point CSV of the four-class ladder.")
    parser.add_argument("--no-ce-run-dir", default=None, help="Main run folder without Critical Error.")
    parser.add_argument("--no-ce-ladder-points", default=None, help="Ladder curve point CSV without Critical Error.")
    parser.add_argument("--out-dir", default=str(AXIS_RESULTS_DIR), help=f"Output root (default {AXIS_RESULTS_DIR}).")
    args = parser.parse_args(argv)
    configure_root()

    run_dir, out_dir = Path(args.run_dir), Path(args.out_dir)
    data_dir = out_dir / DATA_SUBDIR
    write_csv(confusion_data(run_dir), data_dir, figures.CONFUSION_STEM)
    write_csv(gap_data(run_dir), data_dir, figures.GAP_STEM)
    write_csv(material_data(run_dir), data_dir, figures.MATERIAL_STEM)
    write_csv(critical_error_table(run_dir), out_dir / TABLES_SUBDIR, CRITICAL_ERROR_TABLE)
    if args.baseline_run_dir:
        write_csv(
            metric_comparison_data(run_dir, Path(args.baseline_run_dir)), data_dir, figures.METRIC_COMPARISON_STEM
        )
    if args.ablation_run_dir:
        write_csv(ablation_data(run_dir, Path(args.ablation_run_dir)), data_dir, figures.ABLATION_STEM)
    if args.ladder_points:
        write_csv(ladder_data(Path(args.ladder_points), run_dir), data_dir, figures.LADDER_STEM)
    if args.no_ce_run_dir and args.no_ce_ladder_points:
        ladder = ladder_data(Path(args.no_ce_ladder_points), Path(args.no_ce_run_dir))
        write_csv(ladder, data_dir, figures.LADDER_NO_CE_STEM)


if __name__ == "__main__":
    main()
