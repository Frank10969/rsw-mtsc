"""Figure tables of axis 1 as CSV, exported from the results of one run."""

from __future__ import annotations

import argparse
import itertools
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from axes.axis1_preprocessing.core import attribution
from axes.axis1_preprocessing.core.pipelines import PIPELINE_LEVELS, TRIM_LEVELS
from axes.axis1_preprocessing.core.point_reference import OUTPUT_FILE as POINT_REFERENCE_FILE
from axes.axis1_preprocessing.core.seed_runs import MATRIX_KEYS, SUMMARY_FILE
from axes.axis1_preprocessing.plots import result_figures as rf
from axes.axis1_preprocessing.run_figures import DATA_DIR
from lib.constants import PHASE_BOUNDARIES
from lib.io import read_json
from lib.logging_setup import configure_root
from lib.visualization.confusion import confusion_row_shares
from lib.visualization.layout import write_table
from lib.xai import load_attributions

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


def attribution_mean_occlusion_table(
    pad_occlusion: dict[str, Any],
    main_occlusion: dict[str, Any],
    class_names: Sequence[str],
) -> pd.DataFrame:
    """Return class-mean Occlusion attributions aligned to the common timeline.

    Parameters
    ----------
    pad_occlusion, main_occlusion : dict
        Loaded NPZ attribution dicts for ``pad_global_z`` and ``main_global_z``.
    class_names : sequence of str
        Class labels indexed by ``classes`` in the attribution dicts.

    Returns
    -------
    DataFrame
        Columns ``trim, quality_class, channel, window_start, window_end,
        attribution, n``.
    """
    rows: list[dict[str, Any]] = []
    for trim, pipeline_id, record in (
        ("pad", "pad_global_z", pad_occlusion),
        ("main", "main_global_z", main_occlusion),
    ):
        offset = attribution.pipeline_offset(pipeline_id)
        windows = record["windows"] + offset
        for class_idx, quality_class in enumerate(class_names):
            mask = record["classes"] == class_idx
            if not mask.any():
                continue
            mean_attr = record["attribution"][mask].mean(axis=0)
            n_val = int(mask.sum())
            for ch_idx, channel in enumerate(rf.CHANNELS):
                for win_idx, (start, end) in enumerate(windows):
                    rows.append(
                        {
                            rf.TRIM_COLUMN: trim,
                            rf.CLASS_COLUMN: quality_class,
                            rf.CHANNEL_COLUMN: channel,
                            rf.WINDOW_START_COLUMN: int(start),
                            rf.WINDOW_END_COLUMN: int(end),
                            rf.ATTRIBUTION_COLUMN: float(mean_attr[ch_idx, win_idx]),
                            rf.N_COLUMN: n_val,
                        }
                    )
    return pd.DataFrame(rows)


def normalization_force_table(quartiles: pd.DataFrame) -> pd.DataFrame:
    """Return force-channel N1-to-N4 quartiles without count columns."""
    frame = quartiles[quartiles[rf.CHANNEL_COLUMN] == "force"] if rf.CHANNEL_COLUMN in quartiles.columns else quartiles
    columns = [rf.NORM_COLUMN, rf.CLASS_COLUMN, rf.TIMESTEP_COLUMN, rf.Q25_COLUMN, rf.MEDIAN_COLUMN, rf.Q75_COLUMN]
    return frame[columns].reset_index(drop=True)


def window_index_per_timestep(windows: np.ndarray, timesteps: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return the window index of every timestep and the mask of timesteps inside the windows."""
    edges = np.append(windows[:, 0], windows[-1, 1])
    inside = (timesteps >= edges[0]) & (timesteps < edges[-1])
    # clip keeps outside timesteps on the first or last window, the mask hides them
    window_idx = np.searchsorted(edges, timesteps, side="right").clip(1, len(windows)) - 1
    return window_idx, inside


def attribution_curves_burnt_spot_table(
    attributions_by_panel: dict[tuple[str, str], dict[str, Any]],
    burnt_spot_curves: dict[str, np.ndarray],
    burnt_spot_counts: dict[str, int],
    burnt_spot_class_idx: int,
) -> pd.DataFrame:
    """Build the Burnt Spot curve-overlay table from NPZ attributions and curves.

    Parameters
    ----------
    attributions_by_panel : dict
        Mapping ``{(method, trim): attribution_dict}``.
    burnt_spot_curves : dict
        Mapping ``{pipeline_id: raw_mean_curve}`` of shape ``(n_channels, n_timepoints)``.
    burnt_spot_counts : dict
        Mapping ``{pipeline_id: n_burnt_spot}``.
    burnt_spot_class_idx : int
        Integer label code of ``Burnt Spot``.

    Returns
    -------
    DataFrame
        Columns ``method, trim, channel, timestep, window_start, window_end,
        mean_signal, attribution, n``.
    """
    timesteps = np.arange(PHASE_BOUNDARIES["POST"][1])  # POST ends the common timeline
    tables: list[pd.DataFrame] = []
    for method, trim in itertools.product(rf.ATTRIBUTION_METHODS, TRIM_LEVELS):
        pipeline_id = f"{trim}_global_z"
        record = attributions_by_panel[(method, trim)]
        is_burnt_spot = record["classes"] == burnt_spot_class_idx
        mean_attribution = record["attribution"][is_burnt_spot].mean(axis=0)

        # window bounds as float so np.where can mix them with NaN
        windows = (record["windows"] + attribution.pipeline_offset(pipeline_id)).astype(float)
        window_idx, inside = window_index_per_timestep(windows, timesteps)
        attribution_by_timestep = mean_attribution[:, window_idx].astype(float)

        for ch_idx, channel in enumerate(rf.CHANNELS):
            # timesteps outside all windows get NaN for window bounds and attribution
            table = pd.DataFrame(
                {
                    rf.METHOD_COLUMN: method,
                    rf.TRIM_COLUMN: trim,
                    rf.CHANNEL_COLUMN: channel,
                    rf.TIMESTEP_COLUMN: timesteps,
                    rf.WINDOW_START_COLUMN: np.where(inside, windows[window_idx, 0], np.nan),
                    rf.WINDOW_END_COLUMN: np.where(inside, windows[window_idx, 1], np.nan),
                    rf.SIGNAL_COLUMN: burnt_spot_curves[pipeline_id][ch_idx, timesteps].astype(float),
                    rf.ATTRIBUTION_COLUMN: np.where(inside, attribution_by_timestep[ch_idx], np.nan),
                    rf.N_COLUMN: int(burnt_spot_counts[pipeline_id]),
                }
            )
            tables.append(table)
    return pd.concat(tables, ignore_index=True)


def export_xai_figure_data(xai_dir: Path, out_dir: Path, class_names: Sequence[str]) -> list[Path]:
    """Export Axis 1 attribution and normalization CSV tables from ``xai_dir``.

    Parameters
    ----------
    xai_dir : Path
        Directory holding attribution NPZ files, quartiles, and optional Burnt Spot curves.
    out_dir : Path
        Output directory for CSV tables.
    class_names : sequence of str
        Class labels indexed by integer class codes in attribution archives.

    Returns
    -------
    list of Path
        Written CSV file paths.
    """
    # occlusion tables feed mean table and curve overlay
    pad_occ = load_attributions(
        xai_dir / attribution.ATTRIBUTION_FILE.format(pipeline="pad_global_z", method="occlusion")
    )
    main_occ = load_attributions(
        xai_dir / attribution.ATTRIBUTION_FILE.format(pipeline="main_global_z", method="occlusion")
    )
    quartiles = pd.read_csv(xai_dir / attribution.QUARTILES_FILE)
    written = [
        write_table(
            attribution_mean_occlusion_table(pad_occ, main_occ, class_names),
            out_dir,
            rf.STEM_ATTRIBUTION_OCCLUSION,
        ),
        write_table(normalization_force_table(quartiles), out_dir, rf.STEM_NORMALIZATION_FORCE),
    ]
    curves_path = xai_dir / attribution.BURNT_SPOT_CURVES_FILE
    pad_lime_path = xai_dir / attribution.ATTRIBUTION_FILE.format(pipeline="pad_global_z", method="lime")
    main_lime_path = xai_dir / attribution.ATTRIBUTION_FILE.format(pipeline="main_global_z", method="lime")
    # Burnt Spot overlay needs curve archive, both LIME files and the class
    if (
        curves_path.exists()
        and pad_lime_path.exists()
        and main_lime_path.exists()
        and attribution.BURNT_SPOT_CLASS in class_names
    ):
        # NpzFile reads lazily, so arrays load inside the with block
        with np.load(curves_path) as archive:
            burnt_spot_curves = {
                p: np.asarray(archive[f"{p}_mean"], dtype=float) for p in attribution.ATTRIBUTION_PIPELINES
            }
            burnt_spot_counts = {p: int(archive[f"{p}_n"]) for p in attribution.ATTRIBUTION_PIPELINES}
        by_panel = {
            ("lime", "pad"): load_attributions(pad_lime_path),
            ("lime", "main"): load_attributions(main_lime_path),
            ("occlusion", "pad"): pad_occ,
            ("occlusion", "main"): main_occ,
        }
        # class code is the position in class_names
        burnt_idx = list(class_names).index(attribution.BURNT_SPOT_CLASS)
        written.append(
            write_table(
                attribution_curves_burnt_spot_table(by_panel, burnt_spot_curves, burnt_spot_counts, burnt_idx),
                out_dir,
                rf.STEM_ATTRIBUTION_CURVES_BURNT_SPOT,
            )
        )
    return written


def export_figure_data(run_dir: Path, out_dir: Path, xai_dir: Path | None = None) -> list[Path]:
    """Write axis 1 figure tables from ``run_dir`` and optional ``xai_dir``.

    Parameters
    ----------
    run_dir : Path
        Run directory with ``summary.json`` and ``point_majority_subsample.json``.
    out_dir : Path
        Output directory, created if missing.
    xai_dir : Path, default=None
        Optional XAI output directory produced by ``run_attribution``.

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
    written = [write_table(table, out_dir, stem) for stem, table in tables.items()]
    if xai_dir is not None:
        written.extend(export_xai_figure_data(xai_dir, out_dir, summary["class_names"]))
    return written


def main() -> None:
    """Export the axis 1 figure tables from the command line."""
    configure_root()
    parser = argparse.ArgumentParser(description="Export the axis 1 figure tables from a run directory.")
    parser.add_argument("--run-dir", type=Path, required=True, help="axis 1 run directory with summary.json")
    parser.add_argument("--out-dir", type=Path, default=DATA_DIR, help="folder for the CSV tables")
    parser.add_argument("--xai-dir", type=Path, default=None, help="optional axis 1 XAI folder from run_attribution")
    args = parser.parse_args()
    export_figure_data(args.run_dir, args.out_dir, xai_dir=args.xai_dir)


if __name__ == "__main__":
    main()
