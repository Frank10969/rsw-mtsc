import itertools
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import numpy as np
import pandas as pd
import pytest

from axes.axis1_preprocessing import export_figure_data
from axes.axis1_preprocessing.core import attribution
from axes.axis1_preprocessing.core.pipelines import NORM_LEVELS, PIPELINE_LEVELS, TRIM_LEVELS
from axes.axis1_preprocessing.plots import result_figures as rf
from axes.axis1_preprocessing.run_figures import render_figures
from lib.constants import PHASE_BOUNDARIES
from lib.visualization.layout import CSV_SUFFIX, read_table
from lib.xai import save_attributions, window_mask
from tests.unit.axis1_fakes import CLASS_NAMES

FAR_BASELINE = 0.1
NEAR_BASELINE = 0.5
TRIM_HANDLES = 3


def cell_table(rng: np.random.Generator, baseline: float | None) -> pd.DataFrame:
    rows = []
    for metric, trim, norm in itertools.product(rf.METRICS, TRIM_LEVELS, NORM_LEVELS):
        mean = rng.uniform(0.45, 0.55)
        rows.append(
            {"metric": metric, "trim": trim, "norm": norm, "mean": mean, "min": mean - 0.01, "max": mean + 0.01}
        )
    table = pd.DataFrame(rows)
    if baseline is not None:
        table["baseline"] = baseline
    return table


def confusion_table(rng: np.random.Generator) -> pd.DataFrame:
    rows = []
    for trim, norm in itertools.product(TRIM_LEVELS, NORM_LEVELS):
        counts = rng.integers(1, 100, size=(len(CLASS_NAMES), len(CLASS_NAMES)))
        shares = counts / counts.sum(axis=1, keepdims=True)
        for (i, j), count in np.ndenumerate(counts):
            rows.append(
                {
                    "trim": trim,
                    "norm": norm,
                    "true_class": CLASS_NAMES[i],
                    "predicted_class": CLASS_NAMES[j],
                    "count": count,
                    "share": shares[i, j],
                    "share_min": shares[i, j] * 0.9,
                    "share_max": min(shares[i, j] * 1.1, 1.0),
                }
            )
    return pd.DataFrame(rows)


def attribution_mean_occlusion_table(rng: np.random.Generator) -> pd.DataFrame:
    rows = []
    for trim in TRIM_LEVELS:
        offset = 0 if trim == "pad" else PHASE_BOUNDARIES["MAIN"][0]
        n_timepoints = 800 if trim == "pad" else 550
        windows = window_mask(n_timepoints)
        for quality_class in CLASS_NAMES:
            n_val = 42 if quality_class == "Critical Error" else 200
            for channel in rf.CHANNELS:
                for start, end in windows:
                    rows.append(
                        {
                            rf.TRIM_COLUMN: trim,
                            rf.CLASS_COLUMN: quality_class,
                            rf.CHANNEL_COLUMN: channel,
                            rf.WINDOW_START_COLUMN: start + offset,
                            rf.WINDOW_END_COLUMN: end + offset,
                            rf.ATTRIBUTION_COLUMN: float(rng.uniform(-0.15, 0.25)),
                            rf.N_COLUMN: n_val,
                        }
                    )
    return pd.DataFrame(rows)


def normalization_force_table(rng: np.random.Generator) -> pd.DataFrame:
    rows = []
    timesteps = np.arange(PHASE_BOUNDARIES["POST"][1])
    for norm in NORM_LEVELS:
        for idx, quality_class in enumerate(CLASS_NAMES):
            base = np.full(len(timesteps), float(idx) * 0.4) + rng.normal(0.0, 0.02, size=len(timesteps))
            for t, med in zip(timesteps, base):
                rows.append(
                    {
                        rf.NORM_COLUMN: norm,
                        rf.CLASS_COLUMN: quality_class,
                        rf.TIMESTEP_COLUMN: int(t),
                        rf.Q25_COLUMN: float(med - 0.2),
                        rf.MEDIAN_COLUMN: float(med),
                        rf.Q75_COLUMN: float(med + 0.2),
                    }
                )
    return pd.DataFrame(rows)


def attribution_curves_burnt_spot_table(rng: np.random.Generator) -> pd.DataFrame:
    rows = []
    timesteps = np.arange(PHASE_BOUNDARIES["POST"][1])
    for method in rf.ATTRIBUTION_METHODS:
        for trim in TRIM_LEVELS:
            offset = 0 if trim == "pad" else PHASE_BOUNDARIES["MAIN"][0]
            n_timepoints = 800 if trim == "pad" else 550
            windows = [(s + offset, e + offset) for s, e in window_mask(n_timepoints)]
            for channel in rf.CHANNELS:
                win_vals = rng.uniform(-0.1, 0.2, size=len(windows))
                signal = np.sin(timesteps / 80.0) + rng.normal(0.0, 0.02, size=len(timesteps))
                for t, sig in zip(timesteps, signal):
                    matched = [(s, e, val) for (s, e), val in zip(windows, win_vals) if s <= t < e]
                    if matched:
                        w_start, w_end, w_val = matched[0]
                    else:
                        w_start, w_end, w_val = np.nan, np.nan, np.nan
                    rows.append(
                        {
                            rf.METHOD_COLUMN: method,
                            rf.TRIM_COLUMN: trim,
                            rf.CHANNEL_COLUMN: channel,
                            rf.TIMESTEP_COLUMN: int(t),
                            rf.WINDOW_START_COLUMN: w_start,
                            rf.WINDOW_END_COLUMN: w_end,
                            rf.SIGNAL_COLUMN: float(sig),
                            rf.ATTRIBUTION_COLUMN: float(w_val) if not np.isnan(w_val) else np.nan,
                            rf.N_COLUMN: 200,
                        }
                    )
    return pd.DataFrame(rows)


@pytest.fixture
def data_dir(tmp_path: Path) -> Path:
    rng = np.random.default_rng(0)
    tables = {
        rf.STEM_PRIMARY: cell_table(rng, FAR_BASELINE),
        rf.STEM_GAP: cell_table(rng, None),
        rf.STEM_CONFUSION: confusion_table(rng),
        rf.STEM_ATTRIBUTION_OCCLUSION: attribution_mean_occlusion_table(rng),
        rf.STEM_NORMALIZATION_FORCE: normalization_force_table(rng),
        rf.STEM_ATTRIBUTION_CURVES_BURNT_SPOT: attribution_curves_burnt_spot_table(rng),
    }
    for stem, table in tables.items():
        table.to_csv(tmp_path / f"{stem}.csv", index=False)
    return tmp_path


@pytest.mark.parametrize("stem", list(rf.FIGURES))
def test_figure_renders_from_csv(data_dir: Path, stem: str) -> None:
    fig = rf.FIGURES[stem](read_table(data_dir, stem))
    assert fig.axes


def test_render_figures_writes_one_png_per_figure(data_dir: Path, tmp_path: Path) -> None:
    paths = render_figures(data_dir, tmp_path / "figures")
    assert sorted(path.stem for path in paths) == sorted(rf.FIGURES)
    assert all(path.stat().st_size > 0 for path in paths)


def test_far_baseline_is_edge_mark_and_near_baseline_a_line() -> None:
    rng = np.random.default_rng(1)
    far = rf.draw_primary_metrics(cell_table(rng, FAR_BASELINE))
    near = rf.draw_primary_metrics(cell_table(rng, NEAR_BASELINE))
    assert len(far.legends[0].legend_handles) == TRIM_HANDLES
    assert len(near.legends[0].legend_handles) == TRIM_HANDLES + 1
    assert any(rf.ARROW_DOWN in text.get_text() for text in far.axes[0].texts)


def test_confusion_panels_show_seed_range_on_diagonal(data_dir: Path) -> None:
    figure = rf.draw_confusion_matrices(read_table(data_dir, rf.STEM_CONFUSION))
    first = figure.axes[0]
    diagonal = [text.get_text() for text in first.texts if "\n" in text.get_text() and "%" in text.get_text()]
    assert len(diagonal) == len(CLASS_NAMES)
    assert rf.seed_span_text(0.3, 0.3) == f"30{rf.EN_DASH}30"


def test_render_figures_skips_missing_optional_burnt_spot_csv(data_dir: Path, tmp_path: Path) -> None:
    (data_dir / f"{rf.STEM_ATTRIBUTION_CURVES_BURNT_SPOT}{CSV_SUFFIX}").unlink()
    paths = render_figures(data_dir, tmp_path / "figures")
    expected = set(rf.FIGURES) - {rf.STEM_ATTRIBUTION_CURVES_BURNT_SPOT}
    assert {path.stem for path in paths} == expected


def test_attribution_figures_use_plasma_white_zero_marker_and_no_beta_line(data_dir: Path) -> None:
    occ_fig = rf.draw_attribution_mean_occlusion(read_table(data_dir, rf.STEM_ATTRIBUTION_OCCLUSION))
    norm_fig = rf.draw_normalization_force(read_table(data_dir, rf.STEM_NORMALIZATION_FORCE))
    curve_fig = rf.draw_attribution_curves_burnt_spot(read_table(data_dir, rf.STEM_ATTRIBUTION_CURVES_BURNT_SPOT))

    assert len(occ_fig.axes) == len(rf.CHANNELS) * len(CLASS_NAMES)
    assert all(
        not ax.get_lines() or all(line.get_linestyle() != ":" for line in ax.get_lines()) for ax in occ_fig.axes
    )
    assert len(norm_fig.axes) == len(NORM_LEVELS)
    assert [ax.get_title() for ax in norm_fig.axes] == [
        "none (N1)",
        "global z (N2)",
        "instance z (N3)",
        "point z (N4)",
    ]

    panel_axes = curve_fig.axes[: len(rf.CHANNELS) * len(rf.ATTRIBUTION_METHODS) * len(TRIM_LEVELS)]
    cbar_axes = curve_fig.axes[len(panel_axes) :]
    assert len(panel_axes) == 12
    assert len(cbar_axes) == 2
    assert all(all(line.get_linestyle() != ":" for line in ax.get_lines()) for ax in panel_axes)
    for cbar_ax in cbar_axes:
        white_lines = [line for line in cbar_ax.get_lines() if line.get_color() == "white"]
        assert len(white_lines) == 1


def test_export_writes_the_axis1_figure_tables(tmp_path: Path) -> None:
    n_classes = len(CLASS_NAMES)
    seeds = [
        {
            **{f"test_{metric}": 0.5 + 0.1 * seed for metric in rf.METRICS},
            **{f"generalization_gap_{metric}": 0.1 * seed for metric in rf.METRICS},
            "test_confusion_matrix": (np.eye(n_classes, dtype=int) * (seed + 1) + 1).tolist(),
        }
        for seed in range(2)
    ]
    summary = {
        "class_names": CLASS_NAMES,
        "n_test": 10,
        "results": [{"pipeline": pipeline, "per_seed": seeds} for pipeline in PIPELINE_LEVELS],
    }
    reference = {"n_test": 10, "metrics": dict.fromkeys(rf.METRICS, 0.3)}
    (tmp_path / export_figure_data.SUMMARY_FILE).write_text(json.dumps(summary), encoding="utf-8")
    (tmp_path / export_figure_data.POINT_REFERENCE_FILE).write_text(json.dumps(reference), encoding="utf-8")

    xai_dir = tmp_path / "xai"
    xai_dir.mkdir()
    rng = np.random.default_rng(5)
    for pipeline_id, n_timepoints in (("pad_global_z", 800), ("main_global_z", 550)):
        windows = window_mask(n_timepoints)
        classes = np.array([0, 0, 1, 2, 3])
        indices = np.arange(len(classes))
        for method in rf.ATTRIBUTION_METHODS:
            attr = rng.normal(size=(len(classes), len(rf.CHANNELS), len(windows)))
            save_attributions(
                xai_dir / attribution.ATTRIBUTION_FILE.format(pipeline=pipeline_id, method=method),
                method,
                attr,
                indices,
                classes,
                windows,
            )
    attribution.save_burnt_spot_curves(
        xai_dir / attribution.BURNT_SPOT_CURVES_FILE,
        {"pad_global_z": np.ones((3, 800)), "main_global_z": np.full((3, 800), 2.0)},
        {"pad_global_z": 2, "main_global_z": 2},
    )
    normalization_force_table(rng).assign(channel="force", n=5).to_csv(
        xai_dir / attribution.QUARTILES_FILE, index=False
    )

    paths = export_figure_data.export_figure_data(tmp_path, tmp_path / "data", xai_dir=xai_dir)
    assert sorted(path.stem for path in paths) == sorted(rf.FIGURES)
    primary = read_table(tmp_path / "data", rf.STEM_PRIMARY)
    assert primary[[rf.MEAN_COLUMN, rf.MIN_COLUMN, rf.MAX_COLUMN]].iloc[0].tolist() == pytest.approx([0.55, 0.5, 0.6])
    assert (primary[rf.BASELINE_COLUMN] == 0.3).all()
    confusion = read_table(tmp_path / "data", rf.STEM_CONFUSION)
    row_sums = confusion.groupby([rf.TRIM_COLUMN, rf.NORM_COLUMN, rf.TRUE_COLUMN])[rf.SHARE_COLUMN].sum()
    assert row_sums.tolist() == pytest.approx([1.0] * len(row_sums))
    occ_csv = read_table(tmp_path / "data", rf.STEM_ATTRIBUTION_OCCLUSION)
    assert len(occ_csv) == 3 * (32 + 22) * len(CLASS_NAMES)
    norm_csv = read_table(tmp_path / "data", rf.STEM_NORMALIZATION_FORCE)
    assert rf.N_COLUMN not in norm_csv.columns
    curve_csv = read_table(tmp_path / "data", rf.STEM_ATTRIBUTION_CURVES_BURNT_SPOT)
    assert len(curve_csv) == 2 * 2 * 3 * 800
