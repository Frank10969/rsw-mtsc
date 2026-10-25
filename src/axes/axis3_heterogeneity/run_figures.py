"""Axis 3 result figures as PNG from the figure data CSVs."""

from __future__ import annotations

import argparse
from collections.abc import Callable
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import pandas as pd

from axes.axis3_heterogeneity.export_figure_data import AXIS_RESULTS_DIR, CSV_SUFFIX, DATA_SUBDIR
from axes.axis3_heterogeneity.plots import figures
from lib.logging_setup import configure_root

FIGURES_SUBDIR = "figures"
FIGURES: dict[str, Callable[[pd.DataFrame, Path], Path]] = {
    figures.METRIC_COMPARISON_STEM: figures.figure_metric_comparison,
    figures.CONFUSION_STEM: figures.figure_confusion_matrices,
    figures.GAP_STEM: figures.figure_generalization_gap,
    figures.MATERIAL_STEM: figures.figure_material_groups,
    figures.ABLATION_STEM: figures.figure_metadata_ablation,
    figures.LADDER_STEM: figures.figure_context_ladder,
    figures.LADDER_NO_CE_STEM: lambda data, out_dir: figures.figure_context_ladder(
        data, out_dir, figures.LADDER_NO_CE_STEM
    ),
}


def render_all(data_dir: Path, out_dir: Path) -> list[Path]:
    """Render every figure from ``<data_dir>/<stem>.csv`` into ``out_dir``."""
    return [draw(pd.read_csv(data_dir / f"{stem}{CSV_SUFFIX}"), out_dir) for stem, draw in FIGURES.items()]


def main(argv: list[str] | None = None) -> None:
    """Parse arguments and render the figures."""
    parser = argparse.ArgumentParser(description="Axis 3 result figures from the figure data CSVs.")
    parser.add_argument("--data-dir", default=str(AXIS_RESULTS_DIR / DATA_SUBDIR), help="Folder of the figure CSVs.")
    parser.add_argument("--out-dir", default=str(AXIS_RESULTS_DIR / FIGURES_SUBDIR), help="Folder of the PNGs.")
    args = parser.parse_args(argv)
    configure_root()
    render_all(Path(args.data_dir), Path(args.out_dir))


if __name__ == "__main__":
    main()
