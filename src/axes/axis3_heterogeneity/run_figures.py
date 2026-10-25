"""Result figures of axis 3 as PNG, rendered from the figure tables."""

from __future__ import annotations

import argparse
from collections.abc import Callable
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import pandas as pd

from axes.axis3_heterogeneity.export_figure_data import AXIS_RESULTS_DIR, DATA_SUBDIR
from axes.axis3_heterogeneity.plots import figures
from lib.logging_setup import configure_root
from lib.visualization.layout import read_table

DATA_DIR = AXIS_RESULTS_DIR / DATA_SUBDIR
FIGURES_DIR = AXIS_RESULTS_DIR / "figures"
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


def render_figures(data_dir: Path, out_dir: Path) -> list[Path]:
    """Render every axis 3 result figure and return the PNG paths."""
    return [draw(read_table(data_dir, stem), out_dir) for stem, draw in FIGURES.items()]


def main() -> None:
    """Render the axis 3 result figures from the command line."""
    configure_root()
    parser = argparse.ArgumentParser(description="Render the axis 3 result figures from their CSV tables.")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR, help="folder with the figure CSV tables")
    parser.add_argument("--out-dir", type=Path, default=FIGURES_DIR, help="folder for the PNG files")
    args = parser.parse_args()
    render_figures(args.data_dir, args.out_dir)


if __name__ == "__main__":
    main()
