"""Result figures of axis 2 as PNG, rendered from the figure tables."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

from axes.axis2_architecture_scaling.plots.result_figures import FIGURE_DPI, FIGURES, read_table
from lib.constants import DEFAULT_DPI
from lib.logging_setup import configure_root
from lib.paths import DEFAULT_RESULTS_DIR
from lib.visualization.layout import save

AXIS_RESULTS_DIR = DEFAULT_RESULTS_DIR / "axis2"
DATA_DIR = AXIS_RESULTS_DIR / "data"
TABLES_DIR = AXIS_RESULTS_DIR / "tables"
FIGURES_DIR = AXIS_RESULTS_DIR / "figures"


def render_figures(data_dir: Path, out_dir: Path) -> list[Path]:
    """Render every axis 2 result figure from ``data_dir`` into ``out_dir`` and return the PNG paths."""
    return [
        save(draw(read_table(data_dir, stem)), out_dir, stem, dpi=FIGURE_DPI.get(stem, DEFAULT_DPI))
        for stem, draw in FIGURES.items()
    ]


def main() -> None:
    """Render the axis 2 result figures from the command line."""
    configure_root()
    parser = argparse.ArgumentParser(description="Render the axis 2 result figures from their CSV tables.")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR, help="folder with the figure CSV tables")
    parser.add_argument("--out-dir", type=Path, default=FIGURES_DIR, help="folder for the PNG files")
    args = parser.parse_args()
    render_figures(args.data_dir, args.out_dir)


if __name__ == "__main__":
    main()
