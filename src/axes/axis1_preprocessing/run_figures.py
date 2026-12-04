"""Result figures of axis 1 as PNG, rendered from the figure tables."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

from axes.axis1_preprocessing.plots.result_figures import FIGURES, OPTIONAL_STEMS
from lib.logging_setup import configure_root
from lib.paths import DEFAULT_RESULTS_DIR
from lib.visualization.layout import CSV_SUFFIX, read_table, save

AXIS_RESULTS_DIR = DEFAULT_RESULTS_DIR / "axis1"
DATA_DIR = AXIS_RESULTS_DIR / "data"
FIGURES_DIR = AXIS_RESULTS_DIR / "figures"


def render_figures(data_dir: Path, out_dir: Path) -> list[Path]:
    """Render every available axis 1 result figure and return the PNG paths."""
    paths: list[Path] = []
    for stem, draw in FIGURES.items():
        if stem in OPTIONAL_STEMS and not (data_dir / f"{stem}{CSV_SUFFIX}").exists():
            continue
        paths.append(save(draw(read_table(data_dir, stem)), out_dir, stem))
    return paths


def main() -> None:
    """Render the axis 1 result figures from the command line."""
    configure_root()
    parser = argparse.ArgumentParser(description="Render the axis 1 result figures from their CSV tables.")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR, help="folder with the figure CSV tables")
    parser.add_argument("--out-dir", type=Path, default=FIGURES_DIR, help="folder for the PNG files")
    args = parser.parse_args()
    render_figures(args.data_dir, args.out_dir)


if __name__ == "__main__":
    main()
