"""Case counts and Balanced Accuracy per factory and level of an axis 3 run."""

from __future__ import annotations

import argparse
from pathlib import Path

from axes.axis3_heterogeneity.core.artifact_layout import (
    POOLED_SUBDIR,
    class_indices,
    resolve_pooled_dir,
    tree_classes,
)
from axes.axis3_heterogeneity.core.evaluate import factory_level_table, load_predictions
from lib.logging_setup import configure_root
from lib.visualization.layout import write_table

FACTORY_TABLE = "factory_levels"


def main(argv: list[str] | None = None) -> None:
    """Parse arguments and write the per-factory level table."""
    parser = argparse.ArgumentParser(description="Axis 3 level metrics per factory from the test predictions.")
    parser.add_argument("--run-dir", required=True, help="Folder of the training base outputs.")
    parser.add_argument("--out-dir", default=None, help=f"Output folder (default <run-dir>/{POOLED_SUBDIR}).")
    args = parser.parse_args(argv)
    configure_root()

    run_dir = Path(args.run_dir)
    frames = load_predictions(run_dir)
    indices = class_indices(tree_classes(run_dir, list(frames)))
    write_table(factory_level_table(frames, indices), resolve_pooled_dir(run_dir, args.out_dir), FACTORY_TABLE)


if __name__ == "__main__":
    main()
