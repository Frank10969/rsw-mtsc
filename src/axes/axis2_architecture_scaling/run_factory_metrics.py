"""Test metrics per factory of the axis 2 architectures at the largest size."""

from __future__ import annotations

import argparse
from pathlib import Path

from axes.axis2_architecture_scaling.core.cell_layout import default_run_dir
from axes.axis2_architecture_scaling.core.factory_metrics import (
    STEM_FACTORY_METRICS,
    default_factory_metrics_dir,
    factory_metrics_table,
)
from lib.logging_setup import configure_root
from lib.splits.split_bundle import frozen_split_dir
from lib.visualization.layout import write_table


def main(argv: list[str] | None = None) -> None:
    """Write the axis 2 test metrics per factory from the command line."""
    configure_root()
    parser = argparse.ArgumentParser(description="Score the axis 2 architectures per factory at the largest size.")
    parser.add_argument(
        "--run-dir", type=Path, default=None, help="axis 2 run directory (default <RESULTS_DIR>/axes/axis2/pooled)"
    )
    parser.add_argument("--probe-run-dir", type=Path, help="additional run whose finished cells replace the main run")
    parser.add_argument(
        "--split-dir", type=Path, default=None, help="frozen split dir (default <DATA_DIR>/frozen_split)"
    )
    parser.add_argument(
        "--out-dir", type=Path, default=None, help="output folder (default <RESULTS_DIR>/axes/axis2/factory_metrics)"
    )
    args = parser.parse_args(argv)
    run_dir = default_run_dir() if args.run_dir is None else args.run_dir
    split_dir = frozen_split_dir() if args.split_dir is None else args.split_dir
    out_dir = default_factory_metrics_dir() if args.out_dir is None else args.out_dir
    write_table(factory_metrics_table(run_dir, args.probe_run_dir, split_dir), out_dir, STEM_FACTORY_METRICS)


if __name__ == "__main__":
    main()
