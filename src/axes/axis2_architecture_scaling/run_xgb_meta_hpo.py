"""Writes grid search scores and best parameters of the XGBoost metadata learner."""

from __future__ import annotations

import argparse
from pathlib import Path

from axes.axis2_architecture_scaling.core.xgb_meta_hpo import default_hpo_dir, run_hpo
from lib.constants import RANDOM_STATE
from lib.logging_setup import configure_root
from lib.splits.axis2.subsample_creation import axis2_output_dir
from lib.splits.split_bundle import frozen_split_dir


def main(argv: list[str] | None = None) -> None:
    """Run the grid search from the command line."""
    parser = argparse.ArgumentParser(description="Axis 2 grid search for the hybrid XGBoost metadata learner.")
    parser.add_argument("--split-dir", default=None, help="Frozen split bundle dir (default <DATA_DIR>/frozen_split).")
    parser.add_argument("--axis2-dir", default=None, help="Axis 2 data dir (default <DATA_DIR>/axis2_scaling).")
    parser.add_argument("--out-dir", default=None, help="Output dir (default <RESULTS_DIR>/axes/axis2/xgb_meta_hpo).")
    parser.add_argument("--seed", type=int, default=RANDOM_STATE, help="Seed (default lib.constants.RANDOM_STATE).")
    args = parser.parse_args(argv)
    configure_root()

    split_dir = frozen_split_dir() if args.split_dir is None else Path(args.split_dir)
    axis2_dir = axis2_output_dir() if args.axis2_dir is None else Path(args.axis2_dir)
    out_dir = default_hpo_dir() if args.out_dir is None else Path(args.out_dir)
    run_hpo(split_dir, axis2_dir, out_dir, args.seed)


if __name__ == "__main__":
    main()
