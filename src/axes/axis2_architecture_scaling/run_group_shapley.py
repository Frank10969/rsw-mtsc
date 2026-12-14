"""Run Axis 2 group Shapley values of TabPFN and the hybrid ensemble."""

from __future__ import annotations

import argparse
from pathlib import Path

from axes.axis2_architecture_scaling.core import group_shapley
from axes.axis2_architecture_scaling.core.cell_layout import default_run_dir
from lib.constants import RANDOM_STATE
from lib.logging_setup import configure_root
from lib.splits.axis2.subsample_creation import TRAIN_SIZES


def main(argv: list[str] | None = None) -> None:
    """Run group Shapley values from the CLI."""
    parser = argparse.ArgumentParser(
        description="Evaluate all coalitions of the four feature groups and write exact group Shapley values."
    )
    parser.add_argument(
        "--run-dir",
        type=Path,
        default=None,
        help="Axis 2 run folder with tabpfn_icl contexts and hybrid cells (default <RESULTS_DIR>/axes/axis2/pooled).",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Output folder (default <RESULTS_DIR>/axes/axis2/group_shapley).",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        choices=list(group_shapley.GROUP_SHAPLEY_MODELS),
        default=list(group_shapley.GROUP_SHAPLEY_MODELS),
        help=f"Models to evaluate (default {list(group_shapley.GROUP_SHAPLEY_MODELS)}).",
    )
    parser.add_argument(
        "--train-sizes",
        type=int,
        nargs="+",
        default=list(TRAIN_SIZES),
        help=f"Training sizes to evaluate (default {list(TRAIN_SIZES)}).",
    )
    parser.add_argument(
        "--data-dir", type=Path, default=None, help="Subsample root (default <DATA_DIR>/axis2_scaling)."
    )
    parser.add_argument(
        "--split-dir", type=Path, default=None, help="Frozen split dir (default <DATA_DIR>/frozen_split)."
    )
    parser.add_argument(
        "--seed", type=int, default=RANDOM_STATE, help="Random seed (default lib.constants.RANDOM_STATE)."
    )
    args = parser.parse_args(argv)
    configure_root()

    group_shapley.run_group_shapley(
        run_dir=default_run_dir() if args.run_dir is None else args.run_dir,
        out_dir=group_shapley.default_group_shapley_dir() if args.out_dir is None else args.out_dir,
        models=args.models,
        sizes=args.train_sizes,
        data_dir=args.data_dir,
        split_dir=args.split_dir,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
