"""Run Axis 2 TabPFN five-subset feature refits."""

from __future__ import annotations

import argparse
from pathlib import Path

from axes.axis2_architecture_scaling.core import tabpfn_subsets
from lib.constants import RANDOM_STATE
from lib.logging_setup import configure_root
from lib.splits.axis2.subsample_creation import TRAIN_SIZES


def main(argv: list[str] | None = None) -> None:
    """Run TabPFN five-subset feature refits from the CLI."""
    parser = argparse.ArgumentParser(
        description="Refit TabPFN on the five main-text feature subsets across train sizes."
    )
    parser.add_argument(
        "--tabpfn-run-dir",
        type=Path,
        default=None,
        help="Optional Axis 2 run folder with persisted tabpfn_icl contexts.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Output folder (default <RESULTS_DIR>/axes/axis2/tabpfn_subsets).",
    )
    parser.add_argument(
        "--train-sizes",
        type=int,
        nargs="+",
        default=list(TRAIN_SIZES),
        help=f"Training sizes to evaluate (default {list(TRAIN_SIZES)}).",
    )
    parser.add_argument(
        "--subsets",
        nargs="+",
        choices=list(tabpfn_subsets.TABPFN_SUBSETS),
        default=list(tabpfn_subsets.TABPFN_SUBSETS),
        help=f"Feature subsets to evaluate (default {list(tabpfn_subsets.TABPFN_SUBSETS)}).",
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

    out_dir = tabpfn_subsets.default_tabpfn_subsets_dir() if args.out_dir is None else args.out_dir
    tabpfn_subsets.run_tabpfn_subsets_analysis(
        out_dir=out_dir,
        sizes=args.train_sizes,
        subsets=args.subsets,
        tabpfn_run_dir=args.tabpfn_run_dir,
        data_dir=args.data_dir,
        split_dir=args.split_dir,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
