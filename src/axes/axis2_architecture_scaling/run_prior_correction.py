"""Run Axis 2 prior-correction analysis for TabPFN and default XGBoost."""

from __future__ import annotations

import argparse
from pathlib import Path

from axes.axis2_architecture_scaling.core import prior_correction
from axes.axis2_architecture_scaling.core.cell_layout import default_run_dir
from lib.constants import RANDOM_STATE
from lib.logging_setup import configure_root
from lib.splits.axis2.subsample_creation import TRAIN_SIZES


def main(argv: list[str] | None = None) -> None:
    """Run prior reversal, empirical prior shift, and matrix export from the CLI."""
    parser = argparse.ArgumentParser(
        description="Run default XGBoost on TabPFN features, reverse TabPFN prior shift, and build the metric matrix."
    )
    parser.add_argument(
        "--tabpfn-run-dir",
        type=Path,
        default=None,
        help="Axis 2 run folder with tabpfn_icl cells (default <RESULTS_DIR>/axes/axis2/pooled).",
    )
    parser.add_argument(
        "--xgb-cells-dir",
        type=Path,
        default=None,
        help="Optional existing folder with xgboost_unweighted and xgboost_balanced cells; fits them if omitted.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Output folder (default <RESULTS_DIR>/axes/axis2/prior_correction).",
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

    tabpfn_run_dir = default_run_dir() if args.tabpfn_run_dir is None else args.tabpfn_run_dir
    out_dir = prior_correction.default_prior_correction_dir() if args.out_dir is None else args.out_dir
    prior_correction.run_prior_correction_analysis(
        tabpfn_run_dir=tabpfn_run_dir,
        out_dir=out_dir,
        sizes=args.train_sizes,
        xgb_cells_dir=args.xgb_cells_dir,
        data_dir=args.data_dir,
        split_dir=args.split_dir,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
