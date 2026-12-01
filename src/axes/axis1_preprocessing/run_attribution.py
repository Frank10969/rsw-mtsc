"""Standalone Axis 1 Occlusion/LIME attribution and force-normalization runner."""

from __future__ import annotations

import argparse
from pathlib import Path

from axes.axis1_preprocessing.core import attribution
from axes.axis1_preprocessing.core.normalization import DEFAULT_CHANNELS
from lib.constants import RANDOM_STATE
from lib.logging_setup import configure_root, get_logger
from lib.xai import MAX_INSTANCES_PER_CLASS, N_LIME_PERTURBATIONS, WINDOW_WIDTH

logger = get_logger(__name__)


def main(argv: list[str] | None = None) -> None:
    """Run Axis 1 XAI attribution and N1-to-N4 normalization from the command line."""
    parser = argparse.ArgumentParser(
        description="Fit Seed-42 N2 MiniRocket models directly for Occlusion/LIME and compute N1-N4 quartiles."
    )
    parser.add_argument("--run-dir", type=Path, required=True, help="Axis 1 run folder holding subsample.npz.")
    parser.add_argument("--out-dir", type=Path, default=None, help="Output folder (default <run-dir>/xai).")
    parser.add_argument(
        "--channels",
        nargs="+",
        default=list(DEFAULT_CHANNELS),
        help="Channels included in N1-to-N4 normalization quartiles.",
    )
    parser.add_argument("--seed", type=int, default=RANDOM_STATE, help="Random seed for N2 fits and selection.")
    parser.add_argument("--max-per-class", type=int, default=MAX_INSTANCES_PER_CLASS, help="Max test welds per class.")
    parser.add_argument(
        "--n-perturbations", type=int, default=N_LIME_PERTURBATIONS, help="LIME perturbations per weld."
    )
    parser.add_argument("--window-width", type=int, default=WINDOW_WIDTH, help="Non-overlapping window width.")
    args = parser.parse_args(argv)

    run_dir = args.run_dir.expanduser().resolve()
    out_dir = args.out_dir.expanduser().resolve() if args.out_dir is not None else run_dir / "xai"
    configure_root()
    logger.info("Running Axis 1 XAI and normalization for %s -> %s", run_dir, out_dir)
    attribution.run_xai_analysis(
        run_dir,
        out_dir,
        channels=args.channels,
        seed=args.seed,
        max_per_class=args.max_per_class,
        n_perturbations=args.n_perturbations,
        width=args.window_width,
    )


if __name__ == "__main__":
    main()
