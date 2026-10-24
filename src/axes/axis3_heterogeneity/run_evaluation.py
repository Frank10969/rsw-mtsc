"""Pooled evaluation tables and optional run comparison of an axis 3 run."""

from __future__ import annotations

import argparse
from pathlib import Path

from axes.axis3_heterogeneity.core.artifact_layout import POOLED_SUBDIR, RUN_COMPARISON_SUBDIR, resolve_pooled_dir
from axes.axis3_heterogeneity.core.evaluate import LOG_FILE, run_evaluation
from axes.axis3_heterogeneity.core.training_base import default_out_dir
from lib.constants import RANDOM_STATE
from lib.evaluation.stats import ALPHA_DEFAULT, BOOTSTRAP_RESAMPLES_DEFAULT, InferenceSettings
from lib.logging_setup import configure_root


def main(argv: list[str] | None = None) -> None:
    """Parse arguments and run the pooled evaluation."""
    parser = argparse.ArgumentParser(description="Axis 3 pooled evaluation of the training base outputs.")
    parser.add_argument(
        "--run-dir",
        default=None,
        help="Folder of the training base outputs (default <RESULTS_DIR>/axes/axis3/heterogeneity_<date>).",
    )
    parser.add_argument("--out-dir", default=None, help=f"Output folder (default <run-dir>/{POOLED_SUBDIR}).")
    parser.add_argument("--alpha", type=float, default=ALPHA_DEFAULT, help=f"Alpha (default {ALPHA_DEFAULT}).")
    parser.add_argument(
        "--bootstrap-resamples",
        type=int,
        default=BOOTSTRAP_RESAMPLES_DEFAULT,
        help=f"Paired bootstrap resamples (default {BOOTSTRAP_RESAMPLES_DEFAULT}).",
    )
    parser.add_argument("--seed", type=int, default=RANDOM_STATE, help=f"Bootstrap seed (default {RANDOM_STATE}).")
    parser.add_argument(
        "--reference-dir",
        default=None,
        help=f"Reference run on the same test set, read only; paired run comparison in <out-dir>/{RUN_COMPARISON_SUBDIR}.",
    )
    args = parser.parse_args(argv)

    run_dir = Path(args.run_dir) if args.run_dir else default_out_dir()
    target = resolve_pooled_dir(run_dir, args.out_dir)
    target.mkdir(parents=True, exist_ok=True)
    configure_root(log_file=str(target / LOG_FILE))
    inference = InferenceSettings(args.alpha, args.bootstrap_resamples, args.seed)
    run_evaluation(run_dir, target, inference, args.reference_dir)


if __name__ == "__main__":
    main()
