"""External axis 2 validation set, drawn from the frozen training split."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from lib.constants import RANDOM_STATE
from lib.io import load_npz_members
from lib.logging_setup import configure_root, get_logger
from lib.splits.axis2.subsample_creation import (
    CLASS_DISTRIBUTION_FILE,
    TRAIN_SIZES,
    axis2_output_dir,
    class_counts_fractions,
    global_counts_fractions,
)
from lib.splits.factory_data import CRITICAL_ERROR_LABEL
from lib.splits.split_bundle import SPLIT_TRAIN_FILE, frozen_split_dir, read_split_meta
from lib.splits.subsample import proportional_subsample, save_subsample_npz

logger = get_logger(__name__)

VAL_SIZE = 50_000
VAL_SUBDIR = "val"
VAL_FILE = "val.npz"
EXCLUDE_TRAIN_SIZE = max(TRAIN_SIZES)


def val_dir(output_dir: Path) -> Path:
    """Return the validation directory inside ``output_dir``."""
    return Path(output_dir) / VAL_SUBDIR


def build_val_distribution(
    y_train: np.ndarray,
    remaining_local: np.ndarray,
    val_local: np.ndarray,
    classes_raw: Sequence[str],
    priors_global: dict[int, float],
    n_samples_global: int,
    dataset_name: str,
    seed: int,
) -> dict:
    """Return global, source and validation class distributions."""
    global_dist = global_counts_fractions(priors_global, n_samples_global, classes_raw)
    train_dist = class_counts_fractions(y_train, classes_raw)
    val_dist = class_counts_fractions(y_train[val_local], classes_raw)
    ce_code = list(classes_raw).index(CRITICAL_ERROR_LABEL)
    return {
        "dataset": dataset_name,
        "seed": int(seed),
        "n_val": len(val_local),
        "n_pool_remaining": len(remaining_local),
        "global": global_dist,
        "source_train": train_dist,
        "val": val_dist,
        "critical_error_counts": {
            "global": global_dist[CRITICAL_ERROR_LABEL]["count"],
            "source_train": train_dist[CRITICAL_ERROR_LABEL]["count"],
            "pool_remaining": int((y_train[remaining_local] == ce_code).sum()),
            "val": val_dist[CRITICAL_ERROR_LABEL]["count"],
        },
    }


def exclude_indices(y_train: np.ndarray, seed: int, exclude_size: int = EXCLUDE_TRAIN_SIZE) -> np.ndarray:
    """Return a class-proportional draw of positions kept out of validation."""
    return proportional_subsample(np.arange(len(y_train)), y_train, exclude_size, seed)


def create_axis2_val(
    X_train: np.ndarray,
    y_train: np.ndarray,
    point_train: np.ndarray,
    split_meta: dict,
    output_dir: Path,
    val_size: int = VAL_SIZE,
    seed: int = RANDOM_STATE,
    exclude_size: int = EXCLUDE_TRAIN_SIZE,
) -> dict:
    """Draw the external validation set from the frozen training split.

    A class-proportional block of ``exclude_size`` positions is reserved for
    training. Validation is drawn class-proportionally from the rest. An existing
    validation file is reused, while ``CLASS_DISTRIBUTION_FILE`` is rewritten.

    Parameters
    ----------
    X_train : ndarray of shape (n_train, n_channels, n_timepoints)
        Training signals.
    y_train : ndarray of shape (n_train,)
        Integer class codes.
    point_train : ndarray of shape (n_train,)
        Weld point of each sample.
    split_meta : dict
        Frozen split metadata with ``classes_raw``, ``priors_global`` and
        ``n_samples``.
    output_dir : Path
        Axis 2 output directory.
    val_size : int, default=VAL_SIZE
        Validation set size.
    seed : int, default=RANDOM_STATE
        Seed of both draws.
    exclude_size : int, default=EXCLUDE_TRAIN_SIZE
        Size of the reserved training block.

    Returns
    -------
    dict
        Class distribution summary as written to ``CLASS_DISTRIBUTION_FILE``.
    """
    output_dir = Path(output_dir)
    vdir = val_dir(output_dir)
    classes_raw = [str(raw_class) for raw_class in split_meta["classes_raw"]]
    priors_global = {int(k): v for k, v in split_meta["priors_global"].items()}
    n_samples_global = split_meta["n_samples"]

    # Reserve room for the largest training subsample before drawing validation.
    exclude_local_indices = exclude_indices(y_train, seed, exclude_size)
    pool_mask = np.ones(len(y_train), dtype=bool)
    pool_mask[np.asarray(exclude_local_indices, dtype=int)] = False
    remaining_local = np.nonzero(pool_mask)[0]
    npz_path = vdir / VAL_FILE
    if npz_path.exists():
        (val_local,) = load_npz_members(npz_path, "local_indices")
        logger.info("External validation set exists at %s; not overwriting (n=%d frozen)", npz_path, len(val_local))
    else:
        val_local = proportional_subsample(remaining_local, y_train, val_size, seed)
        logger.info(
            "External validation set: %d of %d pool welds (train %d minus proportional draw %d, size target %d)",
            len(val_local),
            len(remaining_local),
            len(y_train),
            len(exclude_local_indices),
            val_size,
        )
        save_subsample_npz(X_train[val_local], y_train[val_local], point_train[val_local], val_local, npz_path)

    distribution = build_val_distribution(
        y_train,
        remaining_local,
        val_local,
        classes_raw,
        priors_global,
        n_samples_global,
        split_meta.get("dataset_name", ""),
        seed,
    )
    vdir.mkdir(parents=True, exist_ok=True)
    (vdir / CLASS_DISTRIBUTION_FILE).write_text(json.dumps(distribution, indent=2), encoding="utf-8")
    logger.info("Wrote external validation class distribution to %s", vdir)
    return distribution


def val_npz_path(output_dir: Path) -> Path:
    """Return the validation file in ``output_dir``.

    Raises FileNotFoundError if the set has not been created.
    """
    path = val_dir(Path(output_dir)) / VAL_FILE
    if not path.exists():
        raise FileNotFoundError(
            f"Axis 2 external validation set not found at {path}. Create it first: "
            "python -m lib.splits.axis2.val_creation"
        )
    return path


def load_axis2_val(output_dir: Path | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return X, y, point and local indices of the validation set.

    Raises FileNotFoundError if the set has not been created.
    """
    if output_dir is None:
        output_dir = axis2_output_dir()
    X, y, point, local_indices = load_npz_members(val_npz_path(output_dir), "X", "y", "point", "local_indices")
    return X, y, point.astype(str), local_indices


def load_frozen_train(split_dir: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return X, y and point of the frozen training split."""
    with np.load(Path(split_dir) / SPLIT_TRAIN_FILE) as archive:
        return archive["X"], archive["y"], archive["point"].astype(str)


def load_val_indices(output_dir: Path) -> np.ndarray:
    """Return the validation positions in the frozen training split.

    Raises FileNotFoundError if the set has not been created.
    """
    # local_indices only, X stays out of memory
    (local_indices,) = load_npz_members(val_npz_path(output_dir), "local_indices")
    return local_indices


def main(argv: list[str] | None = None) -> None:
    """Create the axis 2 external validation set from the frozen split."""
    parser = argparse.ArgumentParser(description="Axis 2 external validation set (50k).")
    parser.add_argument("--val-size", type=int, default=VAL_SIZE, help="Validation size (default 50000).")
    parser.add_argument("--seed", type=int, default=RANDOM_STATE, help="Seed (default lib.constants.RANDOM_STATE).")
    parser.add_argument("--split-dir", default=None, help="Frozen split bundle dir (default <DATA_DIR>/frozen_split).")
    parser.add_argument("--output-dir", default=None, help="Output dir (default <DATA_DIR>/axis2_scaling).")
    args = parser.parse_args(argv)
    configure_root()

    split_dir = Path(args.split_dir) if args.split_dir is not None else frozen_split_dir()
    output_dir = Path(args.output_dir) if args.output_dir is not None else axis2_output_dir()

    X_train, y_train, point_train = load_frozen_train(split_dir)
    split_meta = read_split_meta(split_dir)
    create_axis2_val(X_train, y_train, point_train, split_meta, output_dir, args.val_size, args.seed)
    logger.info("Axis 2 external validation set written to %s", val_dir(output_dir))


if __name__ == "__main__":
    main()
