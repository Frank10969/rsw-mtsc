"""Axis 3 entry point: rebuild splits and levels on existing pools."""

import argparse
import shutil
import sys

from lib.feature_extraction import catch22_cache_dir
from lib.logging_setup import configure_root, get_logger
from lib.splits.axis3.layout import DHI_KIND, DM_KIND, GLOBAL_CUT, POOLS_KIND, axis3_dir, cut_dir
from lib.splits.axis3.materialize import materialize_cut_levels
from lib.splits.axis3.pool_splits import build_and_check_cut_splits

logger = get_logger(__name__)

REBUILD_LOG_FILE = "rebuild_splits.log"
CACHE_LEVEL_KINDS = (DHI_KIND, DM_KIND, POOLS_KIND)


def main() -> None:
    """Rebuild splits and levels of one cut and delete stale feature caches."""
    parser = argparse.ArgumentParser(
        description="Axis 3 split rebuild: splits, invariants and materialized levels on existing pools."
    )
    parser.add_argument("--cut", default=GLOBAL_CUT, help=f"Thickness cut (default {GLOBAL_CUT}).")
    args = parser.parse_args()

    axis3_dir().mkdir(parents=True, exist_ok=True)
    configure_root(log_file=axis3_dir() / REBUILD_LOG_FILE)
    logger.info("Axis 3 split rebuild: cut=%s", args.cut)

    if not build_and_check_cut_splits(args.cut):
        logger.error("split invariants violated, levels not materialized")
        sys.exit(1)
    if not materialize_cut_levels(args.cut):
        logger.error("materialization reconciliation violated")
        sys.exit(1)

    for kind in CACHE_LEVEL_KINDS:
        cache_dir = catch22_cache_dir(cut_dir(args.cut, kind))
        if cache_dir.exists():
            shutil.rmtree(cache_dir)
            logger.info("cache removed: %s", cache_dir)
        else:
            logger.info("no cache: %s", cache_dir)

    logger.info("rebuild done (%s cut)", args.cut)


if __name__ == "__main__":
    main()
