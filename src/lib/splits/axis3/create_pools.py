"""Axis 3 entry point: pools, splits and materialized levels."""

import sys

from lib.logging_setup import configure_root, get_logger
from lib.splits.axis3.binning import compute_edge_sets
from lib.splits.axis3.layout import (
    CUTS,
    N_THICKNESS_BINS,
    POOLS_KIND,
    SAMPLE_ID_COL,
    axis3_dir,
    cut_dir,
    require_factory_files,
)
from lib.splits.axis3.materialize import materialize_cut_levels
from lib.splits.axis3.pool_build import build_pools_streaming
from lib.splits.axis3.pool_splits import build_and_check_cut_splits
from lib.splits.axis3.pool_stats import build_report
from lib.splits.factory_data import SplitCreationError
from lib.splits.population import load_population
from lib.splits.sample_identity import MATERIAL_GROUPS

logger = get_logger(__name__)

CREATE_POOLS_LOG_FILE = "create_homogeneous_pools.log"


def main() -> None:
    """Build pools, splits and levels for both cuts and exit 1 on a failed check."""
    require_factory_files()
    output_dir = axis3_dir()
    output_dir.mkdir(parents=True, exist_ok=True)
    configure_root(log_file=output_dir / CREATE_POOLS_LOG_FILE)

    try:
        population = load_population()
    except SplitCreationError as error:
        logger.error("%s", error)
        sys.exit(1)
    whitelist = set(population[SAMPLE_ID_COL])
    logger.info("Curated population whitelist: %d rows", len(whitelist))
    global_edges, local_edges = compute_edge_sets(population)
    expected = build_pools_streaming(global_edges, local_edges, whitelist)

    # streamed pools must hold exactly the curated population
    mismatch = False
    if expected != len(whitelist):
        logger.error("Build population %d != curated population %d rows", expected, len(whitelist))
        mismatch = True
    for cut in CUTS:
        pooled = int(build_report(cut_dir(cut, POOLS_KIND))["rows"].sum())
        logger.info("Reconciliation %s: kept=%d ; pooled=%d", cut, expected, pooled)
        if pooled != expected:
            logger.error("Row mismatch (%s cut): pooled %d != expected %d", cut, pooled, expected)
            mismatch = True
    if mismatch:
        sys.exit(1)

    invariants_ok = True
    materialization_ok = True
    for cut in CUTS:
        if not build_and_check_cut_splits(cut):
            invariants_ok = False
        if not materialize_cut_levels(cut):
            materialization_ok = False
    if not invariants_ok or not materialization_ok:
        logger.error("Split invariants or materialization reconciliation violated - see the errors above")
        sys.exit(1)
    logger.info(
        "Done. %d pools per cut + splits and datasheets written to %s",
        len(MATERIAL_GROUPS) * N_THICKNESS_BINS,
        output_dir,
    )


if __name__ == "__main__":
    main()
