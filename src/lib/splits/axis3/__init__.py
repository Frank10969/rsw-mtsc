"""Homogeneous pools by material group and thickness bin for axis 3."""

from lib.splits.axis3.layout import (  # noqa: F401
    BATCH_SIZE,
    CRITICAL_ERROR_LABEL,
    CUTS,
    DEFECT_GROUP_COL,
    FOUR_CLASSES,
    GLOBAL_CUT,
    LEVEL_DHI,
    LEVEL_DLO,
    LEVEL_DM,
    LOCAL_CUT,
    N_THICKNESS_BINS,
    POINT_COLUMN,
    SPLITS_KIND,
    TEST_LABEL,
    THICKNESS_BIN_COL,
    THICKNESS_COL,
    THICKNESS_LABELS,
    TRAIN_LABEL,
    cut_dir,
)
from lib.splits.sample_identity import MATERIAL_GROUP_COL, MATERIAL_GROUPS  # noqa: F401
