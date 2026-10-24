"""Axis 3 constants and directory layout."""

from pathlib import Path

from lib import paths
from lib.constants import SAMPLE_ID_COLUMN
from lib.splits import factory_data

DEFECT_GROUP_COL = factory_data.DEFECT_GROUP_COL
DEFECT_CLASS_COL = factory_data.DEFECT_CLASS_COL
POINT_COLUMN = factory_data.POINT_COLUMN
CRITICAL_ERROR_LABEL = factory_data.CRITICAL_ERROR_LABEL

N_THICKNESS_BINS = 2
THICKNESS_LABELS = [f"t{i}" for i in range(1, N_THICKNESS_BINS + 1)]

AXIS3_SUBDIR = "axis3"
GLOBAL_CUT = "global"
LOCAL_CUT = "local"
BATCH_SIZE = 50_000

THICKNESS_COL = "total_thickness"

THICKNESS_BIN_COL = "thickness_bin"
THICKNESS_BIN_GLOBAL_COL = "thickness_bin_global"
THICKNESS_BIN_LOCAL_COL = "thickness_bin_local"
SAMPLE_ID_COL = SAMPLE_ID_COLUMN

CUTS = {GLOBAL_CUT: THICKNESS_BIN_GLOBAL_COL, LOCAL_CUT: THICKNESS_BIN_LOCAL_COL}

FOUR_CLASSES = ["OK", "Burnt Spot", "Critical Error", "Surface Defect"]

SPLIT_COL = "split"
TRAIN_LABEL = "train"
TEST_LABEL = "test"
LEVEL_DLO = "D-LO"
LEVEL_DM = "D-M"
LEVEL_DHI = "D-HI"

SPLITS_KIND = "splits"
DHI_KIND = "dhi"
DM_KIND = "dm"
POOLS_KIND = "pools"


def axis3_dir() -> Path:
    """Return the axis 3 output directory below the data directory."""
    return paths.data_dir() / AXIS3_SUBDIR


def require_factory_files() -> None:
    """Raise RuntimeError unless both factory file paths are configured."""
    paths.factory_file("A")
    paths.factory_file("B")


def cut_dir(cut: str, kind: str) -> Path:
    """Return the directory of one cut and kind.

    ``cut`` is a key of ``CUTS``. ``kind`` is ``"pools"``, ``"splits"``, ``"dm"``
    or ``"dhi"``.
    """
    return axis3_dir() / cut / kind
