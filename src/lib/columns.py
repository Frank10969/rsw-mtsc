"""Column names of the pooled dataset and metadata exclusion lists."""

from __future__ import annotations

import tomllib
from typing import Any

from lib import paths
from lib.constants import DEFECT_CLASS_COLUMN, SAMPLE_ID_COLUMN

TARGET_COLUMN = "defect_group"

CHANNEL_COLUMNS = ["displacement", "force", "resistance"]

FACTORY_COLUMN = "factory"

ALWAYS_EXCLUDED_COLUMNS = (TARGET_COLUMN, DEFECT_CLASS_COLUMN, SAMPLE_ID_COLUMN, FACTORY_COLUMN)


def metadata_exclusions(axis2: bool = False) -> dict[str, Any]:
    """Return the metadata exclusion config read from the exclusions file.

    Parameters
    ----------
    axis2 : bool, default=False
        If True, also exclude the columns listed under ``[axis2]``.

    Returns
    -------
    dict
        ``EXCLUDE_METADATA_COLUMNS``, the sorted excluded column names including
        ``ALWAYS_EXCLUDED_COLUMNS``, and ``EXCLUDE_COLUMN_KEYWORDS``, substrings
        that exclude every column containing them.
    """
    exclusions = tomllib.loads(paths.metadata_exclusions_file().read_text(encoding="utf-8"))
    columns = set(exclusions["metadata"]["columns"]) | set(ALWAYS_EXCLUDED_COLUMNS)
    if axis2:
        columns |= set(exclusions["axis2"]["columns"])
    return {
        "EXCLUDE_METADATA_COLUMNS": sorted(columns),
        "EXCLUDE_COLUMN_KEYWORDS": list(exclusions["metadata"]["keywords"]),
    }
