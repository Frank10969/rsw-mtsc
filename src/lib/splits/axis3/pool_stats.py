"""Pool size, class and thickness statistics and level impurities."""

from pathlib import Path

import pandas as pd

from lib.logging_setup import get_logger
from lib.splits.axis3.layout import (
    CRITICAL_ERROR_LABEL,
    DEFECT_GROUP_COL,
    FOUR_CLASSES,
    LEVEL_DHI,
    LEVEL_DLO,
    LEVEL_DM,
    POINT_COLUMN,
    THICKNESS_BIN_COL,
    THICKNESS_COL,
    THICKNESS_LABELS,
)
from lib.splits.sample_identity import MATERIAL_GROUP_COL, MATERIAL_GROUPS

logger = get_logger(__name__)


def pool_stats(sub_df: pd.DataFrame) -> dict[str, int | float | bool]:
    """Return row, point, thickness and class statistics of one pool."""
    n = len(sub_df)
    vc = sub_df[DEFECT_GROUP_COL].value_counts()
    ce = int(vc.get(CRITICAL_ERROR_LABEL, 0))
    stat = {
        "rows": n,
        "n_points": int(sub_df[POINT_COLUMN].nunique()),
        "thickness_min": round(float(sub_df[THICKNESS_COL].min()), 3),
        "thickness_median": round(float(sub_df[THICKNESS_COL].median()), 3),
        "thickness_max": round(float(sub_df[THICKNESS_COL].max()), 3),
        "critical_error_count": ce,
        "critical_error_pct": round(ce / n * 100, 3) if n else 0.0,
    }
    for cls in FOUR_CLASSES:
        class_count = int(vc.get(cls, 0))
        stat[f"n_{cls}"] = class_count
        stat[f"pct_{cls}"] = round(class_count / n * 100, 3) if n else 0.0
    return stat


def build_report(output_dir: Path) -> pd.DataFrame:
    """Return statistics of every pool file in ``output_dir``."""
    meta_cols = [DEFECT_GROUP_COL, THICKNESS_COL, POINT_COLUMN]
    frames = [pd.DataFrame(columns=[*meta_cols, MATERIAL_GROUP_COL, THICKNESS_BIN_COL])]
    for material in MATERIAL_GROUPS:
        for tbin in THICKNESS_LABELS:
            path = output_dir / f"pool_{material}_{tbin}.parquet"
            if path.exists():
                mdf = pd.read_parquet(path, columns=meta_cols)
                frames.append(mdf.assign(**{MATERIAL_GROUP_COL: material, THICKNESS_BIN_COL: tbin}))
    return build_report_from_frame(pd.concat(frames, ignore_index=True), THICKNESS_BIN_COL)


def build_report_from_frame(df: pd.DataFrame, thickness_bin_col: str) -> pd.DataFrame:
    """Return one statistics row per material group and thickness bin.

    Pools without rows appear with zero counts.
    """
    pools = dict(iter(df.groupby([MATERIAL_GROUP_COL, thickness_bin_col], observed=True)))
    empty_pool = df.iloc[0:0]
    rows = []
    for material in MATERIAL_GROUPS:
        for tbin in THICKNESS_LABELS:
            sub = pools.get((material, tbin), empty_pool)
            rows.append({"material_group": material, "thickness_bin": tbin, **pool_stats(sub)})
    return pd.DataFrame(rows)


def gini_simpson(counts: list[int]) -> float:
    """Return the Gini-Simpson index ``1 - sum(p**2)`` of counts, or 0 if empty."""
    total = float(sum(counts))
    if total <= 0:
        return 0.0
    return 1.0 - sum((count / total) ** 2 for count in counts)


def level_impurities(report: pd.DataFrame) -> dict[str, float]:
    """Return the Gini-Simpson impurity of pool sizes per level.

    D-HI uses all pools, D-M the row-weighted mean over material groups, and
    D-LO is 0.
    """
    total = float(report["rows"].sum())
    dm_impurity = 0.0
    for _, pool_rows in report.groupby(MATERIAL_GROUP_COL, observed=True)["rows"]:
        n_material = float(pool_rows.sum())
        if n_material and total:
            dm_impurity += n_material / total * gini_simpson(pool_rows.tolist())
    return {
        LEVEL_DHI: gini_simpson(report["rows"].tolist()),
        LEVEL_DM: dm_impurity,
        LEVEL_DLO: 0.0,
    }
