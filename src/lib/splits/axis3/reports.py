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
    reports_dir,
)
from lib.splits.sample_identity import MATERIAL_GROUP_COL, MATERIAL_GROUPS

logger = get_logger(__name__)

CE_VIABILITY_FLOOR = 50


def pool_stats(sub_df: pd.DataFrame) -> dict[str, int | float | bool]:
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
        "viable": bool(ce >= CE_VIABILITY_FLOOR),
    }
    for cls in FOUR_CLASSES:
        c = int(vc.get(cls, 0))
        stat[f"n_{cls}"] = c
        stat[f"pct_{cls}"] = round(c / n * 100, 3) if n else 0.0
    return stat


def build_report(output_dir: Path) -> pd.DataFrame:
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
    pools = dict(iter(df.groupby([MATERIAL_GROUP_COL, thickness_bin_col], observed=True)))
    empty_pool = df.iloc[0:0]
    rows = []
    for material in MATERIAL_GROUPS:
        for tbin in THICKNESS_LABELS:
            sub = pools.get((material, tbin), empty_pool)
            rows.append({"material_group": material, "thickness_bin": tbin, **pool_stats(sub)})
    return pd.DataFrame(rows)


def write_report(report: pd.DataFrame, output_dir: Path, cut: str) -> int:
    csv_path = output_dir / "pools_report.csv"
    total_rows = int(report["rows"].sum())
    total_ce = int(report["critical_error_count"].sum())
    total = {"material_group": "TOTAL", "thickness_bin": "-", "rows": total_rows, "critical_error_count": total_ce}
    pd.concat([report, pd.DataFrame([total])], ignore_index=True).to_csv(csv_path, index=False)

    summary_cols = [
        "material_group",
        "thickness_bin",
        "rows",
        "n_points",
        "thickness_min",
        "thickness_max",
        "critical_error_count",
        "critical_error_pct",
        "viable",
    ]
    logger.info("Saved %s report -> %s", cut, csv_path)
    logger.info("Per-pool report (%s cut):\n%s", cut, report[summary_cols].to_string(index=False))
    return total_rows


def gini_simpson(counts: list[int]) -> float:
    total = float(sum(counts))
    if total <= 0:
        return 0.0
    return 1.0 - sum((count / total) ** 2 for count in counts)


def level_impurities(report: pd.DataFrame) -> dict[str, float]:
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


def balance_factors(report: pd.DataFrame) -> dict[str, float]:
    factors = {}
    for material, pool_rows in report.groupby(MATERIAL_GROUP_COL, observed=True)["rows"]:
        smallest = float(pool_rows.min())
        factors[material] = round(float(pool_rows.max()) / smallest, 3) if smallest else float("inf")
    return factors


COMPARISON_COLS = [
    "cut",
    MATERIAL_GROUP_COL,
    THICKNESS_BIN_COL,
    "rows",
    "n_points",
    "critical_error_count",
    "critical_error_pct",
    "viable",
    "balance_factor",
]


def comparison_table(reports: dict[str, pd.DataFrame]) -> pd.DataFrame:
    frames = []
    for cut, report in reports.items():
        factors = balance_factors(report)
        frames.append(report.assign(cut=cut, balance_factor=report[MATERIAL_GROUP_COL].map(factors))[COMPARISON_COLS])
    return pd.concat(frames, ignore_index=True)


def write_comparison_report(reports: dict[str, pd.DataFrame]) -> Path:
    output_dir = reports_dir()
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "cut_comparison.csv"
    comparison_table(reports).to_csv(csv_path, index=False)
    logger.info("Saved cut comparison -> %s", csv_path)
    return csv_path
