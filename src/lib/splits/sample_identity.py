"""Material group assignment and stable sample ids."""

import numpy as np
import pandas as pd

MATERIAL_GROUP_COL = "material_group"
MATERIAL_GROUPS = ["conv_steel", "ahss", "phs"]

PHS_COL = "material_type_Press Hardening Steel"
AHSS_COL = "material_type_Advanced High Strength Steel"
MILD_COL = "material_type_Mild Steel"
IF_COL = "material_type_Interstitial Free Steel"
HSLA_COLS = [
    "material_type_High Strength Low Alloy Steel",
    "material_type_High Strength Low Alloy Steel (Hot Rolled)",
]
CONV_LOW_CARBON_COL = "material_type_Conventional Low-Carbon Steels"

RAW_MATERIAL_COLS = [PHS_COL, AHSS_COL, MILD_COL, IF_COL, *HSLA_COLS]

FACTORY_LABELS = ("A", "B")
FACTORY_ID_SEPARATOR = ":"


def material_present(df: pd.DataFrame, column: str) -> pd.Series:
    """Return a mask of rows where a material type column is positive."""
    return df[column].fillna(0) > 0


def assign_material_group(df: pd.DataFrame) -> pd.Series:
    """Assign ``phs``, ``ahss`` or ``conv_steel`` to each row.

    Press hardening steel takes precedence over AHSS. Rows with neither are
    conventional steel.
    """
    has_phs = material_present(df, PHS_COL)
    has_ahss = material_present(df, AHSS_COL)
    # np.select takes the first true condition, so phs wins over ahss
    return pd.Series(np.select([has_phs, has_ahss], ["phs", "ahss"], default="conv_steel"), index=df.index)


def consolidate_conv_material(df: pd.DataFrame) -> pd.DataFrame:
    """Merge the mild and interstitial-free steel columns into one indicator."""
    conv_low_carbon = (material_present(df, MILD_COL) | material_present(df, IF_COL)).astype("int8")
    return df.drop(columns=[MILD_COL, IF_COL]).assign(**{CONV_LOW_CARBON_COL: conv_low_carbon})


def assign_sample_ids(bdf: pd.DataFrame, factory: str, row_offset: int) -> pd.Series:
    """Return ids ``<factory>:<row>`` with lowercase factory, from ``row_offset``."""
    prefix = f"{factory.lower()}{FACTORY_ID_SEPARATOR}"
    return pd.Series([prefix + str(i) for i in range(row_offset, row_offset + len(bdf))], index=bdf.index)


def factory_from_sample_ids(sample_ids: pd.Series) -> pd.Series:
    """Return the factory ``A`` or ``B`` of each ``<factory>:<row>`` sample id.

    Raises
    ------
    ValueError
        If a sample id has no factory prefix followed by the separator.
    """
    parts = sample_ids.astype(str).str.partition(FACTORY_ID_SEPARATOR)
    factories = parts[0].str.upper()
    unknown = (parts[1] != FACTORY_ID_SEPARATOR) | ~factories.isin(FACTORY_LABELS)
    if unknown.any():
        raise ValueError(f"{int(unknown.sum())} sample ids without factory prefix")
    return factories
