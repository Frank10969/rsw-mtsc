"""Quantile thickness bins, global and per material group."""

from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from lib.logging_setup import get_logger
from lib.splits.axis3.layout import (
    N_THICKNESS_BINS,
    THICKNESS_COL,
    THICKNESS_LABELS,
)
from lib.splits.population import material_groups
from lib.splits.sample_identity import MATERIAL_GROUP_COL

logger = get_logger(__name__)


def quantile_edges(values: NDArray[Any], n_bins: int) -> list[float]:
    """Return ``n_bins + 1`` quantile edges with infinite outer edges."""
    inner = np.quantile(values, np.linspace(0, 1, n_bins + 1)[1:-1])
    return [-np.inf, *inner.tolist(), np.inf]


def compute_edge_sets(population: pd.DataFrame) -> tuple[list[float], dict[str, list[float]]]:
    """Return global and per-material thickness edges of the population."""
    population = population.assign(**{MATERIAL_GROUP_COL: material_groups(population)})[
        [MATERIAL_GROUP_COL, THICKNESS_COL]
    ]
    global_edges = quantile_edges(population[THICKNESS_COL].to_numpy(), N_THICKNESS_BINS)
    local_edges = compute_local_thickness_edges(population, N_THICKNESS_BINS)
    logger.info("Global thickness %d-quantile edges over %d rows: %s", N_THICKNESS_BINS, len(population), global_edges)
    for material, edges in local_edges.items():
        n_rows = int((population[MATERIAL_GROUP_COL] == material).sum())
        logger.info("Local thickness %d-quantile edges %s over %d rows: %s", N_THICKNESS_BINS, material, n_rows, edges)
    return global_edges, local_edges


def compute_local_thickness_edges(df: pd.DataFrame, n_bins: int = N_THICKNESS_BINS) -> dict[str, list[float]]:
    """Return quantile thickness edges per material group."""
    return {
        material: quantile_edges(sub[THICKNESS_COL].to_numpy(), n_bins)
        for material, sub in df.groupby(MATERIAL_GROUP_COL, observed=True)
    }


def cut_thickness(values: pd.Series, edges: list[float]) -> pd.Series:
    """Return the thickness bin label of each value for the given edges."""
    return pd.cut(values, bins=edges, labels=THICKNESS_LABELS).astype(str)  # plain str, values outside edges give nan


def assign_local_thickness_bins(df: pd.DataFrame, local_edges: dict[str, list[float]]) -> pd.Series:
    """Return the thickness bin label of each row from its material's edges."""
    return df.groupby(MATERIAL_GROUP_COL, group_keys=False)[THICKNESS_COL].apply(
        lambda s: cut_thickness(s, local_edges[s.name])
    )
