"""catch22 feature extraction and feature cache files."""

from __future__ import annotations

import functools
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from lib.logging_setup import get_logger

logger = get_logger(__name__)

N_CATCH22_FEATURES = 22
CATCH22_PROBE_SERIES = [1.0, 2.0, 3.0, 4.0, 5.0]
FEATURES_SUBDIR = "features"


@functools.cache
def catch22_feature_names() -> tuple[str, ...]:
    """Return the catch22 feature names in output order."""
    from pycatch22 import catch22_all

    return tuple(catch22_all(CATCH22_PROBE_SERIES)["names"])


def get_catch22_feature_names(
    channel_names: list[str] | None = None,
    n_channels: int = 1,
) -> list[str]:
    """Return ``<channel>_<feature>`` names for all channels.

    Parameters
    ----------
    channel_names : list of str, default=None
        Channel prefixes. None uses ``ch0``, ``ch1``, ... for ``n_channels``.
    n_channels : int, default=1
        Used only when ``channel_names`` is None.
    """
    if channel_names is None:
        channel_names = [f"ch{i}" for i in range(n_channels)]
    feature_names: list[str] = []
    for ch_name in channel_names:
        for feat_name in catch22_feature_names():
            feature_names.append(f"{ch_name}_{feat_name}")
    return feature_names


def extract_catch22_sample(sample_channels: NDArray[Any]) -> NDArray[Any]:
    """Return the catch22 features of one sample.

    Non-finite inputs and outputs are replaced by 0. A channel whose extraction
    fails keeps all-zero features.

    Parameters
    ----------
    sample_channels : ndarray of shape (n_channels, n_timepoints)
        Series of one sample.

    Returns
    -------
    row : ndarray of shape (n_channels * N_CATCH22_FEATURES,)
        Features grouped by channel.
    """
    from pycatch22 import catch22_all

    n_channels = sample_channels.shape[0]
    row = np.zeros(n_channels * N_CATCH22_FEATURES)
    for channel in range(n_channels):
        # catch22 sees finite values only
        ts = np.nan_to_num(sample_channels[channel], nan=0.0, posinf=0.0, neginf=0.0)
        try:
            result = catch22_all(ts.tolist())
            feat_values = result["values"]
            # non-finite outputs become 0 like the inputs
            row[channel * N_CATCH22_FEATURES : (channel + 1) * N_CATCH22_FEATURES] = np.nan_to_num(
                feat_values, nan=0.0, posinf=0.0, neginf=0.0
            )
        except Exception:
            pass  # failed channel keeps its zero features
    return row


def extract_catch22(
    X: NDArray[Any],
    channel_names: list[str] | None = None,
    n_jobs: int = -1,
    progress_desc: str = "Catch22",
) -> tuple[NDArray[Any], list[str]]:
    """Compute catch22 features for every sample and channel in parallel.

    Parameters
    ----------
    X : ndarray of shape (n_samples, n_channels, n_timepoints)
        Series. A 2-D array of shape (n_samples, n_timepoints) is one channel.
    channel_names : list of str, default=None
        Feature name prefixes. None uses ``ch0``, ``ch1``, ...
    n_jobs : int, default=-1
        Joblib workers. -1 uses all cores.
    progress_desc : str, default="Catch22"
        Progress bar label.

    Returns
    -------
    features : ndarray of shape (n_samples, n_channels * N_CATCH22_FEATURES)
    feature_names : list of str

    Raises
    ------
    ImportError
        If pycatch22 is not installed.

    References
    ----------
    Lubba et al., "catch22: CAnonical Time-series CHaracteristics", Data Mining
    and Knowledge Discovery, 2019.
    """
    try:
        import pycatch22  # noqa: F401
    except ImportError:
        raise ImportError("pycatch22 not installed. Run: pip install pycatch22")

    from joblib import Parallel, delayed
    from tqdm import tqdm

    X = np.asarray(X)
    if X.ndim == 2:
        X = X[:, np.newaxis, :]
    elif X.ndim != 3:
        raise ValueError(f"Expected 2D or 3D array, got shape {X.shape}")

    n_samples, n_channels, _ = X.shape
    features = np.zeros((n_samples, n_channels * N_CATCH22_FEATURES))

    results = Parallel(n_jobs=n_jobs)(
        delayed(extract_catch22_sample)(X[i])
        for i in tqdm(range(n_samples), desc=progress_desc, unit="sample", leave=False)
    )
    # joblib returns the rows in input order
    for i, row in enumerate(results):
        features[i] = row

    feature_names = get_catch22_feature_names(channel_names, n_channels=n_channels)
    return features, feature_names


def catch22_cache_dir(data_dir: str | Path) -> Path:
    """Return the feature cache directory below ``data_dir``."""
    return Path(data_dir) / FEATURES_SUBDIR


def save_feature_cache(
    path: Any, features: NDArray[Any], feature_names: list[str], **extra_arrays: NDArray[Any]
) -> None:
    """Write features, their names and extra arrays to a compressed npz file."""
    from pathlib import Path

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        features=features,
        feature_names=np.array(feature_names, dtype=object),
        **extra_arrays,  # type: ignore[arg-type]
    )
    logger.info("Feature cache written: %s (%d samples, %d features)", path, len(features), features.shape[1])


def load_feature_cache(path: Any) -> tuple[NDArray[Any], list[str], dict[str, NDArray[Any]]]:
    """Return features, feature names and extra arrays from a feature cache."""
    with np.load(path, allow_pickle=True) as cached:
        features = cached["features"]
        names = [str(name) for name in cached["feature_names"]]
        extra = {key: cached[key] for key in cached.files if key not in ("features", "feature_names")}
    return features, names, extra


def load_or_extract_features(
    cache_path: str | Path,
    expected_rows: int,
    extract: Callable[[], tuple[NDArray[Any], list[str]]],
) -> tuple[NDArray[Any], list[str]]:
    """Return cached features if row count matches, else extract and cache.

    Parameters
    ----------
    cache_path : str or Path
        Cache archive path.
    expected_rows : int
        Required row count. A mismatched cache is recomputed and overwritten.
    extract : callable
        Zero-argument callable returning ``(features, feature_names)``.

    Returns
    -------
    features : ndarray of shape (expected_rows, n_features)
        Extracted or cached features.
    names : list of str
        Feature names.
    """
    path = Path(cache_path)
    if path.exists():
        features, names, _ = load_feature_cache(path)
        if len(features) == expected_rows:
            logger.info("Catch22 cache hit: %s", path)
            return features, names
        logger.warning("Catch22 cache %s: %d rows, %d expected, re-extract", path, len(features), expected_rows)
    features, names = extract()
    save_feature_cache(path, features, names)
    return features, names


__all__ = [
    "FEATURES_SUBDIR",
    "N_CATCH22_FEATURES",
    "catch22_cache_dir",
    "catch22_feature_names",
    "extract_catch22",
    "extract_catch22_sample",
    "get_catch22_feature_names",
    "load_feature_cache",
    "load_or_extract_features",
    "save_feature_cache",
]
