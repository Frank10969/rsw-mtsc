from __future__ import annotations

import functools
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
    from pycatch22 import catch22_all

    return tuple(catch22_all(CATCH22_PROBE_SERIES)["names"])


def get_catch22_feature_names(
    channel_names: list[str] | None = None,
    n_channels: int = 1,
) -> list[str]:
    if channel_names is None:
        channel_names = [f"ch{i}" for i in range(n_channels)]
    feature_names: list[str] = []
    for ch_name in channel_names:
        for feat_name in catch22_feature_names():
            feature_names.append(f"{ch_name}_{feat_name}")
    return feature_names


def extract_catch22_sample(sample_index: int, sample_channels: NDArray[Any]) -> tuple[int, NDArray[Any]]:
    from pycatch22 import catch22_all

    n_channels = sample_channels.shape[0]
    row = np.zeros(n_channels * N_CATCH22_FEATURES)
    for channel in range(n_channels):
        ts = np.nan_to_num(sample_channels[channel], nan=0.0, posinf=0.0, neginf=0.0)
        try:
            result = catch22_all(ts.tolist())
            feat_values = result["values"]
            row[channel * N_CATCH22_FEATURES : (channel + 1) * N_CATCH22_FEATURES] = [
                0.0 if np.isnan(v) or np.isinf(v) else v for v in feat_values
            ]
        except Exception:
            pass
    return sample_index, row


def extract_catch22(
    X: NDArray[Any],
    channel_names: list[str] | None = None,
    n_jobs: int = -1,
    progress_desc: str = "Catch22",
) -> tuple[NDArray[Any], list[str]]:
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
        delayed(extract_catch22_sample)(i, X[i])
        for i in tqdm(range(n_samples), desc=progress_desc, unit="sample", leave=False)
    )
    for i, row in results:
        features[i] = row

    feature_names = get_catch22_feature_names(channel_names, n_channels=n_channels)
    return features, feature_names


def catch22_cache_dir(data_dir: str | Path) -> Path:
    return Path(data_dir) / FEATURES_SUBDIR


def save_feature_cache(
    path: Any, features: NDArray[Any], feature_names: list[str], **extra_arrays: NDArray[Any]
) -> None:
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
    with np.load(path, allow_pickle=True) as cached:
        features = cached["features"]
        names = [str(name) for name in cached["feature_names"]]
        extra = {key: cached[key] for key in cached.files if key not in ("features", "feature_names")}
    return features, names, extra


__all__ = [
    "FEATURES_SUBDIR",
    "N_CATCH22_FEATURES",
    "catch22_cache_dir",
    "catch22_feature_names",
    "extract_catch22",
    "extract_catch22_sample",
    "get_catch22_feature_names",
    "load_feature_cache",
    "save_feature_cache",
]
