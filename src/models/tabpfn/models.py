"""Factory for the TabPFN classifier."""

from __future__ import annotations

from typing import Any

from lib.constants import RANDOM_STATE
from lib.logging_setup import get_logger

logger = get_logger(__name__)

TABPFN_ICL_FIT_MODE = "fit_with_cache"
TABPFN_PREPROCESSORS_FIT_MODE = "fit_preprocessors"
TABPFN_ICL_ARTIFACT_FILE = "tabpfn_icl_context.npz"


def build_tabpfn_classifier(
    random_state: int = RANDOM_STATE,
    device: str | None = None,
    **overrides: Any,
) -> Any:
    """Return an unfitted TabPFN classifier with the v3 default configuration.

    Parameters
    ----------
    random_state : int, default=RANDOM_STATE
        Seed of the classifier.
    device : str, default=None
        Torch device name. None lets TabPFN choose.
    **overrides
        Further arguments for ``TabPFNClassifier.create_default_for_version``.

    Returns
    -------
    TabPFNClassifier
        Unfitted classifier.
    """
    from tabpfn import TabPFNClassifier
    from tabpfn.constants import ModelVersion

    kwargs: dict[str, Any] = {"random_state": random_state}
    if device is not None:
        kwargs["device"] = device
    kwargs.update(overrides)
    logger.info("Using local TabPFN (device=%s)", device or "auto")
    return TabPFNClassifier.create_default_for_version(ModelVersion.V3, **kwargs)


def build_tabpfn_icl_classifier(seed: int = RANDOM_STATE, device: str | None = None) -> Any:
    """Return an unfitted class-balanced TabPFN v3 classifier with caching."""
    inner = build_tabpfn_classifier(random_state=seed, device=device, balance_probabilities=True)
    inner.set_params(ignore_pretraining_limits=True, fit_mode=TABPFN_ICL_FIT_MODE)
    return inner
