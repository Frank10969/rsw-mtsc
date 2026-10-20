from __future__ import annotations

from typing import Any

from lib.constants import RANDOM_STATE
from lib.logging_setup import get_logger

logger = get_logger(__name__)


def build_tabpfn_classifier(
    random_state: int = RANDOM_STATE,
    device: str | None = None,
    **overrides: Any,
) -> Any:
    from tabpfn import TabPFNClassifier
    from tabpfn.constants import ModelVersion

    kwargs: dict[str, Any] = {"random_state": random_state}
    if device is not None:
        kwargs["device"] = device
    kwargs.update(overrides)
    logger.info("Using local TabPFN (device=%s)", device or "auto")
    return TabPFNClassifier.create_default_for_version(ModelVersion.V3, **kwargs)
