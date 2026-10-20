from typing import Any

from aeon.classification.interval_based import QUANTClassifier

from lib.constants import RANDOM_STATE


def make_quant(
    random_state: int = RANDOM_STATE,
    n_jobs: int = -1,
    use_gpu: bool = False,
    **overrides: Any,
) -> QUANTClassifier:
    if use_gpu:
        from models.quant.gpu_quant import QUANTClassifierGPU

        cls: type[QUANTClassifier] = QUANTClassifierGPU
    else:
        cls = QUANTClassifier

    base_kwargs: dict[str, Any] = {"random_state": random_state}
    base_kwargs.update(overrides or {})
    try:
        return cls(n_jobs=n_jobs, **base_kwargs)
    except TypeError:
        return cls(**base_kwargs)
