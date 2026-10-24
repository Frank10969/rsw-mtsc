"""Factory for aeon QUANT classifiers."""

from typing import Any

from aeon.classification.interval_based import QUANTClassifier

from lib.constants import RANDOM_STATE


def make_quant(
    random_state: int = RANDOM_STATE,
    n_jobs: int = -1,
    use_gpu: bool = False,
    **overrides: Any,
) -> QUANTClassifier:
    """Return an unfitted QUANT classifier with a CPU or device transform.

    Parameters
    ----------
    random_state : int, default=RANDOM_STATE
        Seed of the extra-trees head.
    n_jobs : int, default=-1
        Parallel jobs; dropped if the constructor does not accept it.
    use_gpu : bool, default=False
        Use ``QUANTClassifierGPU`` instead of the aeon classifier.
    **overrides
        Further constructor arguments.

    Returns
    -------
    QUANTClassifier
        Unfitted classifier.
    """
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
