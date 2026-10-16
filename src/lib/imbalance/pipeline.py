from __future__ import annotations

from typing import Any, NamedTuple

import numpy as np
from numpy.typing import NDArray

from lib.imbalance.posthoc import p2p_priors, prior_shift

CALIBRATION_METHOD = "temperature"


class CcvP2pFitted(NamedTuple):
    calibrator: Any
    reference: NDArray[Any]
    val_ccv_probas: NDArray[Any]


class CcvP2pApplied(NamedTuple):
    ccv_probas: NDArray[Any]
    probas: NDArray[Any]
    predictions: NDArray[Any]


def fit_ccv_p2p(estimator: Any, X_val: NDArray[Any], y_val: NDArray[Any]) -> CcvP2pFitted:
    from sklearn.calibration import CalibratedClassifierCV
    from sklearn.frozen import FrozenEstimator

    calibrator = CalibratedClassifierCV(FrozenEstimator(estimator), method=CALIBRATION_METHOD)
    calibrator.fit(X_val, y_val)
    val_ccv_probas = calibrator.predict_proba(X_val)
    return CcvP2pFitted(calibrator, p2p_priors(val_ccv_probas), val_ccv_probas)


def apply_ccv_p2p(fitted: CcvP2pFitted, X_test: NDArray[Any]) -> CcvP2pApplied:
    ccv_probas = fitted.calibrator.predict_proba(X_test)
    probas = prior_shift(ccv_probas, fitted.reference)
    return CcvP2pApplied(ccv_probas, probas, np.asarray(probas).argmax(axis=1))
