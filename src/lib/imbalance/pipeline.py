"""Temperature calibration and prior shift, fitted on validation data."""

from __future__ import annotations

from typing import Any, NamedTuple

import numpy as np
from numpy.typing import NDArray

from lib.imbalance.posthoc import p2p_priors, prior_shift

CALIBRATION_METHOD = "temperature"


class CcvP2pFitted(NamedTuple):
    """Calibration state fitted on the validation set.

    ``ccv`` stands for sklearn's ``CalibratedClassifierCV`` around the frozen
    estimator. ``p2p`` is the prior shift whose reference priors are the mean
    calibrated validation probabilities per class.

    Attributes
    ----------
    calibrator : CalibratedClassifierCV
        Temperature calibrator around the frozen estimator.
    reference : ndarray of shape (n_classes,)
        Mean calibrated validation probability per class, divided out at test time.
    val_ccv_probas : ndarray of shape (n_val, n_classes)
        Calibrated validation probabilities.
    """

    calibrator: Any
    reference: NDArray[Any]
    val_ccv_probas: NDArray[Any]


class CcvP2pApplied(NamedTuple):
    """Calibrated and prior-shifted test outputs.

    Attributes
    ----------
    ccv_probas : ndarray of shape (n_samples, n_classes)
        Calibrated probabilities.
    probas : ndarray of shape (n_samples, n_classes)
        Calibrated probabilities after the prior shift.
    predictions : ndarray of shape (n_samples,)
        Column index of the largest entry in ``probas``.
    """

    ccv_probas: NDArray[Any]
    probas: NDArray[Any]
    predictions: NDArray[Any]


def fit_ccv_p2p(estimator: Any, X_val: NDArray[Any], y_val: NDArray[Any]) -> CcvP2pFitted:
    """Fit temperature calibration and reference priors on validation data.

    The estimator stays frozen. Only the temperature is fitted on ``X_val``.

    Parameters
    ----------
    estimator : classifier
        Fitted classifier with ``predict_proba`` or ``decision_function``.
    X_val : ndarray
        Validation input in the estimator's format.
    y_val : ndarray of shape (n_val,)
        Validation labels.

    Returns
    -------
    CcvP2pFitted

    References
    ----------
    Guo et al., "On calibration of modern neural networks", ICML 2017.
    """
    from sklearn.calibration import CalibratedClassifierCV
    from sklearn.frozen import FrozenEstimator

    calibrator = CalibratedClassifierCV(FrozenEstimator(estimator), method=CALIBRATION_METHOD)
    calibrator.fit(X_val, y_val)
    val_ccv_probas = calibrator.predict_proba(X_val)
    return CcvP2pFitted(calibrator, p2p_priors(val_ccv_probas), val_ccv_probas)


def apply_ccv_p2p(fitted: CcvP2pFitted, X_test: NDArray[Any]) -> CcvP2pApplied:
    """Calibrate test probabilities and apply the prior shift.

    Parameters
    ----------
    fitted : CcvP2pFitted
        Output of ``fit_ccv_p2p``.
    X_test : ndarray
        Test input in the estimator's format.

    Returns
    -------
    CcvP2pApplied
    """
    ccv_probas = fitted.calibrator.predict_proba(X_test)
    probas = prior_shift(ccv_probas, fitted.reference)
    return CcvP2pApplied(ccv_probas, probas, np.asarray(probas).argmax(axis=1))
