"""Hybrid ensemble cell over channel and metadata views."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

import joblib
import numpy as np
import pandas as pd
from sklearn.utils.class_weight import compute_sample_weight

from axes.axis2_architecture_scaling.core.cell_layout import load_test_meta_rows, load_train_meta_rows
from lib.columns import CHANNEL_COLUMNS, TARGET_COLUMN, metadata_exclusions
from lib.logging_setup import get_logger

if TYPE_CHECKING:
    from axes.axis2_architecture_scaling.core.cell_context import CellContext

logger = get_logger(__name__)

HYBRID_MODEL = "hybrid"
HYDRA_LEARNER = "hydra"
QUANT_LEARNER = "quant"
METADATA_LEARNER = "xgboost_meta"
# stacking order of the base learner votes
HYBRID_BASE_LEARNERS = (HYDRA_LEARNER, QUANT_LEARNER, METADATA_LEARNER)
BASE_LEARNER_PRED_KEY_TEMPLATE = "base_learner_pred_{name}"
HYBRID_BASE_LEARNER_ARTIFACT_TEMPLATE = "hybrid_base_learner_{name}.joblib"
XGB_META_TUNED_PARAMS = {
    "colsample_bytree": 1.0,
    "learning_rate": 0.03,
    "max_depth": 4,
    "min_child_weight": 1,
    "n_estimators": 200,
    "subsample": 1.0,
}
HYBRID_PREDICT_CHUNK_ROWS = 50_000
NATIVE_CATEGORY_COLUMNS = ["point"]


def channels_to_dataframe(X: np.ndarray, channel_columns: list[str] = CHANNEL_COLUMNS) -> pd.DataFrame:
    """Convert a case tensor to a frame with one series column per channel.

    Parameters
    ----------
    X : ndarray of shape (n_cases, n_channels, n_timepoints)
        Cases.
    channel_columns : list of str, default=CHANNEL_COLUMNS
        Column name of each channel, in channel order.

    Returns
    -------
    frame : DataFrame of shape (n_cases, n_channels)
        Each cell holds the series of one case and channel.
    """
    return pd.DataFrame({name: list(X[:, i, :]) for i, name in enumerate(channel_columns)})


def build_view(X: np.ndarray, meta_rows: pd.DataFrame) -> pd.DataFrame:
    """Join channel columns and metadata rows of the same cases into one frame."""
    if len(meta_rows) != len(X):
        raise ValueError(f"row mismatch: cases {len(X)}, metadata {len(meta_rows)}")
    channels = channels_to_dataframe(X)
    return pd.concat([channels, meta_rows.reset_index(drop=True)], axis=1)


def build_train_view(X: np.ndarray, context: CellContext) -> pd.DataFrame:
    """Build the view of training cases from the split's training metadata."""
    meta_rows = load_train_meta_rows(context.split_dir, context.local_indices)
    return build_view(X, meta_rows)


class BalancedSampleWeightEstimator:
    """Wrapper that fits the inner estimator with balanced sample weights.

    Parameters
    ----------
    inner : object
        Estimator whose ``fit`` accepts ``sample_weight``.
    """

    def __init__(self, inner: Any) -> None:
        self.inner = inner

    def fit(self, X: np.ndarray, y: np.ndarray) -> BalancedSampleWeightEstimator:
        """Fit the inner estimator with weights inverse to class frequency."""
        self.inner.fit(X, y, sample_weight=compute_sample_weight("balanced", y))
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict with the inner estimator."""
        return self.inner.predict(X)


def build_xgb_meta_estimator(params: dict[str, Any], seed: int) -> Any:
    """Build the class-balanced XGBoost learner on the metadata view.

    Parameters
    ----------
    params : dict
        XGBoost hyperparameters.
    seed : int
        Random seed.

    Returns
    -------
    estimator : MetadataViewEstimator
        Unfitted estimator that takes the joined view.
    """
    from models.hybrid_ensemble.routing import MetadataViewEstimator
    from models.xgboost_meta.estimator import XGBoostMetaEstimator

    return MetadataViewEstimator(
        BalancedSampleWeightEstimator(XGBoostMetaEstimator(random_state=seed, xgb_params=params)),
        target_column=TARGET_COLUMN,
        channel_columns=CHANNEL_COLUMNS,
        config=metadata_exclusions(axis2=True),
        native_category_columns=NATIVE_CATEGORY_COLUMNS,
    )


def build_hybrid_base_learners(seed: int, known_tensors: Any) -> list[tuple[str, Any]]:
    """Return the named base learners of the hybrid ensemble.

    Parameters
    ----------
    seed : int
        Random seed of every learner.
    known_tensors : KnownTensorViews
        Shared map from view to its case tensor, so channel learners skip rebuilding the tensor.

    Returns
    -------
    base_learners : list of (str, object)
        Hydra and QUANT on the channels, XGBoost on the metadata.
    """
    from models.hybrid_ensemble.routing import ChannelViewEstimator
    from models.hydra.estimator import HydraEstimator
    from models.quant.estimator import QuantEstimator
    from models.quant.pasting import DEFAULT_PASTING_BATCH_ROWS

    learners = {
        HYDRA_LEARNER: ChannelViewEstimator(
            HydraEstimator(random_state=seed, class_weight="balanced"),
            channel_columns=CHANNEL_COLUMNS,
            known_tensors=known_tensors,
        ),
        QUANT_LEARNER: ChannelViewEstimator(
            QuantEstimator(
                random_state=seed,
                use_gpu=True,
                class_weight="balanced",
                pasting_batch_rows=DEFAULT_PASTING_BATCH_ROWS,
            ),
            channel_columns=CHANNEL_COLUMNS,
            known_tensors=known_tensors,
        ),
        METADATA_LEARNER: build_xgb_meta_estimator(XGB_META_TUNED_PARAMS, seed),
    }
    return [(name, learners[name]) for name in HYBRID_BASE_LEARNERS]


class HybridCellEstimator:
    """Hybrid ensemble that takes case tensors and joins the metadata itself.

    Parameters
    ----------
    inner : HybridEnsembleEstimator
        Hard-voting ensemble of the base learners.
    context : CellContext
        Supplies the training and test metadata.
    known_tensors : KnownTensorViews
        Map shared with the channel learners.

    Attributes
    ----------
    n_features_in_ : int
        Number of columns of the training view.
    feature_names_in_ : ndarray of shape (n_features_in_,)
        Column names of the training view.
    """

    def __init__(self, inner: Any, context: CellContext, known_tensors: Any) -> None:
        self.inner = inner
        self.context = context
        self.known_tensors = known_tensors
        self.fit_X: np.ndarray | None = None
        self.fit_view: pd.DataFrame | None = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> HybridCellEstimator:
        """Fit the ensemble on the training view of ``X``."""
        view = build_train_view(X, self.context)
        self.known_tensors.register(view, X)
        self.inner.fit(view, y)
        self.fit_X = X
        self.fit_view = view
        self.n_features_in_ = view.shape[1]
        self.feature_names_in_ = np.asarray(view.columns, dtype=object)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict hard-vote labels chunk by chunk."""
        return np.concatenate([self.inner.predict(view) for view in self.view_chunks(X)])

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Return the vote share of each class, chunk by chunk."""
        return np.vstack([self.inner.predict_proba(view) for view in self.view_chunks(X)])

    def view_chunks(self, X: np.ndarray):
        """Yield views of ``X`` in chunks of ``HYBRID_PREDICT_CHUNK_ROWS`` rows.

        The estimator gets no split label, so ``X is self.fit_X`` tells the sides apart: only the array
        object passed to ``fit`` reuses the training view, without comparing values element by element.
        Any other ``X`` must be the full test split in test metadata order.
        """
        if X is self.fit_X and self.fit_view is not None:
            for start in range(0, len(self.fit_view), HYBRID_PREDICT_CHUNK_ROWS):
                yield self.fit_view.iloc[start : start + HYBRID_PREDICT_CHUNK_ROWS]
            return
        meta_rows = load_test_meta_rows(self.context.split_dir)
        if len(X) != len(meta_rows):
            raise ValueError(f"row mismatch: cases {len(X)}, test metadata {len(meta_rows)}")
        for start in range(0, len(X), HYBRID_PREDICT_CHUNK_ROWS):
            stop = start + HYBRID_PREDICT_CHUNK_ROWS
            chunk = X[start:stop]
            view = build_view(chunk, meta_rows.iloc[start:stop])
            # map holds only the current chunk, so memory stays bounded
            self.known_tensors.clear()
            self.known_tensors.register(view, chunk)
            yield view

    def cell_extra_arrays(self, X: np.ndarray) -> dict[str, np.ndarray]:
        """Return the predictions of each base learner on ``X``.

        Keys are ``base_learner_pred_<name>``, values have shape (n_cases,). Empty if the ensemble is not fitted.
        """
        base_learners = getattr(self.inner, "base_learners_", None)
        if base_learners is None:
            logger.warning("hybrid: not fitted, no base_learner predictions")
            return {}
        per_base_learner = np.hstack([self.inner.base_learner_predictions(view) for view in self.view_chunks(X)])
        return {
            BASE_LEARNER_PRED_KEY_TEMPLATE.format(name=name): per_base_learner[index]
            for index, (name, _) in enumerate(base_learners)
        }

    def persist_cell_model(self, out_dir: str | Path) -> list[str]:
        """Dump each fitted base learner with joblib and return the file names."""
        base_learners = getattr(self.inner, "base_learners_", None)
        if base_learners is None:
            raise RuntimeError("hybrid: not fitted")
        out_dir = Path(out_dir)
        for name, estimator in base_learners:
            joblib.dump(estimator, out_dir / HYBRID_BASE_LEARNER_ARTIFACT_TEMPLATE.format(name=name))
        logger.info("Persisted %d hybrid base learner(s) to %s", len(base_learners), out_dir)
        return [HYBRID_BASE_LEARNER_ARTIFACT_TEMPLATE.format(name=name) for name, _ in base_learners]


def build_hybrid(seed: int, train_size: int, context: CellContext) -> HybridCellEstimator:
    """Build the hybrid cell estimator with a shared tensor map."""
    from models.hybrid_ensemble.estimator import HybridEnsembleEstimator
    from models.hybrid_ensemble.routing import KnownTensorViews

    known_tensors = KnownTensorViews()
    base_learners = build_hybrid_base_learners(seed, known_tensors)
    inner = HybridEnsembleEstimator(base_learners=base_learners)
    return HybridCellEstimator(inner, context, known_tensors)
