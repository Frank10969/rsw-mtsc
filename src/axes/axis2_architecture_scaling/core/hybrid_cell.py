from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

import joblib
import numpy as np
import pandas as pd
from sklearn.utils.class_weight import compute_sample_weight

from axes.axis2_architecture_scaling.core.tabpfn_cell import load_test_meta_rows, load_train_meta_rows
from lib.columns import CHANNEL_COLUMNS, TARGET_COLUMN, metadata_exclusions
from lib.logging_setup import get_logger

if TYPE_CHECKING:
    from axes.axis2_architecture_scaling.core.cell_context import CellContext

logger = get_logger(__name__)

HYBRID_BASE_LEARNER_ARTIFACT_TEMPLATE = "hybrid_base_learner_{name}.joblib"
HYBRID_VOTING_CONFIG_FILE = "hybrid_voting_config.json"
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
    return pd.DataFrame({name: list(X[:, i, :]) for i, name in enumerate(channel_columns)})


def build_view(X: np.ndarray, meta_rows: pd.DataFrame) -> pd.DataFrame:
    if len(meta_rows) != len(X):
        raise ValueError(f"row mismatch: cases {len(X)}, metadata {len(meta_rows)}")
    channels = channels_to_dataframe(X)
    return pd.concat([channels, meta_rows.reset_index(drop=True)], axis=1)


def build_train_view(X: np.ndarray, context: CellContext) -> pd.DataFrame:
    meta_rows = load_train_meta_rows(context.split_dir, context.local_indices)
    return build_view(X, meta_rows)


class BalancedSampleWeightEstimator:
    def __init__(self, inner: Any) -> None:
        self.inner = inner

    def fit(self, X: np.ndarray, y: np.ndarray) -> BalancedSampleWeightEstimator:
        self.inner.fit(X, y, sample_weight=compute_sample_weight("balanced", y))
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.inner.predict(X)


def build_hybrid_base_learners(seed: int, known_tensors: Any = None) -> list[tuple[str, Any]]:
    from models.hybrid_ensemble.routing import ChannelViewEstimator, MetadataViewEstimator
    from models.hydra.estimator import HydraEstimator
    from models.quant.estimator import QuantEstimator
    from models.quant.pasting import DEFAULT_PASTING_BATCH_ROWS
    from models.xgboost_meta.estimator import XGBoostMetaEstimator

    return [
        (
            "hydra",
            ChannelViewEstimator(
                HydraEstimator(random_state=seed, class_weight="balanced"),
                channel_columns=CHANNEL_COLUMNS,
                known_tensors=known_tensors,
            ),
        ),
        (
            "quant",
            ChannelViewEstimator(
                QuantEstimator(
                    random_state=seed,
                    use_gpu=True,
                    class_weight="balanced",
                    pasting_batch_rows=DEFAULT_PASTING_BATCH_ROWS,
                ),
                channel_columns=CHANNEL_COLUMNS,
                known_tensors=known_tensors,
            ),
        ),
        (
            "xgboost_meta",
            MetadataViewEstimator(
                BalancedSampleWeightEstimator(
                    XGBoostMetaEstimator(random_state=seed, xgb_params=XGB_META_TUNED_PARAMS)
                ),
                target_column=TARGET_COLUMN,
                channel_columns=CHANNEL_COLUMNS,
                config=metadata_exclusions(axis2=True),
                native_category_columns=NATIVE_CATEGORY_COLUMNS,
            ),
        ),
    ]


class HybridCellEstimator:
    def __init__(self, inner: Any, context: CellContext, known_tensors: Any = None) -> None:
        from models.hybrid_ensemble.routing import KnownTensorViews

        self.inner = inner
        self.context = context
        self.known_tensors = KnownTensorViews() if known_tensors is None else known_tensors
        self.fit_X: np.ndarray | None = None
        self.fit_view: pd.DataFrame | None = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> HybridCellEstimator:
        view = build_train_view(X, self.context)
        self.known_tensors.register(view, X)
        self.inner.fit(view, y)
        self.fit_X = X
        self.fit_view = view
        self.n_features_in_ = view.shape[1]
        self.feature_names_in_ = np.asarray(view.columns, dtype=object)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.concatenate([self.inner.predict(view) for view in self.view_chunks(X)])

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return np.vstack([self.inner.predict_proba(view) for view in self.view_chunks(X)])

    def view_chunks(self, X: np.ndarray, meta_rows: pd.DataFrame | None = None):
        if meta_rows is None and X is self.fit_X and self.fit_view is not None:
            for start in range(0, len(self.fit_view), HYBRID_PREDICT_CHUNK_ROWS):
                yield self.fit_view.iloc[start : start + HYBRID_PREDICT_CHUNK_ROWS]
            return
        meta_rows = load_test_meta_rows(self.context.split_dir) if meta_rows is None else meta_rows
        if len(X) != len(meta_rows):
            raise ValueError(f"row mismatch: cases {len(X)}, test metadata {len(meta_rows)}")
        for start in range(0, len(X), HYBRID_PREDICT_CHUNK_ROWS):
            stop = start + HYBRID_PREDICT_CHUNK_ROWS
            chunk = X[start:stop]
            view = build_view(chunk, meta_rows.iloc[start:stop])
            self.known_tensors.clear()
            self.known_tensors.register(view, chunk)
            yield view

    def predict_proba_val(self, X_val: np.ndarray, val_local_indices: np.ndarray) -> np.ndarray:
        meta_rows = load_train_meta_rows(self.context.split_dir, val_local_indices)
        return np.vstack([self.inner.predict_proba(view) for view in self.view_chunks(X_val, meta_rows)])

    def cell_extra_arrays(self, X: np.ndarray) -> dict[str, np.ndarray]:
        base_learners = getattr(self.inner, "base_learners_", None)
        if base_learners is None:
            logger.warning("hybrid: not fitted, no base_learner predictions")
            return {}
        per_base_learner = np.hstack([self.inner.base_learner_predictions(view) for view in self.view_chunks(X)])
        return {f"base_learner_pred_{name}": per_base_learner[index] for index, (name, _) in enumerate(base_learners)}

    def persist_cell_model(self, out_dir: str | Path) -> list[str]:
        base_learners = getattr(self.inner, "base_learners_", None)
        if base_learners is None:
            raise RuntimeError("hybrid: not fitted")
        out_dir = Path(out_dir)
        for name, estimator in base_learners:
            joblib.dump(estimator, out_dir / HYBRID_BASE_LEARNER_ARTIFACT_TEMPLATE.format(name=name))
        voting_config = {
            "base_learner_names": [name for name, _ in base_learners],
            "base_learner_artifacts": [
                HYBRID_BASE_LEARNER_ARTIFACT_TEMPLATE.format(name=name) for name, _ in base_learners
            ],
            "tie_break_name": self.inner.tie_break_name,
            "tie_break_index": self.inner.tie_break_index_,
        }
        config_path = out_dir / HYBRID_VOTING_CONFIG_FILE
        config_path.write_text(json.dumps(voting_config, indent=2), encoding="utf-8")
        logger.info("Persisted %d hybrid base learner(s) + voting config to %s", len(base_learners), out_dir)
        return [*voting_config["base_learner_artifacts"], HYBRID_VOTING_CONFIG_FILE]


def build_hybrid(seed: int, train_size: int, context: CellContext) -> HybridCellEstimator:
    from models.hybrid_ensemble.estimator import HybridEnsembleEstimator
    from models.hybrid_ensemble.routing import KnownTensorViews

    known_tensors = KnownTensorViews()
    base_learners = build_hybrid_base_learners(seed, known_tensors)
    inner = HybridEnsembleEstimator(base_learners=base_learners)
    return HybridCellEstimator(inner, context, known_tensors)
