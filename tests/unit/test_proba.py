from __future__ import annotations

import numpy as np

from lib import proba
from lib.proba import chunked, scores_to_proba, softmax


def hand_rolled_softmax(scores: np.ndarray) -> np.ndarray:
    scores = np.asarray(scores)
    if scores.ndim == 1:
        scores = np.stack([-scores, scores], axis=1)
    scores = scores - np.max(scores, axis=1, keepdims=True)
    exp = np.exp(scores)
    return exp / np.sum(exp, axis=1, keepdims=True)


def test_softmax_matches_reference_2d() -> None:
    logits = np.array([[1.0, 2.0, 3.0], [0.0, 0.0, 0.0], [-5.0, 10.0, 0.0]])
    np.testing.assert_allclose(softmax(logits), hand_rolled_softmax(logits))


def test_softmax_matches_reference_1d_binary() -> None:
    scores = np.array([0.0, 1.0, 2.0, -3.0])
    out = softmax(scores)
    assert out.shape == (4, 2)
    np.testing.assert_allclose(out, hand_rolled_softmax(scores))


def test_softmax_rows_sum_to_one():
    out = softmax(np.array([[1.0, 2.0, 3.0], [0.0, 0.0, 0.0]]))
    np.testing.assert_allclose(out.sum(axis=1), [1.0, 1.0])


def test_softmax_1d_becomes_two_class():
    out = softmax(np.array([0.0, 1.0, 2.0]))
    assert out.shape == (3, 2)


def test_scores_to_proba_uses_predict_proba():
    class Clf:
        def predict_proba(self, X):
            return np.full((len(X), 2), 0.5)

    out = scores_to_proba(Clf(), np.zeros((3, 4)))
    assert out.shape == (3, 2)


def test_scores_to_proba_falls_back_to_decision_function():
    class Clf:
        def decision_function(self, X):
            return np.array([[1.0, 2.0], [3.0, 0.0]])

    out = scores_to_proba(Clf(), np.zeros((2, 4)))
    np.testing.assert_allclose(out.sum(axis=1), [1.0, 1.0])


def test_scores_to_proba_none_without_methods():
    assert scores_to_proba(object(), np.zeros((1, 2))) is None


def test_chunked_is_exported_in_all():
    assert "chunked" in proba.__all__


def test_chunked_splits_large_inputs_and_passes_small_inputs():
    seen_lengths: list[int] = []

    def predict(x: np.ndarray) -> np.ndarray:
        seen_lengths.append(len(x))
        return x[:, 0] * 2

    wrapped = chunked(predict, chunk_rows=3)
    small = np.arange(4, dtype=float).reshape(2, 2)
    np.testing.assert_allclose(wrapped(small), [0.0, 4.0])
    assert seen_lengths == [2]

    seen_lengths.clear()
    large = np.arange(14, dtype=float).reshape(7, 2)
    np.testing.assert_allclose(wrapped(large), [0.0, 4.0, 8.0, 12.0, 16.0, 20.0, 24.0])
    assert seen_lengths == [3, 3, 1]
