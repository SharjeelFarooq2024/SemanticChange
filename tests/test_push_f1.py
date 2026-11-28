import numpy as np
from sklearn.metrics import f1_score

from scripts.push_f1 import binary_macro, fit_thresholds, predict_thresholds, sample_weights


def test_fast_metric_matches_sklearn_including_single_class_cases():
    rng = np.random.default_rng(4)
    for y in [rng.integers(0, 2, 37), np.zeros(37, dtype=int), np.ones(37, dtype=int)]:
        predictions = np.c_[rng.integers(0, 2, (37, 8)), np.zeros(37), np.ones(37)]
        expected = [f1_score(y, predictions[:, j], average="macro", zero_division=0) for j in range(predictions.shape[1])]
        np.testing.assert_allclose(binary_macro(y, predictions), expected, atol=1e-15)


def test_exact_score_boundary_calibration_and_constant_score_fallback():
    words = np.array(["a"] * 4 + ["b"] * 4)
    y = np.array([0, 0, 1, 1, 0, 1, 0, 1])
    probs = np.array([0.10, 0.101, 0.102, 0.103, 0.2, 0.8, 0.3, 0.7])
    cal = fit_thresholds(words, y, probs, 0.0)
    np.testing.assert_array_equal(predict_thresholds(words, probs, cal), y)
    constant = fit_thresholds(words, y, np.full(8, 0.5), 0.0)
    assert set(constant["per_word"].values()) == {constant["global_threshold"]}
    global_only = fit_thresholds(words, y, probs, 1.0)
    assert set(global_only["per_word"].values()) == {global_only["global_threshold"]}


def test_word_class_weights_equalize_cells_before_clipping():
    words = np.array(["a"] * 8 + ["b"] * 4)
    y = np.array([0] * 6 + [1] * 2 + [0, 0, 1, 1])
    weights = sample_weights(words, y)
    totals = [weights[(words == word) & (y == label)].sum() for word in ["a", "b"] for label in [0, 1]]
    np.testing.assert_allclose(totals, np.full(4, 3.0))


