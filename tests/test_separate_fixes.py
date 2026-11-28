import numpy as np
import pandas as pd
import pytest

from eval_harness import apply_calibrated_thresholds, best_threshold
from scripts.evaluate_separate_fixes import (
    SHRINKAGES,
    calibration_options,
    check_isolation,
    component_predictions,
)
from scripts.prepare_fix_features import save_npz_streaming


def test_shared_threshold_search_preserves_existing_calibration():
    rng = np.random.default_rng(9)
    train = pd.DataFrame({"word": ["rare"] * 30 + ["balanced"] * 30,
                          "label": [0] * 27 + [1] * 3 + [0, 1] * 15})
    probs = rng.uniform(0.05, 0.95, len(train))
    options = calibration_options(train, probs)
    for shrinkage in SHRINKAGES:
        expected = best_threshold(train.label, probs, train.word, shrinkage=shrinkage)
        actual = options[shrinkage][1]
        assert actual["per_word"] == expected["per_word"]
        np.testing.assert_array_equal(apply_calibrated_thresholds(train.word, probs, actual),
                                      apply_calibrated_thresholds(train.word, probs, expected))


def test_outer_labels_do_not_change_component_training_or_probabilities(tmp_path):
    rng = np.random.default_rng(11)
    data = pd.DataFrame({"word": ["word"] * 60, "label": [0, 1] * 30,
                         "near_dup": np.arange(60)})
    features = {"docs": rng.normal(size=(60, 4))}
    train_indices, test_indices = np.arange(48), np.arange(48, 60)
    before = component_predictions("docs_base", data, train_indices, test_indices, 0,
                                   features, tmp_path / "before", {"case": "test"})
    changed = data.copy()
    changed.loc[test_indices, "label"] = 1 - changed.loc[test_indices, "label"]
    after = component_predictions("docs_base", changed, train_indices, test_indices, 0,
                                  features, tmp_path / "after", {"case": "test"})
    for original_probs, changed_probs in zip(before, after):
        np.testing.assert_array_equal(original_probs, changed_probs)
    with pytest.raises(AssertionError, match="Near-duplicate"):
        check_isolation(data.iloc[:10], data.iloc[9:20])


def test_streamed_feature_checkpoints_round_trip_numeric_and_unicode_arrays(tmp_path):
    arrays = {"matrix": np.arange(100000, dtype=np.float32).reshape(1000, 100),
              "identifiers": np.array(["fröken", "skär"]), "identity": np.array("a configuration")}
    path = tmp_path / "features.npz"
    save_npz_streaming(path, **arrays)
    with np.load(path) as loaded:
        for key, array in arrays.items():
            np.testing.assert_array_equal(loaded[key], array)
