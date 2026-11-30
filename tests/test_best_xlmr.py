import json
import os
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "Assignment_3"))

from best_xlmr.features import cached_features, feature_identity, save_npz
from best_xlmr.pipeline import (
    WordSVM, fit_calibration, near_duplicate_groups, sha256, training_context_hashes,
    validate_usages, write_json,
)


def config():
    return json.loads((ROOT / "Assignment_3/best_xlmr/config.json").read_text())


def test_packaged_grouping_matches_original_components_and_ids():
    from eval_harness import near_dup_groups
    texts = ["En kvinna gick hem.", "EN kvinna gick hem!", "one two three four", "one two three four five", "unrelated"]
    np.testing.assert_array_equal(near_duplicate_groups(texts), near_dup_groups(texts))


def test_packaged_calibration_matches_recorded_recipe():
    from scripts.push_f1 import fit_thresholds
    rng = np.random.default_rng(19)
    words = np.array(["a"] * 30 + ["b"] * 30)
    labels = np.array([0] * 25 + [1] * 5 + [0, 1] * 15)
    scores = rng.uniform(0, 1, 60)
    assert fit_calibration(words, labels, scores, config()) == fit_thresholds(words, labels, scores, 0.5)


def test_cache_uses_text_and_offsets_instead_of_trusting_reused_ids(tmp_path):
    cfg = config()
    data = pd.DataFrame([{"word": "word", "sentence_id": "same-id", "text": "one word", "start": 4, "end": 8}])
    path = tmp_path / "features.npz"
    matrix = np.ones((1, 1536), dtype=np.float32)
    save_npz(path, features=matrix)
    write_json(path.with_suffix(".json"), {"identity": feature_identity(data, cfg), "features_sha256": sha256(path)})
    np.testing.assert_array_equal(cached_features(path, data, cfg), matrix)
    changed = data.copy()
    changed.loc[0, "text"] = "new word"
    assert cached_features(path, changed, cfg) is None
    changed = data.copy()
    changed.loc[0, "start"] = 3
    assert cached_features(path, changed, cfg) is None


def test_cache_does_not_depend_on_classification_labels():
    data = pd.DataFrame([{"word": "word", "sentence_id": "id", "text": "one word", "start": 4, "end": 8, "label": 0}])
    changed = data.assign(label=1)
    assert feature_identity(data, config()) == feature_identity(changed, config())


def test_checkpoint_roundtrip_and_test_label_independence(tmp_path):
    rng = np.random.default_rng(7)
    x = rng.normal(size=(40, 6)).astype(np.float32)
    words = np.array(["a"] * 20 + ["b"] * 20)
    labels = np.tile([0, 1], 20)
    train = np.r_[np.arange(14), np.arange(20, 34)]
    test = np.r_[np.arange(14, 20), np.arange(34, 40)]
    model = WordSVM(config()).fit(x[train], words[train], labels[train])
    expected = model.predict_scores(x[test], words[test])
    labels[test] = 1 - labels[test]
    other = WordSVM(config()).fit(x[train], words[train], labels[train])
    np.testing.assert_array_equal(expected, other.predict_scores(x[test], words[test]))
    path = tmp_path / "model.joblib"
    joblib.dump(model, path)
    np.testing.assert_array_equal(expected, joblib.load(path).predict_scores(x[test], words[test]))
    with pytest.raises(ValueError, match="No trained word-specific head"):
        model.predict_scores(x[:1], np.array(["new_word"]))


def test_training_overlap_detection_survives_id_renaming():
    data = pd.DataFrame([{"word": "word", "sentence_id": "old", "text": "one word", "start": 4, "end": 8}])
    assert training_context_hashes(data) == training_context_hashes(data.assign(sentence_id="new"))


def test_annotation_offsets_are_validated():
    data = pd.DataFrame([{"word": "word", "sentence_id": "id", "text": "one word", "start": 4, "end": 8}])
    assert validate_usages(data).start.iloc[0] == 4
    for start, end in [(-1, 8), (4.5, 8), (4, 9), (True, 8)]:
        changed = data.copy()
        changed["start"], changed["end"] = start, end
        with pytest.raises(ValueError, match="offsets"):
            validate_usages(changed)


def test_ablation_heads_are_train_only_and_can_be_reloaded(tmp_path):
    from best_xlmr.ablations import factory
    rng = np.random.default_rng(9)
    matrix = rng.normal(size=(40, 5)).astype(np.float32)
    words = np.array(["a"] * 20 + ["b"] * 20)
    labels = np.tile([0, 1], 20)
    fit = np.r_[np.arange(14), np.arange(20, 34)]
    test = np.r_[np.arange(14, 20), np.arange(34, 40)]
    for variant in ["no_scaling", "shared_classifier", "no_class_balance", "linear_kernel"]:
        head = factory(variant, config()).fit(matrix[fit], words[fit], labels[fit])
        expected = head.predict_scores(matrix[test], words[test])
        changed = labels.copy()
        changed[test] = 1 - changed[test]
        second = factory(variant, config()).fit(matrix[fit], words[fit], changed[fit])
        np.testing.assert_array_equal(expected, second.predict_scores(matrix[test], words[test]))
        path = tmp_path / f"{variant}.joblib"
        joblib.dump(head, path)
        np.testing.assert_array_equal(expected, joblib.load(path).predict_scores(matrix[test], words[test]))
    for variant in ["no_scaling", "shared_classifier"]:
        head = factory(variant, config()).fit(matrix[fit], words[fit], labels[fit])
        with pytest.raises(ValueError, match="unseen|No trained"):
            head.predict_scores(matrix[:1], np.array(["unseen_word"]))


def test_local_hf_hub_cache_and_runtime_resolve_reuse_workspace_snapshot(tmp_path, monkeypatch):
    from Assignment_3.src.runtime import resolve_model
    from best_xlmr.run import _ensure_local_hf_hub_cache

    cfg = config()
    revision = cfg["encoder"]["revision"]
    snap = ROOT / "data/processed/eda/embeddings/models--FacebookAI--xlm-roberta-base/snapshots" / revision
    if not snap.exists():
        pytest.skip("Local EDA XLM-R snapshot not present")

    monkeypatch.delenv("HF_HUB_CACHE", raising=False)
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path))
    _ensure_local_hf_hub_cache(cfg, model_dir=None)
    assert Path(os.environ["HF_HUB_CACHE"]).resolve() == (ROOT / "data/processed/eda/embeddings").resolve()

    resolved = resolve_model({"model_name": cfg["encoder"]["name"], "revision": revision}, allow_download=False)
    assert resolved.resolve() == snap.resolve()


def test_xlmr_feature_source_hash_and_package_manifest_hygiene():
    assert sha256(ROOT / "Assignment_3/best_xlmr/features.py") == (
        "56c998724ad329bba61ffdd56d29325ca79daa72a6d0f23af9d42a30fd89d802"
    )
    manifest = json.loads((ROOT / "Assignment_3/PACKAGE_MANIFEST.json").read_text(encoding="utf-8"))
    files = manifest["files_sha256"]
    assert files
    for rel in files:
        assert "__pycache__" not in rel
        assert not rel.endswith((".pyc", ".tmp", ".partial.npz", ".zip"))
        assert (ROOT / rel).is_file(), rel
