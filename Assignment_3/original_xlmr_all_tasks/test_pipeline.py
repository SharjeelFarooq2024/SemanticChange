"""Regression checks for added tasks and the unchanged original classifier."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE.parent))

import original_xlmr_all_tasks.pipeline as pipeline


def toy_features():
    rng = np.random.default_rng(22)
    x = np.r_[np.tile([1., 0., 0., 0.], (10, 1)), np.tile([0., 1., 0., 0.], (10, 1))]
    return x+rng.normal(scale=0.005, size=x.shape)


def test_new_sense_clustering_separates_contexts_without_gold_sense_count():
    labels, decision = pipeline.cluster_one(toy_features(), pipeline.settings()["subtask1"])
    assert decision["clusters"] == 2
    assert len(set(labels[:10])) == len(set(labels[10:])) == 1
    assert labels[0] != labels[-1]
    assert decision["gold_labels_used"] is False


def test_clustering_ignores_labels_and_periods_and_preserves_input_order_invariance():
    frame = pd.DataFrame({"word": ["new_word"]*20, "sentence_id": [str(i) for i in range(20)],
                          "period_label": ["1880-1883"]*20})
    x = toy_features()
    first, _ = pipeline.discover(frame, x)
    changed = frame.assign(label=np.arange(20), sense_id="invented", period_label="2022-2023")
    second, _ = pipeline.discover(changed, x)
    pd.testing.assert_frame_equal(first, second)
    order = np.arange(19, -1, -1)
    reordered, _ = pipeline.discover(changed.iloc[order].reset_index(drop=True), x[order])
    pd.testing.assert_frame_equal(first.sort_values("sentence_id").reset_index(drop=True),
                                  reordered.sort_values("sentence_id").reset_index(drop=True))


def test_small_corpora_and_nonfinite_features_have_explicit_behavior():
    labels, reason = pipeline.cluster_one(np.ones((2, 4)), pipeline.settings()["subtask1"])
    assert labels.tolist() == [0, 0]
    assert "Fewer than three" in reason["reason"]
    with pytest.raises(ValueError, match="finite"):
        pipeline.cluster_one(np.array([[np.nan, 1.]]), pipeline.settings()["subtask1"])
    with pytest.raises(ValueError, match="Zero"):
        pipeline.cluster_one(np.zeros((3, 4)), pipeline.settings()["subtask1"])


def test_temporal_change_uses_adjacent_periods_and_official_js_distance():
    frame = pd.DataFrame({"word": ["a"]*6, "sentence_id": list("abcdef"),
                          "period_label": ["1880-1883"]*2+["1912-1915"]*2+["2022-2023"]*2})
    clusters = frame[["word", "sentence_id"]].assign(cluster=[0, 0, 1, 1, 1, 1])
    changes, proportions = pipeline.temporal_outputs(frame, clusters)
    assert len(changes) == 2
    assert changes.js_distance_base2.tolist() == pytest.approx([1., 0.])
    assert proportions.groupby("period_label").proportion.sum().tolist() == pytest.approx([1., 1., 1.])


def test_missing_periods_allow_sense_discovery_without_inventing_temporal_change():
    frame = pd.DataFrame({"word": ["a"], "sentence_id": ["one"]})
    changes, proportions = pipeline.temporal_outputs(frame, frame.assign(cluster=0))
    assert changes.empty and proportions.empty


def test_original_full_checkpoint_matches_its_saved_demo():
    frame = pipeline.read_inputs(pipeline.ORIGINAL / "demo_inputs.jsonl")
    source, features = pipeline.original_training_features(pipeline.ROOT / "data/raw/dev/SV")
    positions = {tuple(row): i for i,row in enumerate(source[["word", "sentence_id"]].to_numpy())}
    indices = [positions[(r.word,r.sentence_id)] for r in frame.itertuples()]
    predictions, report = pipeline.classify_original(frame, features[indices])
    expected = pd.read_json(pipeline.ORIGINAL / "results/demo_predictions.jsonl", lines=True)
    assert predictions.tolist() == expected.label.tolist()
    assert report["held_out_score_measured"] is False
    assert report["training_context_overlap_rows"] == len(frame)


def test_unsupported_words_are_rejected_before_encoding_or_creating_outputs(tmp_path):
    from types import SimpleNamespace
    from original_xlmr_all_tasks.run import predict
    source = tmp_path / "english.jsonl"
    source.write_text('{"word":"untrained_english","sentence_id":"x","text":"an example","start":3,"end":10}\n', encoding="utf-8")
    output = tmp_path / "output"
    with pytest.raises(ValueError, match="Use --tasks 1"):
        predict(SimpleNamespace(input=source, output=output, tasks=["1", "2"]))
    assert not output.exists()


def test_changed_text_with_reused_id_cannot_reuse_original_embedding(tmp_path, monkeypatch):
    source, vectors = pipeline.original_training_features(pipeline.ROOT / "data/raw/dev/SV")
    changed = source.iloc[:1].copy()
    changed.loc[0, "text"] += " Different source text."
    calls = []
    sentinel = np.full((1, 1536), 0.25, dtype=np.float32)
    monkeypatch.setattr(pipeline, "resolve_model", lambda *a, **k: tmp_path)
    def encode(frame, config, cache, **kwargs):
        calls.append(frame.text.iloc[0])
        return sentinel
    monkeypatch.setattr(pipeline, "prepare_features", encode)
    actual = pipeline.input_features(changed, tmp_path / "new.npz", pipeline.ROOT / "data/raw/dev/SV")
    assert calls == changed.text.tolist()
    np.testing.assert_array_equal(actual, sentinel)
