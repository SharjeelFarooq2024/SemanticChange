from src.eda.embedding_analysis import build_usage_context, usage_span


def test_offsets_locate_inflected_form_and_annotated_repeated_occurrence():
    text = "kvinna " + "a" * 100 + " kvinnor " + "b" * 100
    start = text.index("kvinnor")
    row = {"text": text, "word": "kvinna", "start": start, "end": start + 7}
    assert usage_span(row) == (start, start + 7)
    context = build_usage_context(row)
    assert "kvinnor" in context
    assert "kvinna" not in context
    assert len(context) == 167


def test_invalid_offsets_fall_back_without_truncating_fractional_positions():
    for start, end in [(None, None), (-1, 3), (0, 999), (0.5, 4), (True, 5)]:
        row = {"text": "en kvinna här", "word": "kvinna", "start": start, "end": end}
        assert usage_span(row) == (3, 9)
        assert build_usage_context(row) == row["text"]
    assert usage_span({"text": "kvinnor", "word": "kvinna"}) is None
    assert build_usage_context({"text": "kvinnor", "word": "kvinna"}) == "kvinnor"


def test_offset_change_invalidates_existing_embedding_cache(tmp_path, monkeypatch):
    import pickle
    from types import SimpleNamespace
    import numpy as np
    import pandas as pd
    from src.eda import embedding_analysis as embeddings

    text = "x" * 100 + " kvinnor " + "y" * 100
    start = text.index("kvinnor")
    data = pd.DataFrame([{"word": "kvinna", "sentence_id": "id", "text": text,
                          "period_label": "1880-1883", "year": "1883", "start": start, "end": start + 7}])
    stale = data.copy()
    stale["context_used"] = [text]
    stale["embedding"] = [np.ones(2)]
    cache_path = tmp_path / "usage_embeddings.pkl"
    with cache_path.open("wb") as handle:
        pickle.dump(stale, handle)
    calls = []

    def encode(tokenizer, model, texts, device, **kwargs):
        calls.extend(texts)
        return np.zeros((len(texts), 2))

    monkeypatch.setattr(embeddings, "set_seed", lambda seed: None)
    monkeypatch.setattr(embeddings, "encode_texts", encode)
    model = SimpleNamespace(parameters=lambda: iter([SimpleNamespace(device="cpu")]))
    config = {"paths": {"embedding_cache_dir": str(tmp_path)}}
    result = embeddings.ensure_embedding_cache(data, config, tokenizer=object(), model=model)
    assert calls == [build_usage_context(data.iloc[0])]
    assert result.context_used.tolist() == calls
    np.testing.assert_array_equal(result.embedding.iloc[0], np.zeros(2))
    embeddings.ensure_embedding_cache(data, config, tokenizer=object(), model=model)
    assert len(calls) == 1
