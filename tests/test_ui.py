"""Integration and security tests for the SemEval-SV web UI and HTTP API."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from ui.data_service import ProjectDataService
from ui.server import dispatch_get, dispatch_post

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def service():
    return ProjectDataService(ROOT)


def _get_json(svc: ProjectDataService, path: str):
    status, ctype, raw = dispatch_get(svc, path)
    assert "application/json" in ctype
    return status, json.loads(raw.decode("utf-8"))


def _post_json(svc: ProjectDataService, path: str, payload: dict | bytes):
    raw_body = payload if isinstance(payload, bytes) else json.dumps(payload).encode("utf-8")
    status, ctype, raw = dispatch_post(svc, path, raw_body)
    assert "application/json" in ctype
    return status, json.loads(raw.decode("utf-8"))


def test_static_assets_and_path_traversal_protection(service):
    status, ctype, raw = dispatch_get(service, "/")
    assert status == 200
    assert "text/html" in ctype
    html_text = raw.decode("utf-8")
    assert "SemEval-SV Workbench" in html_text
    assert 'id="lang-toggle"' in html_text
    assert 'id="en-word-panel"' in html_text

    status_css, ctype_css, raw_css = dispatch_get(service, "/static/styles.css")
    assert status_css == 200
    assert "text/css" in ctype_css
    css_text = raw_css.decode("utf-8")
    assert ".tab-panel[hidden]" in css_text
    assert ".btn-lang" in css_text
    assert ".en-gloss-bar" in css_text

    status_js, ctype_js, raw_js = dispatch_get(service, "/static/app.js")
    assert status_js == 200
    assert "javascript" in ctype_js
    js_text = raw_js.decode("utf-8")
    assert "tokenizeWithOffsets" in js_text
    assert "applyLangMode" in js_text
    for word in ("dumpa", "exportera", "fru", "fröken", "förort", "herre", "kvinna", "motiv", "skär", "suga"):
        assert word in js_text

    for bad_path in ("/../README.md", "/static/../../requirements.txt", "/does-not-exist.txt"):
        status_bad, _, body = dispatch_get(service, bad_path)
        assert status_bad == 404
        assert "Asset not found" in json.loads(body.decode("utf-8"))["error"]


def test_api_overview_ablations_words_and_usages(service):
    status, health = _get_json(service, "/api/health")
    assert status == 200
    assert health["rows"] == 1983
    assert health["words"] == 10
    assert health["checkpoint_ready"] is True

    status, overview = _get_json(service, "/api/overview")
    assert status == 200
    assert overview["headline"]["official_f1_seed42"] == pytest.approx(0.7632764947919356)
    assert overview["headline"]["group_leakage"] is False
    assert len(overview["words"]) == 10
    assert len(overview["periods"]) == 10
    assert len(overview["folds"]) == 5

    status, ablations = _get_json(service, "/api/ablations")
    assert status == 200
    assert len(ablations["ablations"]) == 11
    assert len(ablations["retrieval_metrics"]) >= 3

    status, word_detail = _get_json(service, "/api/word?name=kvinna")
    assert status == 200
    assert word_detail["word"] == "kvinna"
    assert len(word_detail["timeline"]) == 10

    status_bad, err_word = _get_json(service, "/api/word?name=nonexistent")
    assert status_bad == 400
    assert "Unknown target word" in err_word["error"]

    status, usages = _get_json(service, "/api/usages?word=herre&outcome=fp&limit=5")
    assert status == 200
    assert usages["summary"]["fp"] == usages["total"]
    for item in usages["items"]:
        assert item["word"] == "herre"
        assert item["outcome"] == "fp"
        assert 0 <= item["start"] < item["end"] <= len(item["text"])

    status_missing, _ = _get_json(service, "/api/unknown")
    assert status_missing == 404


def test_api_retrieval_and_predict_validation(service):
    status, ret = _post_json(
        service,
        "/api/retrieval",
        {"word": "motiv", "system": "hybrid", "mode": "saved", "top_k": 5},
    )
    assert status == 200
    assert ret["word"] == "motiv"
    assert len(ret["hits"]) == 5

    status_bad, err = _post_json(
        service,
        "/api/predict",
        {"word": "kvinna", "text": "En kvinna.", "start": 50, "end": 56},
    )
    assert status_bad == 400
    assert "Invalid character offsets" in err["error"]

    status_malformed, _ = _post_json(service, "/api/predict", b"{not-valid-json")
    assert status_malformed == 400

    status_huge, _ = _post_json(service, "/api/predict", b"x" * 70_000)
    assert status_huge == 413


def test_api_live_xlmr_prediction_roundtrip(service):
    status, health = _get_json(service, "/api/health")
    assert status == 200
    if not health["offline_encoder_ready"]:
        pytest.skip("Local XLM-R weights unavailable offline")

    demo_row = json.loads((ROOT / "Assignment_3/best_xlmr/demo_inputs.jsonl").read_text(encoding="utf-8").splitlines()[0])
    status, pred = _post_json(
        service,
        "/api/predict",
        {
            "word": demo_row["word"],
            "text": demo_row["text"],
            "start": demo_row["start"],
            "end": demo_row["end"],
        },
    )
    assert status == 200
    assert pred["word"] == demo_row["word"]
    assert pred["prediction"] == 0
    assert 0.0 <= pred["score"] <= 1.0
    assert pred["target_subwords"] >= 1
    assert pred["training_context_overlap"] is True
