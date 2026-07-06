"""Test contract /v1/sentiment với analyzer giả — nhanh, không cần model."""
from fastapi.testclient import TestClient

from api.service import create_app


class FakeAnalyzer:
    labels = ["Tiêu cực", "Tích cực", "Trung tính"]

    def predict(self, text):
        return "Tích cực", 0.97, {"Tiêu cực": 0.01, "Tích cực": 0.97, "Trung tính": 0.02}


def make_client():
    return TestClient(create_app(analyzer_factory=FakeAnalyzer))


def _fake_asr_fn(audio_path, asr_url, timeout_s):
    return {"text": "hàng đẹp lắm", "engine": "fake",
            "audio": {"duration_s": 1.0}, "latency": {"infer_total_s": 0.05}}


def make_sts_client():
    return TestClient(create_app(analyzer_factory=FakeAnalyzer, asr_fn=_fake_asr_fn))


def test_health_ok():
    r = make_client().get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_sentiment_ok():
    r = make_client().post("/v1/sentiment", json={"text": "hàng đẹp lắm"})
    assert r.status_code == 200
    body = r.json()
    assert body["label"] == "Tích cực"
    assert 0 <= body["confidence"] <= 1
    assert set(body["scores"]) == set(FakeAnalyzer.labels)
    assert body["latency_ms"] >= 0


def test_sentiment_blank_400():
    r = make_client().post("/v1/sentiment", json={"text": "   "})
    assert r.status_code == 400


def test_sentiment_missing_field_422():
    r = make_client().post("/v1/sentiment", json={})
    assert r.status_code == 422


def test_sts_endpoint_ghep_audio_toi_sentiment():
    files = {"file": ("x.wav", b"RIFFfake", "application/octet-stream")}
    r = make_sts_client().post("/v1/sts", files=files)
    assert r.status_code == 200
    body = r.json()
    assert body["asr"]["text_raw"] == "hàng đẹp lắm"
    assert body["text"]["normalized"] == "hàng đẹp lắm"
    assert body["sentiment"]["label"] == "Tích cực"
    assert "total_s" in body["latency"]


def test_sts_endpoint_file_rong_400():
    files = {"file": ("x.wav", b"", "application/octet-stream")}
    r = make_sts_client().post("/v1/sts", files=files)
    assert r.status_code == 400
