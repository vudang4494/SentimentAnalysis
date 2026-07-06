"""Test contract /v1/sentiment với analyzer giả — nhanh, không cần model."""
from fastapi.testclient import TestClient

from api.service import create_app


class FakeAnalyzer:
    labels = ["Tiêu cực", "Tích cực", "Trung tính"]

    def predict(self, text):
        return "Tích cực", 0.97, {"Tiêu cực": 0.01, "Tích cực": 0.97, "Trung tính": 0.02}


def make_client():
    return TestClient(create_app(analyzer_factory=FakeAnalyzer))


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
