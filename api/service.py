"""Service HTTP cho Tier S (sentiment) — mắt xích sau STT trong pipeline STS.

Pattern giống voicebench/service.py: create_app(factory) để test inject được
analyzer giả; endpoint contract rõ ràng (400 khi text rỗng, 422 khi thiếu field).

Chạy:
  .venv/bin/uvicorn api.service:app --port 8388
Gọi (output /v1/asr của voice-bench đưa thẳng vào đây):
  curl -X POST localhost:8388/v1/sentiment -H 'Content-Type: application/json' \
       -d '{"text": "sản phẩm rất tốt"}'
"""
import os
import time

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel


class SentimentRequest(BaseModel):
    text: str


def _default_analyzer_factory():
    from core.sentiment_analyzer import VietnameseSentimentAnalyzer
    # Mặc định product = BASE model (adapter grand-v2 chuyên VSFC nhưng sập
    # e-commerce — benchmark 2026-07-06, xem README). Đổi profile qua env:
    #   SENTIMENT_ADAPTER=auto (gắn models/fine_tuned_lora) | none | <path>
    adapter = os.environ.get("SENTIMENT_ADAPTER", "none")
    return VietnameseSentimentAnalyzer(adapter=adapter)


def create_app(analyzer_factory=_default_analyzer_factory) -> FastAPI:
    app = FastAPI(title="STS Tier S — Vietnamese Sentiment")
    analyzer = analyzer_factory()
    # warmup 1 lần để request đầu không dính cold-start
    analyzer.predict("khởi động")

    @app.get("/health")
    def health():
        return {"status": "ok", "labels": analyzer.labels}

    @app.post("/v1/sentiment")
    def sentiment(req: SentimentRequest):
        if not req.text or not req.text.strip():
            raise HTTPException(status_code=400, detail="text rỗng")
        t0 = time.perf_counter()
        label, conf, scores = analyzer.predict(req.text)
        return {
            "label": label,
            "confidence": round(conf, 4),
            "scores": {k: round(v, 4) for k, v in scores.items()},
            "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
        }

    return app


# Instance mặc định cho uvicorn (load model thật)
app = create_app()
