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
import tempfile
import time

from fastapi import FastAPI, File, HTTPException, UploadFile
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


def create_app(analyzer_factory=_default_analyzer_factory, asr_fn=None) -> FastAPI:
    app = FastAPI(title="STS Tier S — Vietnamese Sentiment")
    analyzer = analyzer_factory()
    # warmup 1 lần để request đầu không dính cold-start
    analyzer.predict("khởi động")
    # Pipeline end-to-end dùng CHUNG analyzer đã load (STT gọi voice-bench qua
    # STS_ASR_URL). Chỉ dùng cho /v1/sts; /v1/sentiment vẫn thuần text.
    # asr_fn inject được để test /v1/sts không cần service ASR sống.
    from core.sts_pipeline import STSPipeline, normalize_for_sentiment
    pipe = STSPipeline(analyzer=analyzer, asr_fn=asr_fn)

    @app.get("/health")
    def health():
        return {"status": "ok", "labels": analyzer.labels, "asr_url": pipe.asr_url}

    @app.post("/v1/sentiment")
    def sentiment(req: SentimentRequest):
        if not req.text or not req.text.strip():
            raise HTTPException(status_code=400, detail="text rỗng")
        # Chuẩn hóa cho sentiment (giữ dấu câu/hoa-thường/số) trước khi vào model,
        # để /v1/sentiment và /v1/sts cùng một contract text đầu vào.
        norm = normalize_for_sentiment(req.text)
        t0 = time.perf_counter()
        label, conf, scores = analyzer.predict(norm)
        return {
            "label": label,
            "confidence": round(conf, 4),
            "scores": {k: round(v, 4) for k, v in scores.items()},
            "text_normalized": norm,
            "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
        }

    @app.post("/v1/sts")
    def sts(file: UploadFile = File(...)):
        """End-to-end: audio → STT (voice-bench) → text chuẩn → sentiment.
        Upload audio; service forward tới STS_ASR_URL rồi phân tích cảm xúc."""
        data = file.file.read()
        if not data:
            raise HTTPException(status_code=400, detail="file rỗng")
        suffix = os.path.splitext(file.filename or "")[1] or ".wav"
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=True) as tmp:
            tmp.write(data)
            tmp.flush()
            try:
                return pipe.analyze_audio(tmp.name)
            except FileNotFoundError as e:
                raise HTTPException(status_code=400, detail=str(e)) from e
            except Exception as e:  # noqa: BLE001 — ASR service không tới được
                raise HTTPException(
                    status_code=502,
                    detail=f"Không gọi được STT tại {pipe.asr_url}: {e}") from e

    return app


# Instance mặc định cho uvicorn (load model thật)
app = create_app()
