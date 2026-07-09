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
    # Mặc định product = LoRA trên DATA ĐÃ SẠCH (models/lora_clean_v1): held-out
    # 92.0%, VSFC nhãn-người 91.3%, macroF1 0.782 — KHÔNG sập e-commerce (khác
    # adapter grand-v2 cũ đã loại). Chữa base lạm dụng "Trung tính" (neutral
    # P 0.15→0.44, recall Tiêu cực 0.69→0.93). Đổi profile qua env SENTIMENT_ADAPTER:
    #   none = base wonrax thuần (rollback / A-B) | auto = models/fine_tuned_lora
    #   | <path> = adapter khác.
    _repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    default_adapter = os.path.join(_repo, "models", "lora_clean_v1")
    adapter = os.environ.get("SENTIMENT_ADAPTER") or default_adapter
    return VietnameseSentimentAnalyzer(adapter=adapter)


def create_app(analyzer_factory=_default_analyzer_factory, asr_fn=None) -> FastAPI:
    app = FastAPI(title="STS Tier S — Vietnamese Sentiment")
    analyzer = analyzer_factory()
    # warmup 1 lần để request đầu không dính cold-start
    analyzer.predict("khởi động")

    # Tier 2 opt-in: SENTIMENT_HYBRID bật → nối HybridRouter (conf < threshold thì
    # đẩy sang Ollama gemma4:e4b), DÙNG CHUNG analyzer đã warm (KHÔNG nạp model lần
    # 2). Mặc định TẮT = Tier-1-only: nhanh nhất + không phụ thuộc Ollama. Cấu hình:
    #   SENTIMENT_HYBRID=1  SENTIMENT_HYBRID_THRESHOLD=0.95  SENTIMENT_LLM_MODEL=gemma4:e4b
    router = None
    if os.environ.get("SENTIMENT_HYBRID", "").lower() in ("1", "true", "auto", "on"):
        from core.hybrid_pipeline import HybridSentimentRouter
        router = HybridSentimentRouter(
            confidence_threshold=float(os.environ.get("SENTIMENT_HYBRID_THRESHOLD", "0.95")),
            llm_model_name=os.environ.get("SENTIMENT_LLM_MODEL", "gemma4:e4b"),
            analyzer=analyzer,  # tái dùng Tier 1 đã load
        )
        router.warm_llm()  # nạp trước gemma để Tier 2 đầu không dính cold-load

    # Pipeline end-to-end dùng CHUNG analyzer/router (STT gọi voice-bench qua
    # STS_ASR_URL). asr_fn inject được để test /v1/sts không cần service ASR sống.
    from core.sts_pipeline import STSPipeline, normalize_for_sentiment
    pipe = STSPipeline(analyzer=analyzer, router=router, asr_fn=asr_fn)

    @app.get("/health")
    def health():
        # adapter = model THẬT đang chạy (None = base thuần). Cho phép gate xuyên
        # seam khẳng định product serve đúng model đã promote, không âm thầm rơi base.
        _ad = getattr(analyzer, "active_adapter", None)
        return {"status": "ok", "labels": analyzer.labels, "asr_url": pipe.asr_url,
                "adapter": os.path.basename(_ad) if _ad else None,
                "hybrid": router is not None,
                "threshold": router.threshold if router else None}

    @app.post("/v1/sentiment")
    def sentiment(req: SentimentRequest):
        if not req.text or not req.text.strip():
            raise HTTPException(status_code=400, detail="text rỗng")
        # Chuẩn hóa cho sentiment (giữ dấu câu/hoa-thường/số) trước khi vào model,
        # để /v1/sentiment và /v1/sts cùng một contract text đầu vào.
        norm = normalize_for_sentiment(req.text)
        t0 = time.perf_counter()
        # Có router (hybrid) thì định tuyến Tier1→Tier2; không thì Tier 1 thuần.
        if router is not None:
            r = router.predict(norm)
            conf = r.get("confidence")
            return {
                "label": r["label"],
                "confidence": round(conf, 4) if conf is not None else None,
                "scores": {k: round(v, 4) for k, v in (r.get("scores") or {}).items()},
                "text_normalized": norm,
                "tier": r.get("tier"),
                "reasoning": r.get("reasoning"),
                "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
            }
        label, conf, scores = analyzer.predict(norm)
        return {
            "label": label,
            "confidence": round(conf, 4),
            "scores": {k: round(v, 4) for k, v in scores.items()},
            "text_normalized": norm,
            "tier": "Tier 1 (PhoBERT)",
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
