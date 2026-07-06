"""STS pipeline — mắt xích end-to-end của product: audio → STT → text chuẩn → sentiment.

Luồng chuẩn hóa (3 bước, đúng thứ tự user chốt):

    file ghi âm ──[STT voice-bench /v1/asr]──► text thô (có hoa/thường + dấu câu)
                 ──[normalize_for_sentiment]──► text CHUẨN cho sentiment
                 ──[Tier 1 PhoBERT | Tier 2 hybrid]──► nhãn Tiêu/Tích/Trung + score

QUAN TRỌNG — normalize cho SENTIMENT khác hẳn normalize cho ASR-TRAINING:
- ASR-training (voice-bench data_rules): lowercase + STRIP dấu câu + DROP chữ số
  (target khớp WER, không cần ngữ nghĩa).
- SENTIMENT: GIỮ hoa/thường + dấu câu + chữ số vì chúng MANG tín hiệu cảm xúc
  ("!!!", "?", "5 sao", "KHÔNG bao giờ mua lại"). Chỉ dọn phần nhiễu vô nghĩa:
  NFC hoá Unicode + gộp whitespace lạ (tab/NBSP/zero-width) + bỏ ký tự điều khiển
  + trim + bỏ ngoặc/nháy bao ngoài. PhoBERT tự tách từ bằng ViTokenizer bên trong,
  nên KHÔNG segment ở đây.

Thiết kế cho test được: ASR gọi qua `asr_fn` (mặc định HTTP tới voice-bench service,
inject fake khi test); analyzer/router cũng inject được — chạy unit test không cần
model hay service sống.
"""
from __future__ import annotations

import os
import re
import time
import unicodedata

# Ký tự whitespace "lạ" cần quy về space thường: tab, NBSP, các zero-width, CR.
_WEIRD_WS = ["\t", " ", "​", "‌", "‍", "﻿", "\r", "\n"]
# Nháy/ngoặc bao ngoài do ASR/LLM hay thêm — bóc nếu bao trọn câu.
_WRAP_QUOTES = ['"', "'", "“", "”", "‘", "’", "«", "»"]


def normalize_for_sentiment(text: str) -> str:
    """Dọn text ASR thành đầu vào CHUẨN cho model sentiment (giữ nguyên ngữ nghĩa
    cảm xúc: hoa/thường, dấu câu, chữ số). Xem docstring module vì sao khác
    normalize ASR-training. Trả chuỗi rỗng nếu đầu vào rỗng/không hợp lệ."""
    if not text:
        return ""
    t = unicodedata.normalize("NFC", str(text))
    for ws in _WEIRD_WS:
        t = t.replace(ws, " ")
    # Bỏ ký tự điều khiển C0/C1 còn sót (giữ ký tự in được + space)
    t = "".join(ch for ch in t if ch == " " or unicodedata.category(ch)[0] != "C")
    t = re.sub(r"\s+", " ", t).strip()
    # Bóc 1 lớp nháy/ngoặc bao trọn câu (vd '"sản phẩm tốt"' -> 'sản phẩm tốt')
    if len(t) >= 2 and t[0] in _WRAP_QUOTES and t[-1] in _WRAP_QUOTES:
        t = t[1:-1].strip()
    return t


def _http_asr_fn(audio_path: str, asr_url: str, timeout_s: float) -> dict:
    """Gọi voice-bench /v1/asr bằng multipart upload (KHÔNG gửi path server-side)."""
    import requests

    with open(audio_path, "rb") as f:
        resp = requests.post(
            f"{asr_url.rstrip('/')}/v1/asr",
            files={"file": (os.path.basename(audio_path), f, "application/octet-stream")},
            timeout=timeout_s,
        )
    resp.raise_for_status()
    return resp.json()


class STSPipeline:
    """Điều phối STT → normalize → sentiment. Các thành phần đều inject được.

    Args:
        asr_url: base URL của voice-bench service (mặc định env STS_ASR_URL hoặc
            http://127.0.0.1:8386). Chỉ dùng khi asr_fn mặc định (HTTP).
        analyzer: instance có .predict(text)->(label, conf, scores). None = lazy
            build VietnameseSentimentAnalyzer theo adapter (mặc định BASE, khớp
            service /v1/sentiment).
        router: HybridSentimentRouter (Tier1→Tier2). Nếu truyền, ưu tiên hơn analyzer.
        adapter: profile adapter cho analyzer lazy ("none"=base | "auto" | path).
        timeout_s: timeout HTTP tới ASR.
        asr_fn: hàm (audio_path, asr_url, timeout_s)->dict — inject fake khi test.
    """

    def __init__(self, asr_url: str | None = None, analyzer=None, router=None,
                 adapter: str | None = None, timeout_s: float = 120.0, asr_fn=None):
        self.asr_url = asr_url or os.environ.get("STS_ASR_URL", "http://127.0.0.1:8386")
        self.timeout_s = timeout_s
        self.asr_fn = asr_fn or _http_asr_fn
        self.router = router
        self._analyzer = analyzer
        self._adapter = adapter if adapter is not None else os.environ.get(
            "SENTIMENT_ADAPTER", "none")

    @property
    def analyzer(self):
        """Lazy-load Tier 1 để import module không kéo torch (test normalize nhanh)."""
        if self._analyzer is None and self.router is None:
            from core.sentiment_analyzer import VietnameseSentimentAnalyzer
            self._analyzer = VietnameseSentimentAnalyzer(adapter=self._adapter)
        return self._analyzer

    # ---- các bước rời (dễ test/tái dùng) ----
    def transcribe(self, audio_path: str) -> dict:
        """STT: audio → dict {text, audio, latency, engine} của voice-bench."""
        if not os.path.exists(audio_path):
            raise FileNotFoundError(audio_path)
        return self.asr_fn(audio_path, self.asr_url, self.timeout_s)

    def _run_sentiment(self, text: str) -> dict:
        """Chạy sentiment trên text ĐÃ normalize, quy về schema thống nhất."""
        if not text:
            return {"label": None, "confidence": 0.0, "scores": {},
                    "tier": None, "note": "text rỗng sau normalize — bỏ qua model"}
        if self.router is not None:
            r = self.router.predict(text)
            return {"label": r.get("label"), "confidence": r.get("confidence"),
                    "scores": r.get("scores", {}), "tier": r.get("tier"),
                    "reasoning": r.get("reasoning")}
        label, conf, scores = self.analyzer.predict(text)
        return {"label": label, "confidence": conf, "scores": scores,
                "tier": "Tier 1 (PhoBERT)"}

    def analyze_text(self, text: str) -> dict:
        """Nhánh chỉ-text (đã có sẵn text, bỏ qua STT): normalize → sentiment."""
        norm = normalize_for_sentiment(text)
        t0 = time.perf_counter()
        sent = self._run_sentiment(norm)
        sent_ms = (time.perf_counter() - t0) * 1000
        return {
            "text": {"raw": text, "normalized": norm},
            "sentiment": sent,
            "latency": {"sentiment_ms": round(sent_ms, 1)},
        }

    # ---- luồng đầy đủ ----
    def analyze_audio(self, audio_path: str) -> dict:
        """End-to-end: audio → STT → normalize → sentiment. Trả record đầy đủ,
        tách latency từng chặng để đo/điều tra (giống invariant đo của voice-bench)."""
        t_asr0 = time.perf_counter()
        asr = self.transcribe(audio_path)
        asr_s = time.perf_counter() - t_asr0
        raw_text = asr.get("text", "")
        norm = normalize_for_sentiment(raw_text)
        t_s0 = time.perf_counter()
        sent = self._run_sentiment(norm)
        sent_ms = (time.perf_counter() - t_s0) * 1000
        return {
            "audio": {"path": audio_path, **asr.get("audio", {})},
            "asr": {"text_raw": raw_text, "engine": asr.get("engine"),
                    "latency": asr.get("latency", {})},
            "text": {"normalized": norm},
            "sentiment": sent,
            "latency": {
                "asr_s": round(asr_s, 4),
                "sentiment_ms": round(sent_ms, 1),
                "total_s": round(asr_s + sent_ms / 1000, 4),
            },
        }
