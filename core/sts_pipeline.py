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


# ── Long-form (audio dài) ────────────────────────────────────────────────────
# Tham số ĐỒNG BỘ với scripts/rules.sts_longform.yaml (verify đọc file YAML đó;
# code giữ bản sao hằng số vì component có git RIÊNG — không cross-dep sang root).
# Đổi ở đâu phải đổi cả hai; verify sẽ FAIL nếu output lệch contract.
LF_SEGMENT_TOKEN_CEILING = 240   # mỗi segment ≤ mức này (< 256 max_length của PhoBERT)
LF_ROUTE_DURATION_S = 30.0       # audio dài hơn -> long path
LF_ROUTE_MIN_SEGMENTS = 2        # >= 2 segment (có text) -> long path
LF_ROUTE_EST_TOKENS = 200        # ước lượng token > mức này -> long path
LF_MIXED_GAP = 0.15              # top-2 phân bố cách < mức này -> overall.mixed=true

# Gộp theo ĐỘ DÀI TEXT (token), KHÔNG theo timestamp: PhoWhisper fine-tune câu
# ngắn nên timestamp segment trên audio dài KHÔNG tin cậy (dồn về ~0.3s). Độ dài
# text = proxy bền vững cho "lượng nội dung" (đúng intent: câu dài nặng hơn, 1
# tiếng "ừ" ngắn không lật nhãn) mà miễn nhiễm timestamp rác. Xem MEMORY-LONG.
# Ngưỡng lọc hallucination = chuẩn whisper (OpenAI/faster-whisper mặc định).
LF_HALLUC_COMPRESSION_MAX = 2.4  # compression_ratio cao = lặp (repetition hallucination)
LF_HALLUC_LOGPROB_MIN = -1.0     # avg_logprob thấp KÈM no_speech cao = không phải speech
LF_HALLUC_NOSPEECH_MAX = 0.6

_LABELS = ("Tiêu cực", "Tích cực", "Trung tính")
_SENT_SPLIT = re.compile(r"(?<=[.!?…])\s+")


def _is_hallucination(seg: dict) -> bool:
    """Chữ ký hallucination chuẩn của whisper. compression_ratio cao = lặp;
    avg_logprob thấp KÈM no_speech cao = không phải speech (PhoWhisper hay bịa ở
    đuôi audio dài). Segment thiếu metric → GIỮ (không đủ cơ sở loại)."""
    cr, lp, ns = seg.get("compression_ratio"), seg.get("avg_logprob"), seg.get("no_speech_prob")
    if cr is not None and cr > LF_HALLUC_COMPRESSION_MAX:
        return True
    if (lp is not None and ns is not None
            and lp < LF_HALLUC_LOGPROB_MIN and ns > LF_HALLUC_NOSPEECH_MAX):
        return True
    return False


def _filter_hallucination(segs: list) -> tuple:
    """Bỏ segment mang chữ ký hallucination. Trả (segments_giữ, số_bị_loại)."""
    keep = [s for s in segs if not _is_hallucination(s)]
    return keep, len(segs) - len(keep)


def _estimate_tokens(text: str) -> int:
    """Ước lượng token PhoBERT KHÔNG cần model (chỉ để quyết định route). Tiếng
    Việt ~1.4 subword/âm tiết. KHÔNG dùng cho guarantee (đó là num_tokens thật)."""
    return int(len(text.split()) * 1.4) if text else 0


def _apportion(unit: dict, parts: list) -> list:
    """Chia [start,end] của 1 unit cho các `parts` theo TỈ LỆ số ký tự → bảo toàn
    tổng thời lượng (rule LF-AGG-1). Cắt chỉ ở ranh giới `parts` đã cho."""
    s, e = float(unit["start"]), float(unit["end"])
    span = e - s
    total_chars = sum(len(p) for p in parts) or 1
    out, acc = [], 0
    for p in parts:
        c0 = acc
        acc += len(p)
        out.append({"start": s + span * (c0 / total_chars),
                    "end": s + span * (acc / total_chars), "text": p.strip()})
    return out


def _split_unit_by_sentence(unit: dict) -> list:
    """Tách unit theo dấu câu .!?… (rule LF-BND-1 — không cắt giữa từ). Chia
    thời lượng theo tỉ lệ ký tự. Trả >=1 unit con."""
    parts = [p for p in _SENT_SPLIT.split(unit["text"]) if p.strip()]
    return _apportion(unit, parts) if len(parts) > 1 else [unit]


def _char_chunks(word: str, num_tokens_fn, ceiling: int) -> list:
    """Cắt 1 'từ' KHÔNG-khoảng-trắng theo KÝ TỰ thành mảnh ≤ ceiling token (ca
    bệnh lý hiếm: 1 token BPE-nổ > ceiling, vd chuỗi rất dài không space). Không
    mất ký tự."""
    out, cur = [], ""
    for ch in word:
        if cur and num_tokens_fn(cur + ch) > ceiling:
            out.append(cur)
            cur = ch
        else:
            cur += ch
    if cur:
        out.append(cur)
    return out or [word]


def _hard_split_tokens(unit: dict, num_tokens_fn, ceiling: int) -> tuple:
    """Fallback cuối: 1 câu vẫn > ceiling → cắt theo TỪ; nếu 1 từ đơn không-khoảng
    -trắng vẫn quá thì cắt theo KÝ TỰ. Đảm bảo MỌI mảnh ≤ ceiling (guarantee
    LF-TRUNC-1 kín, không thủng với token đơn quá dài). Trả (list unit con, hard?)."""
    words = unit["text"].split()
    if not words:
        return [unit], False
    chunks, cur = [], []
    for w in words:
        if cur and num_tokens_fn(" ".join(cur + [w])) > ceiling:
            chunks.append(" ".join(cur))
            cur = [w]
        else:
            cur.append(w)
    if cur:
        chunks.append(" ".join(cur))
    # chunk 1-từ vẫn quá ceiling → cắt ký tự (đóng lỗ hổng token đơn quá dài)
    fixed = []
    for c in chunks:
        if num_tokens_fn(c) > ceiling:
            fixed.extend(_char_chunks(c, num_tokens_fn, ceiling))
        else:
            fixed.append(c)
    if len(fixed) <= 1:
        return [unit], False
    return _apportion(unit, fixed), True


def _enforce_token_budget(units: list, num_tokens_fn, ceiling: int) -> tuple:
    """Đảm bảo mọi unit ≤ ceiling token (rule LF-TRUNC-1): tách câu trước, còn
    quá thì hard-split theo từ. num_tokens_fn=None (analyzer fake) → bỏ qua guarantee.
    Trả (units_mới, n_hard_split)."""
    if num_tokens_fn is None:
        return units, 0
    out, n_hard = [], 0
    for u in units:
        if not u["text"].strip() or num_tokens_fn(u["text"]) <= ceiling:
            out.append(u)
            continue
        for su in _split_unit_by_sentence(u):
            if num_tokens_fn(su["text"]) <= ceiling:
                out.append(su)
            else:
                pieces, hard = _hard_split_tokens(su, num_tokens_fn, ceiling)
                n_hard += 1 if hard else 0
                out.extend(pieces)
    return out, n_hard


def _units_from_asr(asr: dict, raw_text: str, duration) -> list:
    """Đơn vị chấm sentiment: ƯU TIÊN segments VAD của STT {start,end,text};
    fallback tách câu toàn transcript trải đều [0,duration] nếu engine không cấp."""
    segs = asr.get("segments")
    if segs:
        return [{"start": float(s.get("start", 0.0)), "end": float(s.get("end", 0.0)),
                 "text": s.get("text", "")} for s in segs]
    parts = [p for p in _SENT_SPLIT.split(raw_text) if p.strip()] or [raw_text]
    end = float(duration) if duration else float(len(parts))
    return _apportion({"start": 0.0, "end": end, "text": " ".join(parts)}, parts)


def _seg_weight(seg: dict) -> float:
    """Trọng số 1 segment = ĐỘ DÀI TEXT (số token PhoBERT nếu có, else số từ).
    KHÔNG dùng duration (timestamp PhoWhisper không tin cậy). ≥ 1.0."""
    nt = seg.get("n_tokens")
    if isinstance(nt, (int, float)) and nt > 0:
        return float(nt)
    return float(len((seg.get("text") or "").split())) or 1.0


def _consistent_scores(seg: dict) -> dict:
    """Vector score KHỚP nhãn CUỐI của segment. Khi Tier-2 (LLM) lật nhãn nhưng
    router giữ NGUYÊN scores PhoBERT (conf<0.95, xem hybrid_pipeline), argmax(scores)
    ≠ label → dồn mass về nhãn cuối để aggregate KHÔNG mâu thuẫn nhãn hiển thị
    per-segment (bug review #1). Tier-1: argmax(scores)==label nên trả scores gốc
    (giữ nguyên soft-vote). Không scores → one-hot theo label."""
    sc = seg.get("scores") or {}
    lab = seg.get("label")
    if not sc:
        return {l: (1.0 if l == lab else 0.0) for l in _LABELS}
    if lab is not None and max(_LABELS, key=lambda l: sc.get(l, 0.0)) != lab:
        return {l: (1.0 if l == lab else 0.0) for l in _LABELS}
    return sc


def aggregate_timeline(timeline: list, mixed_gap: float = LF_MIXED_GAP) -> dict:
    """Gộp KẾT QUẢ per-segment theo TRỌNG SỐ ĐỘ DÀI TEXT (soft-vote Σ token×score)
    — rule LF-AGG-1/2. Nhãn tổng = argmax phân bố; mixed nếu top-2 cách < mixed_gap
    (rule LF-HON-1). Distribution KHÔNG round để Σ=1 trong sai số float (LF-AGG-1).
    Đổi từ trọng-số-thời-lượng sang độ-dài-text vì timestamp PhoWhisper rác trên
    audio dài (điều tra 2026-07-08) — độ dài text bền vững, giữ đúng intent."""
    if not timeline:
        return {"overall": {"label": None, "confidence": 0.0, "mixed": False},
                "distribution": {l: 0.0 for l in _LABELS},
                "weight_basis": "text_length", "total_weight": 0.0}
    weights = [_seg_weight(seg) for seg in timeline]
    wtot = sum(weights) or 1.0
    dist = {l: 0.0 for l in _LABELS}
    for w, seg in zip(weights, timeline):
        sc = _consistent_scores(seg)   # khớp nhãn cuối (fix Tier-2 override, review #1)
        for l in _LABELS:
            dist[l] += w * float(sc.get(l, 0.0))
    dist = {l: dist[l] / wtot for l in _LABELS}
    ordered = sorted(dist.items(), key=lambda kv: kv[1], reverse=True)
    top_label, top_val = ordered[0]
    gap = top_val - ordered[1][1]
    return {"overall": {"label": top_label, "confidence": round(top_val, 4),
                        "mixed": bool(gap < mixed_gap)},
            "distribution": dist, "weight_basis": "text_length",
            "total_weight": round(wtot, 3)}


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

    # ---- routing long/short ----
    def _should_route_long(self, asr: dict, raw_text: str, duration) -> bool:
        """Vào đường LONG nếu THỎA bất kỳ điều kiện route_long_if (rules yaml):
        audio dài, ≥2 segment có text, hoặc ước lượng token vượt ngưỡng. Audio
        ngắn → giữ đường short 1-call (không đụng hành vi cũ, rule LF-COMPAT-1)."""
        if duration and float(duration) > LF_ROUTE_DURATION_S:
            return True
        segs = asr.get("segments") or []
        if len([s for s in segs if (s.get("text") or "").strip()]) >= LF_ROUTE_MIN_SEGMENTS:
            return True
        return _estimate_tokens(raw_text) > LF_ROUTE_EST_TOKENS

    def _num_tokens_fn(self):
        """Hàm đếm token thật cho guarantee LF-TRUNC-1 (None nếu analyzer không hỗ
        trợ, vd FakeAnalyzer trong test → bỏ qua guarantee)."""
        underlying = getattr(self.router, "fast_tracker", None) if self.router else None
        if underlying is None:
            underlying = self._analyzer if self._analyzer is not None else self.analyzer
        return getattr(underlying, "num_tokens", None)

    # ---- luồng đầy đủ ----
    def analyze_audio(self, audio_path: str) -> dict:
        """End-to-end: audio → STT → normalize → sentiment. Tách latency từng chặng.
        Audio dài → đường LONG (chấm theo segment + gộp timeline, xem _analyze_longform);
        audio ngắn → đường SHORT 1-call như cũ."""
        t_asr0 = time.perf_counter()
        asr = self.transcribe(audio_path)
        asr_s = time.perf_counter() - t_asr0
        raw_text = asr.get("text", "")
        norm = normalize_for_sentiment(raw_text)
        duration = (asr.get("audio") or {}).get("duration_s")
        if self._should_route_long(asr, raw_text, duration):
            return self._analyze_longform(audio_path, asr, raw_text, norm, asr_s)
        t_s0 = time.perf_counter()
        sent = self._run_sentiment(norm)
        sent_ms = (time.perf_counter() - t_s0) * 1000
        return {
            "audio": {"path": audio_path, **asr.get("audio", {})},
            "asr": {"text_raw": raw_text, "engine": asr.get("engine"),
                    "latency": asr.get("latency", {})},
            "text": {"normalized": norm},
            "mode": "short",
            "sentiment": sent,
            "latency": {
                "asr_s": round(asr_s, 4),
                "sentiment_ms": round(sent_ms, 1),
                "total_s": round(asr_s + sent_ms / 1000, 4),
            },
        }

    def _analyze_longform(self, audio_path: str, asr: dict, raw_text: str,
                          norm: str, asr_s: float) -> dict:
        """Đường LONG: segment VAD → normalize từng câu → đảm bảo ≤ ceiling token
        → chấm sentiment từng câu → gộp KẾT QUẢ theo trọng số thời lượng. KHÔNG
        gộp text rồi 1-call (tránh cắt cụt 256 token — lỗi gốc). Trả timeline +
        aggregate + sentiment top-level = overall (tương thích ngược verify_sts.py)."""
        duration = (asr.get("audio") or {}).get("duration_s")
        # 1) nguồn segment: lọc hallucination trước (chữ ký chuẩn whisper). Phân
        #    biệt "engine không cấp segments" (None → fallback tách câu toàn text)
        #    với "cấp nhưng bị lọc hết" (→ [] → timeline rỗng, trung thực).
        raw_segs = asr.get("segments")
        if raw_segs is None:
            base_units = _units_from_asr(asr, raw_text, duration)
            n_halluc = 0
        else:
            kept, n_halluc = _filter_hallucination(raw_segs)
            base_units = [{"start": float(s.get("start", 0.0)),
                           "end": float(s.get("end", 0.0)),
                           "text": s.get("text", "")} for s in kept]
        # 2) normalize + LUÔN tách câu (PhoWhisper trả segment GỘP nhiều câu, và
        #    timestamp không tin cậy → đơn vị chấm = CÂU, gộp theo độ dài text)
        units = []
        for u in base_units:
            units.extend(_split_unit_by_sentence({**u, "text": normalize_for_sentiment(u["text"])}))
        # 3) đảm bảo mỗi unit ≤ ceiling token (guarantee LF-TRUNC-1)
        num_tokens_fn = self._num_tokens_fn()
        units, n_hard = _enforce_token_budget(units, num_tokens_fn,
                                              LF_SEGMENT_TOKEN_CEILING)
        # 4) chấm sentiment từng unit non-empty
        t_s0 = time.perf_counter()
        timeline, n_empty, n_esc = [], 0, 0
        for u in units:
            if not u["text"].strip():
                n_empty += 1
                continue
            r = self._run_sentiment(u["text"])
            tier = r.get("tier")
            if tier and "Tier 2" in tier:
                n_esc += 1
            timeline.append({"start": round(float(u["start"]), 3),
                             "end": round(float(u["end"]), 3), "text": u["text"],
                             # n_tokens: gate LF-TRUNC-1 kiểm ở seam (None nếu fake)
                             "n_tokens": num_tokens_fn(u["text"]) if num_tokens_fn else None,
                             "label": r.get("label"), "confidence": r.get("confidence"),
                             "scores": r.get("scores") or {}, "tier": tier})
        sent_ms = (time.perf_counter() - t_s0) * 1000
        # 5) gộp
        agg = aggregate_timeline(timeline)
        overall = agg["overall"]
        return {
            "audio": {"path": audio_path, **asr.get("audio", {})},
            "asr": {"text_raw": raw_text, "engine": asr.get("engine"),
                    "latency": asr.get("latency", {}),
                    "n_segments": len(asr.get("segments") or [])},
            "text": {"normalized": norm},
            "mode": "longform",
            "segments_sentiment": timeline,
            "aggregate": {**agg, "counts": {
                "n_units": len(timeline), "n_escalated": n_esc,
                "n_hard_split": n_hard, "n_empty": n_empty,
                "n_hallucination_dropped": n_halluc}},
            # sentiment top-level = overall: client cũ + verify_sts.py chỉ đọc
            # sentiment.{label,confidence,scores} vẫn chạy trên clip dài.
            "sentiment": {"label": overall["label"], "confidence": overall["confidence"],
                          "scores": agg["distribution"], "tier": "aggregate (longform)",
                          "mixed": overall["mixed"]},
            "latency": {
                "asr_s": round(asr_s, 4),
                "sentiment_ms": round(sent_ms, 1),
                "total_s": round(asr_s + sent_ms / 1000, 4),
            },
        }
