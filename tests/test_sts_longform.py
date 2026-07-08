"""Test đường LONG-FORM của STS pipeline (audio dài) — engine-free (fake analyzer).

Khóa các rule trong scripts/rules.sts_longform.yaml mà không cần model/service:
  LF-AGG-1 (Σ phân bố = 1)         LF-AGG-2 (segment ngắn KHÔNG lật nhãn tổng)
  LF-TRUNC-1 (mỗi unit ≤ ceiling)  LF-COV-1  (không mất nội dung khi tách)
  LF-HON-1  (cờ mixed)             LF-COMPAT-1 (đường short giữ schema cũ)
  routing long/short theo route_long_if.
"""
from core.sts_pipeline import (
    STSPipeline, aggregate_timeline, _enforce_token_budget,
    LF_SEGMENT_TOKEN_CEILING,
)


class FakeAnalyzer:
    """Nhãn theo từ khóa; scores dồn về nhãn đoán. num_tokens = số từ (test split)."""
    labels = ["Tiêu cực", "Tích cực", "Trung tính"]

    def predict(self, text):
        t = text.lower()
        if "tệ" in t or "chán" in t:
            return "Tiêu cực", 0.9, {"Tiêu cực": 0.9, "Tích cực": 0.05, "Trung tính": 0.05}
        if "tốt" in t or "tuyệt" in t:
            return "Tích cực", 0.9, {"Tiêu cực": 0.05, "Tích cực": 0.9, "Trung tính": 0.05}
        return "Trung tính", 0.6, {"Tiêu cực": 0.2, "Tích cực": 0.2, "Trung tính": 0.6}

    def num_tokens(self, text):
        return len(text.split())


def _asr_segments(segments, duration):
    def _fn(audio_path, asr_url, timeout_s):
        return {"text": " ".join(s["text"] for s in segments), "engine": "fake",
                "segments": segments, "audio": {"duration_s": duration}, "latency": {}}
    return _fn


# ---------- routing (LF-COMPAT-1) ----------
def test_route_longform_khi_nhieu_segment(tmp_path):
    segs = [{"start": 0.0, "end": 5.0, "text": "Sản phẩm rất tệ."},
            {"start": 5.0, "end": 10.0, "text": "Giao hàng chậm chán."}]
    wav = tmp_path / "a.wav"; wav.write_bytes(b"x")
    p = STSPipeline(analyzer=FakeAnalyzer(), asr_fn=_asr_segments(segs, 10.0))
    res = p.analyze_audio(str(wav))
    assert res["mode"] == "longform"
    assert len(res["segments_sentiment"]) == 2
    assert res["sentiment"]["label"] == "Tiêu cực"          # cả 2 câu tiêu cực
    assert abs(sum(res["aggregate"]["distribution"].values()) - 1.0) < 1e-6  # LF-AGG-1
    c = res["aggregate"]["counts"]
    assert c["n_units"] == 2 and c["n_empty"] == 0


def test_route_short_khi_1_segment_ngan(tmp_path):
    segs = [{"start": 0.0, "end": 2.0, "text": "Hàng tốt."}]
    wav = tmp_path / "b.wav"; wav.write_bytes(b"x")
    p = STSPipeline(analyzer=FakeAnalyzer(), asr_fn=_asr_segments(segs, 2.0))
    res = p.analyze_audio(str(wav))
    assert res["mode"] == "short"                           # LF-COMPAT-1
    assert "segments_sentiment" not in res
    assert res["sentiment"]["label"] == "Tích cực"


def test_longform_fallback_khi_thieu_segments(tmp_path):
    """Engine không cấp segments nhưng transcript dài → route theo est_tokens,
    fallback tách câu toàn text."""
    text = ("Máy rất tốt. " * 50).strip()
    wav = tmp_path / "c.wav"; wav.write_bytes(b"x")

    def _fn(a, u, t):
        return {"text": text, "engine": "fake",
                "audio": {"duration_s": 100.0}, "latency": {}}
    p = STSPipeline(analyzer=FakeAnalyzer(), asr_fn=_fn)
    res = p.analyze_audio(str(wav))
    assert res["mode"] == "longform"
    assert res["sentiment"]["label"] == "Tích cực"
    assert len(res["segments_sentiment"]) >= 2


# ---------- aggregation TEXT-LENGTH (LF-AGG-2, LF-HON-1) ----------
def test_it_token_segment_khong_lat_nhan_tong():
    """Câu tiêu cực NHIỀU token + câu tích cực ÍT token → nhãn tổng vẫn Tiêu cực.
    (Gộp theo độ dài text, KHÔNG theo duration — timestamp PhoWhisper không tin cậy.)"""
    timeline = [
        {"n_tokens": 40, "scores": {"Tiêu cực": 0.9, "Tích cực": 0.05, "Trung tính": 0.05}},
        {"n_tokens": 2, "scores": {"Tiêu cực": 0.05, "Tích cực": 0.9, "Trung tính": 0.05}},
    ]
    agg = aggregate_timeline(timeline)
    assert agg["overall"]["label"] == "Tiêu cực"            # LF-AGG-2 (text-length)
    assert agg["weight_basis"] == "text_length"
    assert abs(sum(agg["distribution"].values()) - 1.0) < 1e-9


def test_weight_theo_token_khong_theo_duration():
    """Bằng chứng đổi cơ sở: segment dur DÀI nhưng ÍT token KHÔNG lấn segment
    dur NGẮN nhưng NHIỀU token."""
    timeline = [
        {"start": 0.0, "end": 100.0, "n_tokens": 2,   # dur khủng, text tí
         "scores": {"Tiêu cực": 0.9, "Tích cực": 0.05, "Trung tính": 0.05}},
        {"start": 100.0, "end": 100.5, "n_tokens": 50,  # dur tí, text dài
         "scores": {"Tiêu cực": 0.05, "Tích cực": 0.9, "Trung tính": 0.05}},
    ]
    agg = aggregate_timeline(timeline)
    assert agg["overall"]["label"] == "Tích cực"           # token thắng, KHÔNG phải dur


def test_mixed_flag_khi_can_bang():
    timeline = [
        {"n_tokens": 10, "scores": {"Tiêu cực": 1.0, "Tích cực": 0.0, "Trung tính": 0.0}},
        {"n_tokens": 10, "scores": {"Tiêu cực": 0.0, "Tích cực": 1.0, "Trung tính": 0.0}},
    ]
    agg = aggregate_timeline(timeline)
    assert agg["overall"]["mixed"] is True                  # 50/50 → gap 0 < 0.15
    assert abs(sum(agg["distribution"].values()) - 1.0) < 1e-9


def test_aggregate_rong():
    agg = aggregate_timeline([])
    assert agg["overall"]["label"] is None
    assert agg["overall"]["mixed"] is False


# ---------- lọc hallucination (chuẩn whisper) ----------
def test_filter_hallucination():
    from core.sts_pipeline import _filter_hallucination
    segs = [
        {"text": "câu thật", "compression_ratio": 1.2, "avg_logprob": -0.1, "no_speech_prob": 0.0},
        {"text": "lặp lặp lặp", "compression_ratio": 3.0, "avg_logprob": -0.1, "no_speech_prob": 0.0},
        {"text": "bịa đuôi", "compression_ratio": 1.5, "avg_logprob": -2.0, "no_speech_prob": 0.8},
        {"text": "thiếu metric"},   # giữ (không đủ cơ sở loại)
    ]
    kept, dropped = _filter_hallucination(segs)
    assert dropped == 2
    assert [s["text"] for s in kept] == ["câu thật", "thiếu metric"]


# ---------- reconcile Tier-2 override (fix review #1) ----------
def test_consistent_scores_tier2_override():
    """Tier-2 (LLM) lật nhãn nhưng scores vẫn PhoBERT → nhãn tổng THEO nhãn cuối,
    KHÔNG theo argmax(scores) — nếu không sẽ mâu thuẫn nhãn per-segment hiển thị."""
    timeline = [{"n_tokens": 40, "label": "Tiêu cực",
                 "scores": {"Tiêu cực": 0.30, "Tích cực": 0.55, "Trung tính": 0.15}}]
    agg = aggregate_timeline(timeline)
    assert agg["overall"]["label"] == "Tiêu cực"          # theo nhãn cuối


def test_tier1_giu_nguyen_soft_vote():
    """Tier-1 (label == argmax scores) giữ NGUYÊN soft-vote, KHÔNG one-hot hoá."""
    timeline = [{"n_tokens": 10, "label": "Tích cực",
                 "scores": {"Tiêu cực": 0.1, "Tích cực": 0.6, "Trung tính": 0.3}}]
    agg = aggregate_timeline(timeline)
    assert abs(agg["distribution"]["Trung tính"] - 0.3) < 1e-9   # scores gốc, không one-hot


# ---------- token đơn quá dài (fix review #7, LF-TRUNC-1 kín) ----------
def test_hard_split_token_don_qua_dai():
    mega = "a" * 2000                         # 1 "từ" không space, dài hơn ceiling
    per_char = len                            # giả: 1 token / ký tự (không space để tách từ)
    units, n_hard = _enforce_token_budget(
        [{"start": 0.0, "end": 5.0, "text": mega}], per_char, LF_SEGMENT_TOKEN_CEILING)
    assert all(per_char(u["text"]) <= LF_SEGMENT_TOKEN_CEILING for u in units)  # kín
    assert "".join(u["text"] for u in units) == mega     # không mất ký tự
    assert n_hard >= 1


# ---------- token budget (LF-TRUNC-1, LF-COV-1) ----------
def _ntok(s):
    return len(s.split())


def test_enforce_token_budget_tach_theo_cau_giu_noi_dung():
    text = ("câu tệ này dài. " * 70).strip()             # 280 từ > ceiling 240
    units, n_hard = _enforce_token_budget(
        [{"start": 0.0, "end": 60.0, "text": text}], _ntok, LF_SEGMENT_TOKEN_CEILING)
    assert all(_ntok(u["text"]) <= LF_SEGMENT_TOKEN_CEILING for u in units)  # LF-TRUNC-1
    assert sum(_ntok(u["text"]) for u in units) == _ntok(text)              # LF-COV-1
    assert n_hard == 0                                    # tách được theo câu


def test_hard_split_khi_1_cau_qua_dai():
    text = ("từ " * 300).strip()                          # 300 từ, KHÔNG dấu câu
    units, n_hard = _enforce_token_budget(
        [{"start": 0.0, "end": 30.0, "text": text}], _ntok, LF_SEGMENT_TOKEN_CEILING)
    assert n_hard >= 1
    assert all(_ntok(u["text"]) <= LF_SEGMENT_TOKEN_CEILING for u in units)  # LF-TRUNC-1
    assert sum(_ntok(u["text"]) for u in units) == 300                       # LF-COV-1


def test_num_tokens_none_bo_qua_guarantee():
    """Analyzer fake không có num_tokens (None) → không tách, không crash."""
    units = [{"start": 0.0, "end": 5.0, "text": "một câu bất kỳ rất dài " * 50}]
    out, n_hard = _enforce_token_budget(units, None, LF_SEGMENT_TOKEN_CEILING)
    assert out == units and n_hard == 0
