"""Test luồng STS (audio → STT → normalize → sentiment) — không cần model/service.

ASR inject qua asr_fn giả; analyzer giả trả nhãn cố định. Khóa 2 contract:
  1. normalize_for_sentiment giữ tín hiệu cảm xúc (hoa/thường, dấu câu, số)
     nhưng dọn nhiễu (NFC, whitespace lạ, ký tự điều khiển, nháy bao ngoài).
  2. analyze_audio ghép đúng 3 chặng + tách latency + xử lý text rỗng an toàn.
"""
import unicodedata

from core.sts_pipeline import STSPipeline, normalize_for_sentiment

NBSP = " "
ZWSP = "​"


class FakeAnalyzer:
    labels = ["Tiêu cực", "Tích cực", "Trung tính"]

    def __init__(self):
        self.seen = None

    def predict(self, text):
        self.seen = text  # để assert text đưa vào model đã được normalize
        return "Tích cực", 0.97, {"Tiêu cực": 0.01, "Tích cực": 0.97, "Trung tính": 0.02}


def _fake_asr(text):
    def _fn(audio_path, asr_url, timeout_s):
        return {"text": text, "engine": "fake",
                "audio": {"duration_s": 1.23}, "latency": {"infer_total_s": 0.05}}
    return _fn


# ---------- normalize ----------
def test_normalize_giu_dau_cau_va_hoa_thuong():
    t = normalize_for_sentiment("Sản phẩm RẤT tốt, 5 sao!!!")
    assert t == "Sản phẩm RẤT tốt, 5 sao!!!"  # giữ nguyên hoa, số, dấu câu


def test_normalize_nfc_va_whitespace_la():
    # chữ tổ hợp (NFD) + tab + NBSP + ZWSP -> NFC + gộp whitespace
    base = "thế sản phẩm tốt"
    nfd = unicodedata.normalize("NFD", base)
    assert nfd != base  # chắc chắn có ký tự tổ hợp để NFC phải xử lý
    raw = nfd.replace(" ", "\t" + NBSP + ZWSP, 1)  # 1 space -> tab+NBSP+ZWSP
    out = normalize_for_sentiment(raw)
    assert out == base
    for bad in ("\t", NBSP, ZWSP):
        assert bad not in out


def test_normalize_boc_nhay_bao_ngoai_va_ky_tu_dieu_khien():
    assert normalize_for_sentiment('"hàng đẹp"') == "hàng đẹp"
    assert normalize_for_sentiment("ok\x00 rồi") == "ok rồi"


def test_normalize_rong():
    assert normalize_for_sentiment("") == ""
    assert normalize_for_sentiment("   \t \n ") == ""
    assert normalize_for_sentiment(None) == ""


# ---------- orchestration ----------
def test_analyze_text_normalize_truoc_khi_vao_model():
    fa = FakeAnalyzer()
    p = STSPipeline(analyzer=fa)
    res = p.analyze_text('  "Quá TỆ, thất vọng!"  ')
    assert fa.seen == "Quá TỆ, thất vọng!"          # model nhận text đã normalize
    assert res["text"]["normalized"] == "Quá TỆ, thất vọng!"
    assert res["sentiment"]["label"] == "Tích cực"
    assert res["latency"]["sentiment_ms"] >= 0


def test_analyze_audio_voi_file_tam(tmp_path):
    fa = FakeAnalyzer()
    wav = tmp_path / "x.wav"
    wav.write_bytes(b"RIFFfake")  # asr_fn giả không đọc nội dung, chỉ cần tồn tại
    p = STSPipeline(analyzer=fa, asr_fn=_fake_asr("Sản phẩm ổn, đáng tiền."))
    res = p.analyze_audio(str(wav))
    assert res["asr"]["text_raw"] == "Sản phẩm ổn, đáng tiền."
    assert res["asr"]["engine"] == "fake"
    assert res["text"]["normalized"] == "Sản phẩm ổn, đáng tiền."
    assert res["sentiment"]["label"] == "Tích cực"
    for k in ("asr_s", "sentiment_ms", "total_s"):
        assert k in res["latency"]


def test_analyze_audio_text_rong_khong_goi_model(tmp_path):
    fa = FakeAnalyzer()
    wav = tmp_path / "empty.wav"
    wav.write_bytes(b"RIFFfake")
    p = STSPipeline(analyzer=fa, asr_fn=_fake_asr("   "))
    res = p.analyze_audio(str(wav))
    assert res["sentiment"]["label"] is None
    assert fa.seen is None  # model KHÔNG bị gọi với text rỗng


def test_transcribe_thieu_file_bao_loi():
    import pytest
    p = STSPipeline(analyzer=FakeAnalyzer(), asr_fn=_fake_asr("x"))
    with pytest.raises(FileNotFoundError):
        p.transcribe("/khong/ton/tai.wav")
