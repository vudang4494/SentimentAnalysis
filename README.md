# Vietnamese Hybrid Sentiment Analysis
Dự án phân tích cảm xúc Tiếng Việt sử dụng kiến trúc Hybrid Định tuyến kép (Dual-Routing).

## 🌟 Kiến trúc Hệ thống (Hybrid Pipeline)
Hệ thống sử dụng cơ chế định tuyến thông minh để cân bằng giữa **Tốc độ** và **Trí tuệ**:
- **Tier 1 (PhoBERT LoRA Grand)**: Đảm nhận 95% lưu lượng. Tốc độ xử lý siêu tốc (~30ms/câu). Nếu mô hình tự tin (Confidence >= 95%), kết quả sẽ được chốt ngay lập tức.
- **Tier 2 (Ollama Gemma4)**: Hứng 5% các ca cực khó (Teencode, châm biếm, mỉa mai). LLM sẽ phân tích ngữ nghĩa chuyên sâu bằng thẻ `<think>` (Chain-of-Thought) để đưa ra nhãn cuối cùng.

## 📂 Cấu trúc Thư mục Chuẩn hóa (Production Ready)
```
SentimentAnalysis/
├── api/                        # Giao diện Web (Streamlit) và API
│   ├── app.py                  # Giao diện Streamlit chính
│   └── service.py              # (Optional) FastAPI service
├── core/                       # Lõi xử lý AI
│   ├── sentiment_analyzer.py   # Tier 1 (PhoBERT Classifier)
│   └── hybrid_pipeline.py      # Bộ định tuyến Hybrid (Tier 1 -> Tier 2)
├── models/                     # Trọng số Mô hình
│   └── fine_tuned_lora/        # Chứa LoRA Adapter (Kết quả từ Grand Training)
├── scripts/                    # Các kịch bản tiện ích
│   ├── evaluation/             # Mã Benchmark và kiểm duyệt mô hình
│   └── training/               # Mã cào dữ liệu và Huấn luyện (Grand Training)
├── data/                       # Chứa dữ liệu (đã được dọn dẹp)
│   ├── grand_sentiment_dataset.csv
│   └── benchmarks/
├── tests/                      # Unit tests
└── requirements.txt            # Thư viện phụ thuộc
```

## 🔗 Luồng STS end-to-end (audio → text chuẩn → cảm xúc)

Mắt xích nối STT (voice-bench) với tầng sentiment này. Code: [core/sts_pipeline.py](core/sts_pipeline.py).

```
file ghi âm ──[STT voice-bench /v1/asr :8386]──► text thô
             ──[normalize_for_sentiment]──────► text CHUẨN
             ──[Tier 1 PhoBERT | --hybrid Tier 2]──► Tiêu/Tích/Trung + score
```

**Chuẩn hóa cho sentiment KHÁC chuẩn hóa cho ASR-training:** sentiment GIỮ
hoa/thường + dấu câu + chữ số (mang tín hiệu cảm xúc: `!!!`, `?`, `5 sao`,
`KHÔNG mua lại`), chỉ dọn nhiễu vô nghĩa (NFC + whitespace lạ + ký tự điều khiển
+ nháy bao ngoài). ASR-training thì ngược lại (lowercase, bỏ dấu câu/số).

```bash
# 1) Bật STT (repo voice-bench, venv riêng):
cd ../voice-bench && venv/bin/uvicorn voicebench.service:app --port 8386

# 2a) CLI 1 phát:
.venv/bin/python scripts/run_sts_pipeline.py audio.wav          # [--hybrid] [--adapter auto] [--json]

# 2b) Hoặc bật service tầng S rồi gọi HTTP:
STS_ASR_URL=http://127.0.0.1:8386 .venv/bin/uvicorn api.service:app --port 8388
curl -X POST localhost:8388/v1/sts       -F "file=@audio.wav"                 # audio → cảm xúc
curl -X POST localhost:8388/v1/sentiment -d '{"text":"hàng đẹp lắm"}' -H 'Content-Type: application/json'
```

Kết quả trả latency tách chặng (STT giây + sentiment ms). Verify 2026-07-06:
end-to-end thật `mẹ ơi có mua đồ cho con không.` → Trung tính; STT 1.3s +
sentiment warm ~28ms.

## 🚀 Hướng dẫn Cài đặt & Khởi chạy

### 1. Khởi chạy Giao diện Web (Streamlit)
```bash
source .venv/bin/activate
streamlit run api/app.py
```

### 2. Yêu cầu Hệ thống (Cho Tier 2)
Để sử dụng được hệ thống Hybrid một cách hoàn chỉnh, bạn cần cài đặt **Ollama** ở Local và tải mô hình Gemma:
```bash
ollama run gemma4:e4b
```

**Bật Tier 2 trong service** (mặc định service chạy **Tier-1-only** cho nhanh + không phụ thuộc Ollama):
```bash
SENTIMENT_HYBRID=1 .venv/bin/uvicorn api.service:app --port 8388
# tùy chỉnh: SENTIMENT_HYBRID_THRESHOLD=0.95  SENTIMENT_LLM_MODEL=gemma4:e4b
# hoặc cả stack:  SENTIMENT_HYBRID=1 scripts/stack.sh up   (ở thư mục gốc STS)
```
Khi bật: câu conf ≥ 95% chốt ở PhoBERT (~35ms); conf < 95% đẩy sang Gemma (~600–800ms,
prompt trực tiếp — KHÔNG bắt CoT lê thê nên nhanh ~11× so bản cũ; lỗi Ollama thì
fallback về nhãn PhoBERT chứ không mù "Trung tính"). Router dùng CHUNG model PhoBERT
đã load của service, không nạp lần 2.

## 📜 License & Attribution

Code gốc trong repo này: **[MIT](LICENSE)** — © 2026 vudang4494. Ai tái sử dụng
vui lòng **giữ nguyên notice bản quyền và ghi rõ nguồn**.

MIT CHỈ áp cho code gốc. Model & dataset bên thứ ba — **PhoBERT** (wonrax),
**UIT-VSFC** (license research), **Ollama Gemma** — **giữ license riêng**, xem
[ATTRIBUTIONS.md](ATTRIBUTIONS.md); MIT ở đây KHÔNG cấp lại quyền cho chúng.

---
*Dự án đã được dọn dẹp và tối ưu hóa 100% để vận hành ổn định trong môi trường thực tế.*
