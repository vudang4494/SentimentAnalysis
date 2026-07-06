# SentimentAnalysis — Phân tích cảm xúc tiếng Việt (component của STS)

Tầng Sentiment cho pipeline STS (speech → text → **sentiment**). 3 nhãn:
**Tiêu cực / Tích cực / Trung tính** (thứ tự index 0/1/2 theo base model
`wonrax/phobert-base-vietnamese-sentiment`).

**Trạng thái: PROTOTYPE — chưa đạt chuẩn đo lường của product** (xem
"Vấn đề đã biết"). Chuẩn hóa cấu trúc xong 2026-07-06; việc tiếp theo là
đo baseline đúng chuẩn rồi mới quyết định giữ/bỏ LoRA adapter.

## Cấu trúc

- `core/sentiment_analyzer.py` — PhoBERT classifier (pyvi word-segment → tokenize
  → softmax). **Tự động** gắn LoRA adapter nếu `models/fine_tuned_lora/` tồn tại.
- `core/hybrid_pipeline.py` — router 2 tầng: PhoBERT (nhanh) → LLM khi
  confidence < 0.85. **Tier 2 LLM đang là MOCK** (sleep 1.5s + kịch bản cứng).
- `api/app.py` — demo Streamlit (không phải service HTTP production).
- `scripts/training/` — tải dataset từ HF + train LoRA; `scripts/evaluation/` —
  benchmark + verify; `scripts/demo_hybrid.py` — demo router (không phải test).
- `tests/` — pytest nhanh, không cần model (schema data + khóa contract nhãn).
- `data/` — CSV lớn gitignore (dựng lại bằng `scripts/training/download_*.py`);
  version 2 file nhỏ: `test_cases.json` (20 câu), `train_data.json`.
- `models/` — gitignore (LoRA adapter + 4 checkpoint đang nằm trên disk).

## Commands

```bash
cd SentimentAnalysis
.venv/bin/python -m pytest -q                              # tests nhanh, không model
.venv/bin/python -m streamlit run api/app.py               # demo UI
.venv/bin/python scripts/evaluation/benchmark.py           # accuracy+latency trên 20 câu
.venv/bin/python scripts/evaluation/verify_model.py        # 3 rules (xem cảnh báo dưới)
.venv/bin/python scripts/training/download_grand_dataset.py  # dựng lại data/*.csv
.venv/bin/python scripts/training/train_grand_lora.py      # train LoRA (~5-10 phút)
```

## Số hiện có (CHƯA tin được — đọc kỹ)

- LoRA adapter (checkpoint-600, 2 epochs trên grand dataset 30k): **eval
  accuracy 67.3% / F1 67.0%** trên test split nội bộ. Số này THẤP và đáng ngờ:
  chưa so với base model chưa fine-tune (rất có thể base tốt hơn → adapter
  đang làm hại), và test split có nguy cơ leakage (xem vấn đề 2).
- benchmark.py trên 20 câu tự viết: n quá nhỏ để kết luận.

## Vấn đề đã biết (input cho roadmap Sentiment — thứ tự ưu tiên)

1. **Chưa có baseline base-model**: analyzer tự gắn LoRA nếu thư mục tồn tại —
   chưa từng đo A/B base vs LoRA trên cùng test set chuẩn. Phải đo trước khi
   dùng adapter (nghi ngờ adapter kéo tụt so với base đã được fine-tune sẵn
   cho sentiment).
2. **Grand dataset có leakage + nhiễu nhãn**: cân bằng lớp bằng sample-with-
   replacement TRƯỚC khi train_test_split → cùng một câu có thể nằm cả train
   lẫn test (eval acc bị thổi phồng); nguồn minhtoan tự ghi nhận nhãn sai;
   "Trung tính" suy từ 3 sao là proxy yếu.
3. **verify_model.py hạ ngưỡng OOD xuống 30% vì data nhãn sai** — sai nguyên
   tắc product (gate FAIL = điều tra/thay data, KHÔNG nới ngưỡng). Cần bộ OOD
   sạch thay vì ngưỡng vô nghĩa.
4. **Eval set 20 câu tự viết** — cần test set chuẩn (UIT-VSFC test split chính
   thức + bộ đóng băng kiểu manifest_v1 của voice-bench).
5. **Latency báo mean** — chuẩn product là median/p90 (xem voice-bench).
6. Tier 2 LLM mock; ngưỡng 0.85 chưa calibrate; license 3 dataset HF chưa
   verify (xem ATTRIBUTIONS.md).

## Nguyên tắc kế thừa từ voice-bench (áp dụng từ giờ)

Corpus-pooled metrics; latency median/p90 (không mean); gate FAIL = điều tra,
không nới ngưỡng; eval set đóng băng có checksum; source+license ghi từng
dataset; seed + versions ghi vào kết quả run; số đo phải có run/report kèm theo.
