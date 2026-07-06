# SentimentAnalysis — Tier S của pipeline STS (speech → text → sentiment)

Phân tích cảm xúc tiếng Việt 3 nhãn: **Tiêu cực / Tích cực / Trung tính**
(index 0/1/2 theo base model `wonrax/phobert-base-vietnamese-sentiment`, MIT).

**Trạng thái 2026-07-06: đã có baseline chuẩn + gates + service HTTP.**
Mặc định product = **base model** (không adapter); LoRA `grand-v2` là profile
domain VSFC (xem "Số đo chuẩn" — quyết định dual-stack như voice-bench).

## Cấu trúc

- `core/sentiment_analyzer.py` — PhoBERT classifier; param `adapter`:
  `"auto"` (gắn `models/fine_tuned_lora/` nếu có) / `"none"` / path.
- `api/service.py` — **service Tier S**: `POST /v1/sentiment {text}` →
  label+confidence+scores+latency; `/health`; 400 text rỗng, 422 thiếu field.
  Mặc định base; đổi profile: env `SENTIMENT_ADAPTER=auto|none|<path>`.
- `api/app.py` — demo Streamlit (adapter auto — hành vi cũ).
- `core/hybrid_pipeline.py` — router 2 tầng; **Tier 2 LLM vẫn là MOCK**.
- `scripts/` — `training/` (tải data + train LoRA), `evaluation/`
  (`download_benchmarks.py`, `benchmark_std.py`, `verify_sentiment.py`),
  `demo_sts_pipeline.py` (end-to-end STT→sentiment qua 2 service).
- `data/benchmarks/` — bộ test ĐÓNG BĂNG (checksums.sha256): UIT-VSFC official
  3 split + `ecommerce_test_v1` 667 câu held-out khỏi grand mix.
- `configs/gates.sentiment.yaml` — quality gates (ngưỡng từ baseline đo thật).

## Commands

```bash
cd SentimentAnalysis
.venv/bin/python -m pytest -q                             # 8 tests, không cần model
.venv/bin/uvicorn api.service:app --port 8388             # service Tier S
curl -X POST localhost:8388/v1/sentiment -H 'Content-Type: application/json' \
     -d '{"text": "sản phẩm rất tốt"}'

# Benchmark chuẩn (A/B adapter) + quality gates
.venv/bin/python scripts/evaluation/benchmark_std.py --adapter none --tag base
.venv/bin/python scripts/evaluation/benchmark_std.py --adapter auto --tag lora
.venv/bin/python scripts/evaluation/verify_sentiment.py   # exit 0/1, dùng cho CI

# End-to-end STS (cần voice-bench service :8386 + Tier S :8388 đang chạy)
.venv/bin/python scripts/demo_sts_pipeline.py audio.wav
```

## Số đo chuẩn (2026-07-06, M4 CPU — reports/benchmark_*.json)

Test set đóng băng; "clean" = bỏ row bị nhiễm vào train mix của adapter
(UIT-VSFC test bị grand mix cũ hút 2394/3166 row — benchmark tự đo nhiễm).

| Model | VSFC test full | VSFC **clean** (772) | E-commerce held-out (667) | Latency p50 |
|---|---|---|---|---|
| **base (mặc định)** | 76.3% / mF1 0.635 | 73.1% | **83.4%** (F1 Tiêu cực **0.874**) | ~30ms |
| lora grand-v2 | 94.0% / mF1 0.875 | **94.2%** | **61.2%** (F1 Tiêu cực **0.600** ❌) | ~32ms |

**Kết luận (accuracy-first):** adapter là chuyên gia hẹp — thắng áp đảo trong
domain VSFC (kể cả phần chưa từng thấy: +21 điểm) nhưng **sập nhãn Tiêu cực
ngoài domain** (bỏ sót khách chê = failure mode tệ nhất). → Default = base;
adapter = profile opt-in cho domain giáo dục/feedback ngắn. Cả hai đều yếu
nhãn Trung tính ngoài VSFC — việc của vòng train S2.

## Việc còn lại (thứ tự)

1. **S2 — data sạch để train lại**: split TRƯỚC khi oversample (grand mix cũ
   leakage), BỎ UIT-VSFC test khỏi train pool, bỏ nguồn minhtoan nhãn sai,
   thêm nguồn Trung tính thật (không phải proxy 3-sao) → mục tiêu: giữ ≥94%
   VSFC mà không sập e-commerce.
2. Tier 2 LLM thật thay mock (hoặc bỏ nếu S2 đủ tốt); calibrate ngưỡng 0.85.
3. License: UIT-VSFC bản gốc là corpus nghiên cứu — chốt điều khoản trước khi
   publish bất cứ artifact nào (xem ATTRIBUTIONS.md).

## Nguyên tắc kế thừa từ voice-bench

Corpus-pooled metrics; latency median/p90 (không mean); **gate FAIL = điều
tra, không nới ngưỡng**; test set đóng băng có checksum; đo nhiễm train/test
trước khi tin số; source+license ghi từng dataset; số đo phải kèm run/report.
