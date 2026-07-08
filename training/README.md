# Fine-tune LoRA trên dữ liệu đã làm sạch → `lora_clean_v1`

Tái dựng adapter `models/lora_clean_v1` (PhoBERT sentiment 3 lớp) đạt **92,0%**
held-out, **91,3%** trên phần nhãn con-người (VSFC). Model đã đẩy lên HF (private):
[`vudang449/phobert-sentiment-vi-lora`](https://huggingface.co/vudang449/phobert-sentiment-vi-lora).

## Vì sao

Base `wonrax/phobert-base-vietnamese-sentiment` phân biệt pos/neg tốt nhưng **lạm
dụng nhãn "Trung tính"** (dồn negative vào đó — recall Tiêu cực chỉ 0,69). Thêm
nữa nhãn gốc tập e-commerce **suy từ số sao bị nhiễm** (3★→trung tính hỏng 84%,
5★→tích cực sai 24%). Ta làm sạch nhãn theo *nội dung text* rồi fine-tune.

## Luồng (chạy theo thứ tự)

```
sent_bench_10k.jsonl  (VSFC nhãn-người + APB nhãn-sao)
   │  ── làm sạch nhãn bằng đồng thuận 2-LLM (cần Ollama local) ──
   ├─ clean_neutral_labels.py   gemma4 duyệt lại toàn bộ nhãn "Trung tính"
   ├─ clean_apb_labels.py       gemma4 relabel APB pos/neg theo text
   ├─ adjudicate_qwen.py        qwen3.6-30B phân xử ca gemma≠star
   └─ build_gold_clean.py       → clean_eval.json (gold_clean, đã sạch)
   │  ── fine-tune ──
   ├─ split_dataset.py          stratified 80/20 → ft_train.jsonl / ft_test.jsonl
   ├─ finetune_lora.py          LoRA + class-weighted CE → models/lora_clean_v1
   └─ verify_finetune.py        kiểm rò rỉ + re-eval + confusion + McNemar
```

## Đường dẫn & môi trường

Mọi script đọc/ghi trong thư mục dữ liệu, mặc định `training/data/` (đổi bằng env
`STS_BENCH_DIR`). Adapter lưu ở `models/lora_clean_v1` (đổi bằng `STS_ADAPTER_OUT`).

```bash
cd SentimentAnalysis
export STS_BENCH_DIR=$PWD/training/data          # đặt sent_bench_10k.jsonl ở đây
# 1) làm sạch nhãn — cần Ollama chạy local với gemma4:e4b + batiai/qwen3.6-35b:iq3
.venv/bin/python training/clean_neutral_labels.py
.venv/bin/python training/clean_apb_labels.py
.venv/bin/python training/adjudicate_qwen.py
.venv/bin/python training/build_gold_clean.py
# 2) fine-tune (MPS/CPU đều chạy; PhoBERT-base nhỏ)
.venv/bin/python training/split_dataset.py
.venv/bin/python training/finetune_lora.py
.venv/bin/python training/verify_finetune.py
```

## Kết quả (held-out 1.971 câu)

| | ACC | **VSFC nhãn-người** | APB | macro-F1 |
|---|---|---|---|---|
| PhoBERT base | 81,4% | 77,3% | 83,4% | 0,650 |
| **+ LoRA (clean)** | **92,0%** | **91,3%** | 92,3% | **0,782** |

Per-class LoRA: Tiêu cực F1 0,93 · Tích cực F1 0,95 · Trung tính F1 0,47 (vẫn yếu
nhất — neutral hiếm 3,7% + mơ hồ). McNemar base vs LoRA: net **+208**, p≈3,3e-33.
Split không rò rỉ (0 trùng id, 0 trùng text).

## Dữ liệu — KHÔNG kèm trong repo

`sent_bench_10k.jsonl` chứa text **UIT-VSFC** (corpus nghiên cứu) nên **không phân
phối** ở đây. Dựng lại từ nguồn gốc:
- **UIT-VSFC** (test split, nhãn con người) — theo điều khoản gốc của nhóm UIT.
- **anotherpolarbear** (review e-commerce, MIT) trên HuggingFace.

Định dạng mỗi dòng: `{"id","text","gold","domain","source"}` với `source ∈
{vsfc_test, anotherpolarbear}`. Bước làm sạch cần **Ollama** chạy local
(`gemma4:e4b` phải gửi `"think": false`; `batiai/qwen3.6-35b:iq3`).
