# Ghi công & license — SentimentAnalysis

Nguồn chuẩn duy nhất về tác giả/license của model + dataset dùng trong
component này (quy ước giống voice-bench/ATTRIBUTIONS.md).

## Models

| Model | Tác giả | License | Ghi chú |
|---|---|---|---|
| [wonrax/phobert-base-vietnamese-sentiment](https://huggingface.co/wonrax/phobert-base-vietnamese-sentiment) | wonrax (fine-tune từ PhoBERT của VinAI) | **MIT** (model card) | Base model; PhoBERT gốc: [VinAI, MIT](https://github.com/VinAIResearch/PhoBERT) |
| `models/fine_tuned_lora/` (local) | tự train | — | LoRA r=8 trên grand dataset; **chưa đạt chuẩn dùng** (eval 67.3%, xem README) |

## Datasets

| Dataset | Nguồn HF | License | Dùng cho |
|---|---|---|---|
| UIT-VSFC (official) | [uitnlp/vietnamese_students_feedback](https://huggingface.co/datasets/uitnlp/vietnamese_students_feedback) | **unknown trên HF** — bản gốc (Nguyen et al., KSE 2018) là corpus nghiên cứu; KHÔNG publish artifact dẫn xuất khi chưa chốt điều khoản | benchmark chuẩn (data/benchmarks/, 3 split official) |
| UIT-VSFC (mirror) | [tridm/UIT-VSFC](https://huggingface.co/datasets/tridm/UIT-VSFC) | như bản gốc | train (grand mix — script cũ) |
| Vietnamese sentiment (e-commerce, 1–5 sao) | [anotherpolarbear/vietnamese-sentiment-analysis](https://huggingface.co/datasets/anotherpolarbear/vietnamese-sentiment-analysis) | **MIT** (verify HF API 2026-07-06) | train (grand mix) + `ecommerce_test_v1` held-out |
| Vietnamese comment sentiment | [minhtoan/vietnamese-comment-sentiment](https://huggingface.co/datasets/minhtoan/vietnamese-comment-sentiment) | **CHƯA VERIFY**; nhiều nhãn sai (neutral→positive) — S2 sẽ bỏ nguồn này | train (grand mix — script cũ) |

Thư viện: transformers/peft (Apache-2.0), pyvi (Apache-2.0), streamlit
(Apache-2.0), torch (BSD-3).

## Trích dẫn

- PhoBERT: Nguyen & Nguyen, *PhoBERT: Pre-trained language models for
  Vietnamese*, Findings of EMNLP 2020.
- UIT-VSFC: Nguyen et al., *UIT-VSFC: Vietnamese Students' Feedback Corpus
  for Sentiment Analysis*, KSE 2018.
