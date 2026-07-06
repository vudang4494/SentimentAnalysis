# Ghi công & license — SentimentAnalysis

Nguồn chuẩn duy nhất về tác giả/license của model + dataset dùng trong
component này (quy ước giống voice-bench/ATTRIBUTIONS.md).

## Models

| Model | Tác giả | License | Ghi chú |
|---|---|---|---|
| [wonrax/phobert-base-vietnamese-sentiment](https://huggingface.co/wonrax/phobert-base-vietnamese-sentiment) | wonrax (fine-tune từ PhoBERT của VinAI) | **MIT** (model card) | Base model; PhoBERT gốc: [VinAI, MIT](https://github.com/VinAIResearch/PhoBERT) |
| `models/fine_tuned_lora/` (local) | tự train | — | LoRA r=8 trên grand dataset; **chưa đạt chuẩn dùng** (eval 67.3%, xem README) |

## Datasets (⚠️ license CHƯA VERIFY — phải chốt trước khi publish bất cứ gì)

| Dataset | Nguồn HF | License | Dùng cho |
|---|---|---|---|
| UIT-VSFC | [tridm/UIT-VSFC](https://huggingface.co/datasets/tridm/UIT-VSFC) | **CHƯA VERIFY** — bản gốc UIT-VSFC (Nguyen et al. 2018) cấp cho mục đích nghiên cứu, cần đối chiếu điều khoản gốc | train (grand mix) + candidate test set chuẩn |
| Vietnamese sentiment (e-commerce, 1–5 sao) | [anotherpolarbear/vietnamese-sentiment-analysis](https://huggingface.co/datasets/anotherpolarbear/vietnamese-sentiment-analysis) | **CHƯA VERIFY** (repo không ghi license) | train (grand mix) |
| Vietnamese comment sentiment | [minhtoan/vietnamese-comment-sentiment](https://huggingface.co/datasets/minhtoan/vietnamese-comment-sentiment) | **CHƯA VERIFY**; đã phát hiện nhiều nhãn sai (neutral→positive) | train (grand mix) + OOD check — nên thay |

Thư viện: transformers/peft (Apache-2.0), pyvi (Apache-2.0), streamlit
(Apache-2.0), torch (BSD-3).

## Trích dẫn

- PhoBERT: Nguyen & Nguyen, *PhoBERT: Pre-trained language models for
  Vietnamese*, Findings of EMNLP 2020.
- UIT-VSFC: Nguyen et al., *UIT-VSFC: Vietnamese Students' Feedback Corpus
  for Sentiment Analysis*, KSE 2018.
