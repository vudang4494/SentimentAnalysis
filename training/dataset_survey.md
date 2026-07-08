# Khảo sát dataset Sentiment tiếng Việt trên HuggingFace (2026-07-08)

> Mục tiêu: tìm data **neutral (Trung tính)** sạch để kéo F1 neutral 0.47, và
> (bonus) **audio có nhãn cảm xúc** để mở khóa phần accuracy của `scripts/verify_sts.py`.
> Phương pháp: Hub search API + Dataset Viewer (`/splits`, `/statistics`, `/filter`).
> Quét ~111 dataset (filter `language:vi` + `text-classification` + 12 từ khoá),
> lọc còn ~24 bộ thực sự về sentiment/emotion, profile license + phân bố nhãn.

## ✅ DÙNG ĐƯỢC (license sạch) — xếp theo giá trị

| Dataset | License | Rows VN | Neutral | Domain | Audio | Ghi chú |
|---|---|---|---|---|---|---|
| **leduckhai/Sentiment-Reasoning** | **MIT** | 7.794 (train 5.612 + test 2.182) | **~3.757 (48%)** | speech y tế/hội thoại | **✓ AUDIO** | Có `audio`+`label`(3 lớp)+`human_justification` (VI). **Mở khóa audio-accuracy gate** + neutral hội thoại thật. *Domain y tế* — lệch review. |
| **clapAI/MultiLingualSentiment** (lọc `language='vi'`) | **Apache-2.0** | 101.655 | **5.560** | review (nhà hàng/amazon…) | text | + **50.798 pos / 45.297 neg** = kho sentiment lớn nhất. **Domain review khớp product.** ⚠ neutral VN chỉ 5,5% (26% tổng là do ngôn ngữ khác, KHÔNG phải VI). |
| **phong02468/…newspaper_titles_sentimental_labeled** | **MIT** | 4.366 | **1.354 (31%)** | tiêu đề báo/factual | text | Neutral factual sạch (đúng ca gate bắt). **Bỏ POS/NEG** (polarity tin lệch: "giá vàng tăng"=NEG). |
| anotherpolarbear/vietnamese-sentiment-analysis | MIT | 7.786 | (chưa rõ) | review ecom | text | **ĐÃ dùng trong product** (APB). MIT. |

**Tổng neutral sạch gom được ≈ 10.671** (3.757 + 5.560 + 1.354) trên **3 domain**
(speech y tế · review · tiêu đề báo) — đa dạng domain tốt cho neutral robust.

## ⚠ CẦN TOKEN / KIỂM TAY (lead, chưa xác nhận)

| Dataset | License | Vì sao chưa dùng |
|---|---|---|
| aisingapore/NLU-Sentiment-Analysis | cc-by-sa-4.0 | Gated (không viewer). SEA-Lion, có thể có VI 3-lớp. Cần HF token soi. |
| Multilingual-NLP/M-ABSA | apache-2.0 | ABSA aspect-level (n=184k) — cần map aspect→câu; có subset VI? |
| vanhai123/vietnamese-social-comments | **cc-by-NC-4.0** | Gated + **NC** (nếu product thương mại hóa thì vướng license). |
| thnhan3/vietnamese-students-feedback-synthetic | MIT | VSFC-synthetic (MIT nên redistribute được) nhưng cột nhãn chưa rõ — cần soi. |

## ❌ LOẠI (kèm lý do)

| Dataset | Lý do loại |
|---|---|
| minhtoan / Tuquoc / diendo18 ×2 · vietnamese-comment-sentiment | **CÙNG 1 bộ** 13.132 (Trung lập 53%). **KHÔNG license + scrape Facebook (PII: Author/URL) + trùng lặp + nhãn do tool brand-monitoring** (không phải gold). Đúng loại nhiễu product đã tránh. |
| 5CD-AI/Vietnamese-amazon_polarity-gg-translated | 3,6M nhưng **nhị phân pos/neg (không neutral) + NONE license**. |
| tridm/UIT-VSMEC · viethq1906/…Relabelled | 7-lớp *emotion* / VSMEC-derived (UIT nghiên cứu) + NONE license. |
| uitnlp/vigoemotions | Emotion taxonomy, gated. |
| viethq1906/…with-emoticon | neutral 52% (911) tốt **nhưng NONE license**. |
| nlplabtdtu/sentiment-analysis-UIT | Aspect khách sạn, UIT-derived, NONE. |
| iaiuet/banking_sentiment_vietnamese | Cột nhãn hỏng (cờ nhị phân x/nan), NONE. |
| pqthinh232/restaurant-review · sepidmnorozy/Vietnamese_sentiment | **Nhị phân, không neutral**. |
| minhleduc/…v1 | 7-lớp emotion (sai taxonomy). |
| PhatNguyen41/social-media | n=**3**, text tiếng Anh — rác. |
| another-symato/VMTEB-…students_feedback · *mọi bộ VSFC-derived* | **Luật product: KHÔNG redistribute UIT-VSFC.** |

## Cách tái tạo (Dataset Viewer API)

```bash
B=https://datasets-server.huggingface.co
# phân bố nhãn 1 bộ:
curl -s "$B/statistics?dataset=<id>&config=default&split=train"
# lọc subset ngôn ngữ + đếm theo nhãn (chú ý: cột trong "", giá trị trong ''):
curl -s "$B/filter?dataset=clapAI/MultiLingualSentiment&config=default&split=train&where=%22language%22%20%3D%20%27vi%27%20AND%20%22label%22%20%3D%20%27neutral%27&length=1"  # -> num_rows_total
```

## Bước tiếp (KHÔNG dump thẳng vào train)

1. **Kéo neutral từ 3 nguồn sạch** → chuẩn schema `{id,text,gold,domain,source}`.
2. **Chạy qua pipeline làm sạch có sẵn** (`training/clean_neutral_labels.py` — gemma4
   đồng thuận 2-LLM) trước khi nhập train — vì nhãn nguồn vẫn có nhiễu.
3. **leduckhai audio** → điền `gold_sentiment` vào `scripts/sts_seam_eval.jsonl`
   (hoặc manifest mới) để bật phần **accuracy** của `verify_sts.py` (đang N/A).
4. Đo lại: held-out sentiment + `verify_sts.py`. Nhận CHỈ KHI neutral F1 tăng và
   không sập pos/neg (giống kỷ luật lora_clean_v1).
