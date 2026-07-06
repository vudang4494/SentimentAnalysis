# 🌪️ OOD Benchmark Report: Vietnamese Sentiment Analysis

**Date & Time**: 2026-07-06 15:18:28
**Dataset**: `minhtoan/vietnamese-comment-sentiment` (Hugging Face)
**OOD Type**: Social Media Comments

## 1. Overall Status
* **Status**: ❌ FAILED
* **Total Evaluated Cases**: 150

## 2. Accuracy Metrics
* **Accuracy**: 40.67% ❌ (Requires >= 70% for OOD)
* **Correct**: 61/150
> *Lưu ý: Đối với dữ liệu Out-of-Distribution, độ chính xác thường giảm so với In-Domain data. Ngưỡng Pass được đặt ở mức 70%.*

## 3. Latency Metrics
* **Average Latency**: 30.10 ms ✅
* **Max Latency**: 46.77 ms
* **P95 Latency**: 33.79 ms ✅

## 4. Failed Cases Analysis (Sample)
| ID | Text | Expected | Predicted | Confidence |
|---|---|---|---|---|
| 0 | Bên cạnh đó các mã BCs lớn như VCB, GAS, VNM, PVD đều tăng mạnh, thậm chí tăng trần đã hỗ trợ mạnh m... | Trung tính | Tích cực | 95.18% |
| 1 | Bên cạnh đó các mã BCs lớn như VCB, GAS, VNM, PVD đều tăng mạnh, thậm chí tăng trần đã hỗ trợ mạnh m... | Trung tính | Tích cực | 95.18% |
| 2 | Bên cạnh đó các mã BCs lớn như VCB, GAS, VNM, PVD đều tăng mạnh, thậm chí tăng trần đã hỗ trợ mạnh m... | Trung tính | Tích cực | 95.18% |
| 3 | Bên cạnh đó các mã BCs lớn như VCB, GAS, VNM, PVD đều tăng mạnh, thậm chí tăng trần đã hỗ trợ mạnh m... | Trung tính | Tích cực | 97.04% |
| 5 | 1 bịch sữa tươi vinamilk (khoảng 180ml) | Tích cực | Trung tính | 95.60% |
| 9 | Chị Tiểu Thư: 20 thùng sữa vinamilk 48 hộp/thùng | Tích cực | Trung tính | 93.95% |
| 10 | Chị Tiểu Thư: 20 thùng sữa vinamilk 48 hộp/thùng | Tích cực | Trung tính | 93.95% |
| 11 | Chị Tiểu Thư: 20 thùng sữa vinamilk 48 hộp/thùng | Tích cực | Trung tính | 93.95% |
| 12 | Chị Tiểu Thư: 20 thùng sữa vinamilk 48 hộp/thùng | Tích cực | Trung tính | 93.95% |
| 13 | Khuấy thật kỹ lòng đỏ trứng với sữa tươi vinamilk 100% | Tích cực | Tiêu cực | 68.46% |
| 15 | 1 hủ yaourt vinamilk | Tích cực | Trung tính | 82.77% |
| 16 | 1 hủ yaourt vinamilk | Tích cực | Trung tính | 82.77% |
| 17 | 1 hủ yaourt vinamilk | Tích cực | Trung tính | 82.77% |
| 18 | 1 hủ yaourt vinamilk | Tích cực | Trung tính | 82.77% |
| 19 | 1 hủ yaourt vinamilk | Tích cực | Trung tính | 82.77% |
| 20 | 1 hủ yaourt vinamilk | Tích cực | Trung tính | 82.77% |
| 21 | 1 hủ yaourt vinamilk | Tích cực | Trung tính | 82.77% |
| 22 | 1 hủ yaourt vinamilk | Tích cực | Trung tính | 82.77% |
| 23 | 1 hủ yaourt vinamilk | Tích cực | Trung tính | 82.77% |
| 24 | 1 hủ yaourt vinamilk | Tích cực | Trung tính | 82.77% |
