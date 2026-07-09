import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from peft import PeftModel
from pyvi import ViTokenizer
import os

class VietnameseSentimentAnalyzer:
    """
    Trình phân tích cảm xúc tiếng Việt sử dụng PhoBERT.
    Mô hình mặc định: wonrax/phobert-base-vietnamese-sentiment
    """
    def __init__(self, model_name="wonrax/phobert-base-vietnamese-sentiment",
                 adapter="auto"):
        """adapter: "auto" = gắn models/fine_tuned_lora nếu tồn tại (hành vi cũ);
        None/"none" = base model thuần (để benchmark A/B); hoặc path adapter cụ thể."""
        if adapter == "auto":
            local_lora_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "../models/fine_tuned_lora"))
        elif adapter in (None, "none"):
            local_lora_path = ""
        else:
            local_lora_path = os.path.abspath(adapter)
        local_model_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "../models/fine_tuned_model"))

        # use_fast=False is recommended for PhoBERT tokenizers in transformers
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=False)

        # active_adapter = adapter THẬT SỰ được nạp (None = base thuần). Dùng cho
        # /health + gate xuyên seam: bắt trường hợp path adapter sai → âm thầm
        # rơi về base (nếu không quan sát được thì tưởng đang chạy model tốt).
        self.active_adapter = None
        if local_lora_path and os.path.exists(local_lora_path):
            print(f"Phát hiện LoRA Adapter tại {local_lora_path}. Đang tải mô hình gốc và gắn Adapter...")
            base_model = AutoModelForSequenceClassification.from_pretrained(model_name)
            self.model = PeftModel.from_pretrained(base_model, local_lora_path)
            self.tokenizer = AutoTokenizer.from_pretrained(local_lora_path, use_fast=False)
            self.active_adapter = local_lora_path
        elif os.path.exists(local_model_path):
            print(f"Phát hiện mô hình đã Fine-tune tại {local_model_path}. Đang tải...")
            self.model = AutoModelForSequenceClassification.from_pretrained(local_model_path)
            self.tokenizer = AutoTokenizer.from_pretrained(local_model_path, use_fast=False)
            self.active_adapter = local_model_path
        else:
            print(f"Đang tải mô hình mặc định {model_name} từ HuggingFace...")
            self.model = AutoModelForSequenceClassification.from_pretrained(model_name)
            
        self.model.eval()
        print("Tải mô hình hoàn tất.")
        
        # Mapping nhãn theo cấu trúc của mô hình wonrax/phobert-base-vietnamese-sentiment
        self.labels = ["Tiêu cực", "Tích cực", "Trung tính"]
        
    def num_tokens(self, text: str) -> int:
        """Đếm token NỘI DUNG PhoBERT (sau ViTokenizer), KHÔNG truncation, KHÔNG
        gồm special token [CLS]/[SEP].

        Dùng cho long-form: (a) rule LF-TRUNC-1 — mỗi segment ≤ ngưỡng để
        truncation trong predict() không cắt (predict thêm 2 special → ceiling
        240 + 2 = 242 < 256, vẫn an toàn); (b) trọng số gộp theo độ dài text —
        loại special token để +2 hằng số không over-weight segment ngắn. Trả 0
        nếu rỗng.
        """
        if not text or not text.strip():
            return 0
        segmented = ViTokenizer.tokenize(text)
        return len(self.tokenizer(segmented, truncation=False,
                                  add_special_tokens=False)["input_ids"])

    def predict(self, text: str):
        """
        Dự đoán cảm xúc của văn bản.
        
        Args:
            text (str): Văn bản tiếng Việt cần phân tích.
            
        Returns:
            tuple: (nhãn dự đoán, độ tin cậy, chi tiết điểm số của các nhãn)
        """
        if not text or not text.strip():
            return None, 0.0, {}

        # Tiền xử lý: Tách từ tiếng Việt bằng pyvi
        # PhoBERT yêu cầu văn bản đầu vào phải được tách từ (word-segmented)
        segmented_text = ViTokenizer.tokenize(text)
        
        # Tokenize văn bản
        encoded_input = self.tokenizer(
            segmented_text, 
            padding=True, 
            truncation=True, 
            max_length=256, 
            return_tensors='pt'
        )
        
        # Dự đoán bằng mô hình
        with torch.no_grad():
            outputs = self.model(**encoded_input)
            
        # Chuyển đổi logit thành xác suất (softmax)
        probs = torch.nn.functional.softmax(outputs.logits, dim=-1)[0]
        
        # Lấy nhãn có xác suất cao nhất
        pred_idx = torch.argmax(probs).item()
        predicted_label = self.labels[pred_idx]
        confidence = probs[pred_idx].item()
        
        # Điểm số chi tiết cho từng nhãn
        all_scores = {
            self.labels[0]: probs[0].item(), # Tiêu cực
            self.labels[1]: probs[1].item(), # Tích cực
            self.labels[2]: probs[2].item()  # Trung tính
        }
        
        return predicted_label, confidence, all_scores

# Test thử nếu chạy file trực tiếp
if __name__ == "__main__":
    analyzer = VietnameseSentimentAnalyzer()
    
    test_texts = [
        "Sản phẩm này rất tốt, tôi rất hài lòng!",
        "Hàng giao quá chậm, đóng gói sơ sài, sẽ không mua lại.",
        "Màu sắc bình thường, không có gì nổi bật."
    ]
    
    for t in test_texts:
        label, conf, scores = analyzer.predict(t)
        print(f"\nText: {t}")
        print(f"Dự đoán: {label} (Độ tin cậy: {conf:.2f})")
        print(f"Điểm chi tiết: {scores}")
