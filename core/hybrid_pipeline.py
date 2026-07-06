import time
import re
import requests
import json
from core.sentiment_analyzer import VietnameseSentimentAnalyzer

class HybridSentimentRouter:
    def __init__(self, confidence_threshold=0.95, llm_model_name="gemma4:e4b"):
        self.threshold = confidence_threshold
        self.default_llm_model = llm_model_name
        print("Khởi tạo Tier 1: PhoBERT Classifier (Fast Track)...")
        self.fast_tracker = VietnameseSentimentAnalyzer()
        print(f"Hybrid Router đã sẵn sàng. Ngưỡng (Threshold): {self.threshold:.0%} | LLM Default: {self.default_llm_model}")

    def predict(self, text: str):
        """
        Định tuyến văn bản qua Tier 1. Nếu không đủ tin cậy, đẩy sang Tier 2 (LLM).
        """
        # Bước 1: Gọi Tier 1
        start_time = time.perf_counter()
        label, conf, scores = self.fast_tracker.predict(text)
        tier1_time = (time.perf_counter() - start_time) * 1000  # ms
        
        # Quyết định định tuyến
        if conf >= self.threshold:
            return {
                "text": text,
                "label": label,
                "confidence": conf,
                "tier": "Tier 1 (PhoBERT)",
                "latency_ms": tier1_time,
                "reasoning": "Confidence cao. Xử lý siêu tốc."
            }
        else:
            # Bước 2: Gọi Tier 2 (Fall-back LLM Ollama)
            llm_start = time.perf_counter()
            llm_result = self._call_llm(text, scores)
            llm_time = (time.perf_counter() - llm_start) * 1000
            
            return {
                "text": text,
                "label": llm_result["label"],
                "confidence": 0.99, # LLM thường chốt nhãn cuối cùng bằng text
                "tier": f"Tier 2 (Ollama: {self.default_llm_model})",
                "latency_ms": tier1_time + llm_time,
                "reasoning": llm_result["reasoning"]
            }
            
    def _call_llm(self, text: str, phobert_scores: dict, model_name=None) -> dict:
        """
        Hàm gọi API của Generative LLM qua Ollama.
        """
        target_model = model_name if model_name else self.default_llm_model
        
        prompt = f"""
        Bạn là một chuyên gia phân tích cảm xúc ngôn ngữ Tiếng Việt (bao gồm cả tiếng lóng, teencode).
        Câu cần phân tích: "{text}"
        
        Hãy suy luận logic từng bước, đặt suy luận của bạn vào trong thẻ <think>...</think>.
        Sau khi suy luận xong, bạn BẮT BUỘC phải chốt kết quả bằng đúng một dòng:
        Nhãn: [Tiêu cực hoặc Tích cực hoặc Trung tính]
        
        Ví dụ:
        <think>Câu này có từ "tệ" nhưng lại kèm "không" => "không tệ" là Tích cực.</think>
        Nhãn: Tích cực
        """
        
        try:
            payload = {
                "model": target_model,
                "prompt": prompt,
                "stream": False,
                "options": {
                    "temperature": 0.1 # Cần sự chính xác và logic, không cần sáng tạo
                }
            }
            
            response = requests.post("http://localhost:11434/api/generate", json=payload, timeout=60)
            response.raise_for_status()
            
            llm_output = response.json().get("response", "")
            
            # Trích xuất <think>
            think_match = re.search(r'<think>(.*?)</think>', llm_output, re.DOTALL)
            reasoning = think_match.group(1).strip() if think_match else "Không trích xuất được suy luận."
            
            # Trích xuất nhãn cuối cùng
            label_match = re.search(r'Nhãn:\s*(Tiêu cực|Tích cực|Trung tính)', llm_output, re.IGNORECASE)
            final_label = label_match.group(1).capitalize() if label_match else "Trung tính"
            
            return {
                "label": final_label,
                "reasoning": reasoning,
                "raw_output": llm_output
            }
            
        except Exception as e:
            print(f"[Ollama Error] - {e}")
            return {
                "label": "Trung tính", # Fallback an toàn
                "reasoning": f"Lỗi gọi LLM: {e}"
            }

if __name__ == "__main__":
    router = HybridSentimentRouter()
    res = router.predict("Test warm up")
    print(res)
