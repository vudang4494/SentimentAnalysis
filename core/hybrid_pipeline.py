import time
import re
from core.sentiment_analyzer import VietnameseSentimentAnalyzer

class HybridSentimentRouter:
    def __init__(self, confidence_threshold=0.85):
        self.threshold = confidence_threshold
        print("Khởi tạo Tier 1: PhoBERT Classifier (Fast Track)...")
        self.fast_tracker = VietnameseSentimentAnalyzer()
        print(f"Hybrid Router đã sẵn sàng. Ngưỡng chuyển luồng (Confidence Threshold): {self.threshold:.0%}")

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
            # Bước 2: Gọi Tier 2 (Fall-back LLM)
            llm_start = time.perf_counter()
            llm_result = self._call_llm(text, scores)
            llm_time = (time.perf_counter() - llm_start) * 1000
            
            return {
                "text": text,
                "label": llm_result["label"],
                "confidence": 0.99, # LLM thường chốt nhãn cuối cùng bằng text
                "tier": "Tier 2 (LLM)",
                "latency_ms": tier1_time + llm_time,
                "reasoning": llm_result["reasoning"]
            }
            
    def _call_llm(self, text: str, phobert_scores: dict) -> dict:
        """
        Hàm gọi API của Generative LLM (OpenAI/Gemini/Ollama).
        Hiện tại đang để chế độ MOCK (Giả lập) để demo kiến trúc.
        """
        prompt = f"""
        Bạn là một chuyên gia phân tích cảm xúc.
        Câu cần phân tích: "{text}"
        Điểm số sơ bộ của model nhỏ: {phobert_scores}
        
        Hãy suy luận từng bước trong thẻ <think>...</think> và đưa ra nhãn cuối cùng (Tiêu cực, Tích cực, Trung tính).
        """
        
        # MOCK: Giả lập độ trễ API của LLM (thường từ 1-2 giây)
        time.sleep(1.5)
        
        # MOCK: Giả lập khả năng phân tích cực kỳ sâu của LLM (CoT)
        if "vải" in text.lower() and "rẻ" in text.lower():
            mock_response = """
<think> 
Câu này đề cập đến "giá rẻ" (yếu tố tích cực), nhưng trọng tâm là "chất vải giặt một lần là rách" và "mua bực vào người". 
Điều này thể hiện sự thất vọng nặng nề về chất lượng sản phẩm. Điểm chê lấn át điểm khen. 
</think> 
Nhãn: Tiêu cực
            """
        else:
            mock_response = """
<think> 
Câu này chứa các từ ngữ có thể gây bối rối cho mô hình nhỏ, nhưng khi phân tích tổng thể, nó mang ý nghĩa xây dựng và mô tả khách quan. 
</think> 
Nhãn: Trung tính
            """
            
        # Regex để tách phần <think> và nhãn cuối cùng
        think_match = re.search(r'<think>(.*?)</think>', mock_response, re.DOTALL)
        reasoning = think_match.group(1).strip() if think_match else "Không trích xuất được suy luận."
        
        label_match = re.search(r'Nhãn:\s*(Tiêu cực|Tích cực|Trung tính)', mock_response, re.IGNORECASE)
        final_label = label_match.group(1).capitalize() if label_match else "Trung tính"
        
        return {
            "label": final_label,
            "reasoning": reasoning
        }

if __name__ == "__main__":
    router = HybridSentimentRouter()
    res = router.predict("Test warm up")
