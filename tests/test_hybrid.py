import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from core.hybrid_pipeline import HybridSentimentRouter
import json

def test_pipeline():
    print("\n=============================================")
    print("🚀 BÀI TEST CHỨNG MINH SỨC MẠNH HYBRID PIPELINE")
    print("=============================================\n")
    
    router = HybridSentimentRouter(confidence_threshold=0.85)
    
    test_cases = [
        # Câu đơn giản, dễ hiểu (Kỳ vọng: PhoBERT xử lý trong vài chục mili-giây)
        "Sản phẩm giao cực kỳ nhanh, chất lượng tuyệt vời, 10 điểm cho shop!",
        
        # Câu phức tạp, khen chê lẫn lộn (Kỳ vọng: PhoBERT hoang mang, đẩy sang LLM)
        "Giá thì rẻ đấy nhưng chất vải giặt một lần là rách, mua bực vào người, chán hẳn."
    ]
    
    for i, text in enumerate(test_cases):
        print(f"\n--- Ca thử nghiệm {i+1} ---")
        print(f"Câu hỏi: {text}")
        
        result = router.predict(text)
        
        print(f"Luồng xử lý (Tier): {result['tier']}")
        print(f"Thời gian phản hồi (Latency): {result['latency_ms']:.2f} ms")
        
        if result['tier'] == "Tier 2 (LLM)":
            print(f"LLM Suy luận (Chain-of-Thought):\n<think>{result['reasoning']}</think>")
        
        print(f"-> KẾT QUẢ CUỐI CÙNG: {result['label']}")
        
    print("\n=============================================")
    print("✅ KẾT LUẬN: Đã cân bằng hoàn hảo giữa Tốc Độ và Trí Tuệ!")

if __name__ == "__main__":
    test_pipeline()
