import sys
import os
import time
import requests
import re

# Thêm đường dẫn vào sys.path để import từ core
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../../')))
from core.hybrid_pipeline import HybridSentimentRouter

def evaluate_llm(model_name, test_cases):
    print(f"\n==============================================")
    print(f"🚀 BẮT ĐẦU BENCHMARK LLM: {model_name}")
    print(f"==============================================")
    
    # Khởi tạo Router trỏ tới model cụ thể
    router = HybridSentimentRouter(confidence_threshold=0.99, llm_model_name=model_name)
    # Cố tình set threshold = 0.99 để ÉP mọi câu (ngoại trừ chắc chắn 100%) đều rơi vào LLM Tier 2
    
    total_latency = 0
    correct = 0
    
    for case in test_cases:
        print(f"\nĐang xử lý: '{case['text']}'")
        start_time = time.time()
        
        # Bắt buộc LLM xử lý (do threshold 0.99, ta có thể gọi trực tiếp _call_llm để chắc chắn)
        # Nhưng để đo cả luồng, ta gọi predict
        # Phải dùng try-except vì Ollama có thể timeout nếu quá tải
        try:
            result = router._call_llm(case['text'], {"Tiêu cực": 0.33, "Tích cực": 0.33, "Trung tính": 0.34}, model_name=model_name)
            latency = (time.time() - start_time) * 1000
            total_latency += latency
            
            predicted = result['label']
            is_correct = predicted.lower() == case['expected'].lower()
            if is_correct:
                correct += 1
                
            print(f" -> Dự đoán: {predicted} (Kỳ vọng: {case['expected']}) | {latency:.0f}ms")
            print(f" -> Suy luận (CoT): {result['reasoning'][:150]}...")
        except Exception as e:
            print(f" -> LỖI: {e}")
            
    avg_latency = total_latency / len(test_cases)
    accuracy = (correct / len(test_cases)) * 100
    
    print(f"\n✅ TỔNG KẾT CHO {model_name}:")
    print(f" - Độ chính xác: {accuracy:.1f}% ({correct}/{len(test_cases)})")
    print(f" - Tốc độ trung bình (Latency): {avg_latency:.0f} ms / câu")
    return accuracy, avg_latency

def run_llm_benchmark():
    # Tập hợp các câu CỰC KHÓ (Teencode, châm biếm, khen chê lẫn lộn)
    hard_cases = [
        {"text": "giá thì rẻ đấy nhưng chất vải giặt 1 lần rách luôn, mua bực vào người", "expected": "Tiêu cực"},
        {"text": "1 bịch sữa tươi vinamilk khoảng 180ml", "expected": "Trung tính"},
        {"text": "shop phục vụ quá tệ, 10 điểm cho sự cố gắng nhưng mình sẽ không quay lại", "expected": "Tiêu cực"},
        {"text": "sản phẩm xài khum ngon như lời đồn, chán ốm", "expected": "Tiêu cực"},
        {"text": "mã VCB, GAS, VNM đều tăng mạnh, hỗ trợ thị trường cực tốt", "expected": "Tích cực"},
        {"text": "đồ ăn cũng tạm, không đặc sắc lắm, giá hơi chát nhưng bù lại view đẹp", "expected": "Trung tính"}, # Hoặc tích cực tùy cách nghĩ
        {"text": "máy nóng ran khi chơi game, pin tụt nhanh như tụt quần, ảo ma canada", "expected": "Tiêu cực"},
        {"text": "ship hàng siêu tốc, chưa kịp chớp mắt đã tới, nhưng hộp hơi móp", "expected": "Tích cực"}
    ]
    
    models = ["gemma4:e4b", "batiai/qwen3.6-35b:iq3"]
    results = {}
    
    for model in models:
        acc, lat = evaluate_llm(model, hard_cases)
        results[model] = {"Accuracy": acc, "Latency (ms)": lat}
        
    print("\n==============================================")
    print("🏆 BẢNG XẾP HẠNG LLM (TIER 2) 🏆")
    print("==============================================")
    print(f"{'Model':<30} | {'Accuracy':<10} | {'Latency (ms)':<15}")
    print("-" * 60)
    for model, res in results.items():
        print(f"{model:<30} | {res['Accuracy']:<9.1f}% | {res['Latency (ms)']:<15.0f}")

if __name__ == "__main__":
    run_llm_benchmark()
