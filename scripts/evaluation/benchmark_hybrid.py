import sys
import os
import time
from datasets import load_dataset
import pandas as pd
from sklearn.metrics import accuracy_score

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../../')))
from core.hybrid_pipeline import HybridSentimentRouter

def run_hybrid_benchmark():
    print("==============================================")
    print("🌟 BÀI KIỂM TRA TOÀN DIỆN HYBRID PIPELINE")
    print("==============================================")

    print("Đang tải dữ liệu Mạng xã hội cực khó (OOD) từ Hugging Face...")
    try:
        dataset = load_dataset('minhtoan/vietnamese-comment-sentiment', split='train')
        df = dataset.to_pandas()
    except Exception as e:
        print(f"Lỗi tải dataset: {e}")
        return

    # Chuẩn hóa nhãn của dataset
    def map_label(label):
        l = str(label).lower().strip()
        if l == "tích cực": return "Tích cực"
        if l == "tiêu cực": return "Tiêu cực"
        return "Trung tính"
    df['sentiment'] = df['Sentiment'].apply(map_label)
    
    # Lấy 100 mẫu ngẫu nhiên (nếu lấy quá nhiều, Ollama sẽ chạy rất lâu)
    df = df.sample(n=100, random_state=42)
    texts = [str(x) for x in df['BriefContent'].tolist()]
    expected_labels = df['sentiment'].tolist()
    
    print("Khởi tạo Hybrid Router (PhoBERT 95% Threshold + Gemma4)...")
    router = HybridSentimentRouter(confidence_threshold=0.95, llm_model_name="gemma4:e4b")
    
    predicted_labels = []
    latencies = []
    tier1_count = 0
    tier2_count = 0
    
    print(f"\nBắt đầu chấm điểm {len(texts)} câu (Có thể mất vài phút vì gọi Gemma)...\n")
    
    for i, text in enumerate(texts):
        # In tiến độ
        if (i+1) % 10 == 0:
            print(f" Đã xử lý {i+1}/100 câu...")
            
        start_time = time.time()
        res = router.predict(text)
        latency = (time.time() - start_time) * 1000
        
        predicted_labels.append(res['label'])
        latencies.append(latency)
        
        if "PhoBERT" in res['tier']:
            tier1_count += 1
        else:
            tier2_count += 1
            print(f"  -> [TIER 2 TRIGGERED] '{text[:50]}...' | Latency: {latency:.0f}ms")
            
    acc = accuracy_score(expected_labels, predicted_labels)
    avg_latency = sum(latencies) / len(latencies)
    
    print("\n✅ KẾT QUẢ ĐÁNH GIÁ HYBRID PIPELINE:")
    print(f" - Tổng số câu đã Test: {len(texts)}")
    print(f" - ĐỘ CHÍNH XÁC (ACCURACY): {acc * 100:.2f}%")
    print(f" - Tốc độ trung bình toàn hệ thống: {avg_latency:.2f} ms / câu")
    print(f"\n📊 TỈ LỆ PHÂN LUỒNG (ROUTING STATS):")
    print(f" - Số câu Tier 1 (PhoBERT) xử lý: {tier1_count} ({tier1_count/len(texts)*100:.1f}%)")
    print(f" - Số câu Tier 2 (Ollama) xử lý: {tier2_count} ({tier2_count/len(texts)*100:.1f}%)")

if __name__ == "__main__":
    run_hybrid_benchmark()
