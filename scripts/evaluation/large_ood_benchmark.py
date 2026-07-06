import sys
import os
import time
from datasets import load_dataset
import pandas as pd
from sklearn.metrics import accuracy_score

# Thêm đường dẫn vào sys.path để import từ core
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../../')))
from core.sentiment_analyzer import VietnameseSentimentAnalyzer

def run_large_benchmark():
    print("==============================================")
    print("📊 BÀI KIỂM TRA ĐỘ CHÍNH XÁC QUY MÔ LỚN (1000 CÂU)")
    print("==============================================")

    # 1. Tải Dataset
    print("Đang tải dữ liệu Test từ Hugging Face (tridm/UIT-VSFC)...")
    dataset = load_dataset('tridm/UIT-VSFC', split='test')
    df = dataset.to_pandas()
    
    # Chuẩn hóa nhãn
    def map_uit(label):
        l = str(label).lower().strip()
        if l == "positive": return "Tích cực"
        if l == "negative": return "Tiêu cực"
        return "Trung tính"
    df['sentiment'] = df['Sentiment'].apply(map_uit)
    
    # Lấy 1000 mẫu ngẫu nhiên (hoặc toàn bộ nếu ít hơn 1000)
    df = df.sample(n=min(1000, len(df)), random_state=42)
    texts = df['Sentence'].tolist()
    expected_labels = df['sentiment'].tolist()
    
    # 2. Khởi tạo Model
    print("Khởi tạo AI Model (PhoBERT + LoRA Grand)...")
    analyzer = VietnameseSentimentAnalyzer()
    
    # 3. Phân tích
    print(f"\nBắt đầu chấm điểm {len(texts)} câu (Sẽ mất khoảng vài giây)...")
    predicted_labels = []
    latencies = []
    
    for text in texts:
        start_time = time.time()
        label, conf, _ = analyzer.predict(text)
        latency = (time.time() - start_time) * 1000 # ms
        
        predicted_labels.append(label)
        latencies.append(latency)
        
    # 4. Tính toán kết quả
    acc = accuracy_score(expected_labels, predicted_labels)
    correct = sum(1 for e, p in zip(expected_labels, predicted_labels) if e == p)
    avg_latency = sum(latencies) / len(latencies)
    
    print("\n✅ KẾT QUẢ CUỐI CÙNG:")
    print(f" - Tổng số câu đã Test: {len(texts)}")
    print(f" - Số câu đoán ĐÚNG: {correct} / {len(texts)}")
    print(f" - ĐỘ CHÍNH XÁC (ACCURACY): {acc * 100:.2f}%")
    print(f" - Tốc độ trung bình (Latency): {avg_latency:.2f} ms / câu")
    print("\nBạn có thể so sánh độ chính xác này với phiên bản cũ để thấy sức mạnh của Grand Training!")

if __name__ == "__main__":
    run_large_benchmark()
