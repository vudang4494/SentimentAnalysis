import time
import os
import numpy as np
from datasets import load_dataset
import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../../')))
from core.sentiment_analyzer import VietnameseSentimentAnalyzer

def map_label(label_val):
    if isinstance(label_val, str):
        label_val = label_val.lower().strip()
        if label_val in ['tiêu cực', 'negative', 'neg']:
            return "Tiêu cực"
        if label_val in ['tích cực', 'positive', 'pos']:
            return "Tích cực"
        if label_val in ['trung lập', 'trung tính', 'neutral', 'neu']:
            return "Trung tính"
            
    if label_val == 0: return "Tiêu cực"
    if label_val == 1: return "Tích cực"
    if label_val == 2: return "Trung tính"
    
    return str(label_val)

def run_ood_benchmark():
    print("Loading OOD dataset from Hugging Face...")
    try:
        # Load 150 samples for speed
        dataset = load_dataset("minhtoan/vietnamese-comment-sentiment", split="train[:150]")
        print(f"Successfully loaded {len(dataset)} samples from minhtoan/vietnamese-comment-sentiment")
    except Exception as e:
        print(f"Failed to load dataset: {e}")
        return

    text_col = 'BriefContent' if 'BriefContent' in dataset.column_names else dataset.column_names[0]
    label_col = 'Sentiment' if 'Sentiment' in dataset.column_names else dataset.column_names[1]
    
    print(f"Using column '{text_col}' for text and '{label_col}' for label.")
    
    print("Initializing AI Model...")
    analyzer = VietnameseSentimentAnalyzer()
    
    print("Pre-warming model...")
    analyzer.predict("Test warm up")
    
    results = []
    latencies = []
    correct_count = 0
    failed_cases = []
    
    print("Running OOD benchmark...")
    
    for i, row in enumerate(dataset):
        text = str(row[text_col])
        raw_label = row[label_col]
        expected = map_label(raw_label)
        
        # Skip if mapping failed (e.g., weird labels in dataset)
        if expected not in ["Tiêu cực", "Tích cực", "Trung tính"]:
            continue
            
        start_time = time.perf_counter()
        predicted_label, confidence, _ = analyzer.predict(text)
        end_time = time.perf_counter()
        
        latency = (end_time - start_time) * 1000
        latencies.append(latency)
        
        is_correct = predicted_label == expected
        if is_correct:
            correct_count += 1
        else:
            if len(failed_cases) < 20: # Only save up to 20 failed cases to keep report readable
                failed_cases.append({
                    "id": i,
                    "text": text[:100] + "..." if len(text) > 100 else text, # truncate long text
                    "expected": expected,
                    "predicted": predicted_label,
                    "confidence": f"{confidence:.2%}"
                })
            
    total = len(latencies)
    if total == 0:
        print("No valid cases evaluated. Check label mapping.")
        return
        
    accuracy = correct_count / total
    avg_latency = np.mean(latencies)
    max_latency = np.max(latencies)
    p95_latency = np.percentile(latencies, 95)
    
    # Rules Check (We might expect lower accuracy on OOD data)
    is_accuracy_pass = accuracy >= 0.70 # OOD accuracy expectation is lower
    is_avg_lat_pass = avg_latency < 500
    is_p95_lat_pass = p95_latency < 1000
    overall_pass = is_accuracy_pass and is_avg_lat_pass and is_p95_lat_pass
    
    report = f"""# 🌪️ OOD Benchmark Report: Vietnamese Sentiment Analysis

**Date & Time**: {time.strftime('%Y-%m-%d %H:%M:%S')}
**Dataset**: `minhtoan/vietnamese-comment-sentiment` (Hugging Face)
**OOD Type**: Social Media Comments

## 1. Overall Status
* **Status**: {'✅ PASSED' if overall_pass else '❌ FAILED'}
* **Total Evaluated Cases**: {total}

## 2. Accuracy Metrics
* **Accuracy**: {accuracy:.2%} {'✅' if is_accuracy_pass else '❌ (Requires >= 70% for OOD)'}
* **Correct**: {correct_count}/{total}
> *Lưu ý: Đối với dữ liệu Out-of-Distribution, độ chính xác thường giảm so với In-Domain data. Ngưỡng Pass được đặt ở mức 70%.*

## 3. Latency Metrics
* **Average Latency**: {avg_latency:.2f} ms {'✅' if is_avg_lat_pass else '❌ (Requires < 500ms)'}
* **Max Latency**: {max_latency:.2f} ms
* **P95 Latency**: {p95_latency:.2f} ms {'✅' if is_p95_lat_pass else '❌ (Requires < 1000ms)'}

## 4. Failed Cases Analysis (Sample)
"""
    if failed_cases:
        report += "| ID | Text | Expected | Predicted | Confidence |\n"
        report += "|---|---|---|---|---|\n"
        for fc in failed_cases:
            report += f"| {fc['id']} | {fc['text']} | {fc['expected']} | {fc['predicted']} | {fc['confidence']} |\n"
    else:
        report += "🎉 No failed cases! The model is incredibly robust on this OOD data.\n"
        
    report_path = os.path.join(os.path.dirname(__file__), "ood_benchmark_report.md")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(report)
        
    print(f"OOD Benchmark finished. Report saved to {report_path}")

if __name__ == "__main__":
    run_ood_benchmark()
