import json
import time
import os
import numpy as np
import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../../')))
from core.sentiment_analyzer import VietnameseSentimentAnalyzer

def run_benchmark():
    print("Loading benchmark dataset...")
    # test_cases.json nằm ở data/ gốc repo (trước đây trỏ nhầm scripts/evaluation/data/)
    data_path = os.path.join(os.path.dirname(__file__), "../../data", "test_cases.json")
    with open(data_path, "r", encoding="utf-8") as f:
        cases = json.load(f)
        
    print(f"Loaded {len(cases)} test cases.")
    
    print("Initializing AI Model...")
    analyzer = VietnameseSentimentAnalyzer()
    
    # Pre-warm the model (first inference is usually slower due to setup overhead)
    print("Pre-warming model...")
    analyzer.predict("Test warm up")
    
    results = []
    latencies = []
    correct_count = 0
    failed_cases = []
    
    print("Running benchmark...")
    
    for case in cases:
        text = case["text"]
        expected = case["expected_label"]
        
        # Measure time
        start_time = time.perf_counter()
        predicted_label, confidence, _ = analyzer.predict(text)
        end_time = time.perf_counter()
        
        latency = (end_time - start_time) * 1000 # in milliseconds
        latencies.append(latency)
        
        is_correct = predicted_label == expected
        if is_correct:
            correct_count += 1
        else:
            failed_cases.append({
                "id": case["id"],
                "text": text,
                "expected": expected,
                "predicted": predicted_label,
                "confidence": f"{confidence:.2%}"
            })
            
        results.append({
            "id": case["id"],
            "latency": latency,
            "is_correct": is_correct
        })
        
    # Calculate Metrics
    total = len(cases)
    accuracy = correct_count / total
    
    avg_latency = np.mean(latencies)
    max_latency = np.max(latencies)
    min_latency = np.min(latencies)
    p95_latency = np.percentile(latencies, 95)
    
    # Rules Check
    # Accuracy >= 85%, Avg Latency < 500ms, P95 Latency < 1000ms
    is_accuracy_pass = accuracy >= 0.85
    is_avg_lat_pass = avg_latency < 500
    is_p95_lat_pass = p95_latency < 1000
    overall_pass = is_accuracy_pass and is_avg_lat_pass and is_p95_lat_pass
    
    report = f"""# 🚀 Benchmark Report: Vietnamese Sentiment Analysis

**Date & Time**: {time.strftime('%Y-%m-%d %H:%M:%S')}

## 1. Overall Status
* **Status**: {'✅ PASSED' if overall_pass else '❌ FAILED'}
* **Total Cases**: {total}

## 2. Accuracy Metrics
* **Accuracy**: {accuracy:.2%} {'✅' if is_accuracy_pass else '❌ (Requires >= 85%)'}
* **Correct**: {correct_count}/{total}

## 3. Latency Metrics
* **Average Latency**: {avg_latency:.2f} ms {'✅' if is_avg_lat_pass else '❌ (Requires < 500ms)'}
* **Max Latency**: {max_latency:.2f} ms
* **Min Latency**: {min_latency:.2f} ms
* **P95 Latency**: {p95_latency:.2f} ms {'✅' if is_p95_lat_pass else '❌ (Requires < 1000ms)'}

## 4. Failed Cases Analysis
"""
    if failed_cases:
        report += "| ID | Text | Expected | Predicted | Confidence |\n"
        report += "|---|---|---|---|---|\n"
        for fc in failed_cases:
            report += f"| {fc['id']} | {fc['text']} | {fc['expected']} | {fc['predicted']} | {fc['confidence']} |\n"
    else:
        report += "🎉 No failed cases! The model predicted perfectly on this dataset.\n"
        
    report_path = os.path.join(os.path.dirname(__file__), "benchmark_report.md")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(report)
        
    print(f"Benchmark finished. Report saved to {report_path}")

if __name__ == "__main__":
    run_benchmark()
