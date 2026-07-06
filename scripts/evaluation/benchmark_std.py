"""Benchmark chuẩn sentiment (S1) — theo kỷ luật đo của product (voice-bench):

- Test set đóng băng có checksum (data/benchmarks/, tải bằng download_benchmarks.py).
- Accuracy + macro-F1 + per-class P/R/F1 (neutral hiếm trong VSFC nên macro-F1
  là số phải nhìn, accuracy một mình sẽ đánh lừa).
- Latency per-câu báo MEDIAN/P90 (không mean).
- Đo nhiễm train/test: overlap normalized-text với grand_sentiment_dataset.csv
  (grand mix cũ có trộn UIT-VSFC test vào train) — báo cả số FULL lẫn số CLEAN
  (bỏ row nhiễm). Với adapter, số CLEAN mới là số thật.

Chạy A/B:
  .venv/bin/python scripts/evaluation/benchmark_std.py --adapter none --tag base
  .venv/bin/python scripts/evaluation/benchmark_std.py --adapter auto --tag lora
Output: reports/benchmark_<tag>_<dataset>.json + reports/benchmark_std.md (gộp).
"""
import argparse
import json
import os
import time
import unicodedata

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, f1_score

import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))
from core.sentiment_analyzer import VietnameseSentimentAnalyzer  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
BENCH_DIR = os.path.join(ROOT, "data", "benchmarks")
REPORTS_DIR = os.path.join(ROOT, "reports")
DEFAULT_DATASETS = ["uit_vsfc_test.csv", "ecommerce_test_v1.csv"]
LABELS = ["Tiêu cực", "Tích cực", "Trung tính"]


def norm_text(t: str) -> str:
    return " ".join(unicodedata.normalize("NFC", str(t)).lower().split())


def load_trained_texts() -> set:
    p = os.path.join(ROOT, "data", "grand_sentiment_dataset.csv")
    if not os.path.exists(p):
        return set()
    return set(pd.read_csv(p)["text"].map(norm_text))


def metric_block(y_true, y_pred) -> dict:
    rep = classification_report(y_true, y_pred, labels=LABELS,
                                output_dict=True, zero_division=0)
    return {
        "n": len(y_true),
        "accuracy": round(accuracy_score(y_true, y_pred), 4),
        "macro_f1": round(f1_score(y_true, y_pred, labels=LABELS,
                                   average="macro", zero_division=0), 4),
        "per_class_f1": {l: round(rep[l]["f1-score"], 4) for l in LABELS},
    }


def run_dataset(analyzer, csv_name: str, trained: set, limit: int | None):
    df = pd.read_csv(os.path.join(BENCH_DIR, csv_name))
    if limit:
        df = df.head(limit)
    contam = df["text"].map(norm_text).isin(trained).to_numpy()

    y_true, y_pred, lat_ms = [], [], []
    for text, label in zip(df["text"], df["label"]):
        t0 = time.perf_counter()
        pred, _conf, _ = analyzer.predict(str(text))
        lat_ms.append((time.perf_counter() - t0) * 1000)
        y_true.append(label)
        y_pred.append(pred)

    y_true, y_pred = np.array(y_true), np.array(y_pred)
    result = {
        "dataset": csv_name,
        "full": metric_block(y_true, y_pred),
        "n_contaminated": int(contam.sum()),
        "latency_ms": {
            "median": round(float(np.median(lat_ms)), 1),
            "p90": round(float(np.percentile(lat_ms, 90)), 1),
        },
    }
    if 0 < contam.sum() < len(df):
        result["clean"] = metric_block(y_true[~contam], y_pred[~contam])
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", default="auto",
                    help="auto | none | path adapter (A/B: none=base thuần)")
    ap.add_argument("--tag", required=True, help="tên cấu hình, vd base / lora-v2")
    ap.add_argument("--datasets", nargs="*", default=DEFAULT_DATASETS)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    os.makedirs(REPORTS_DIR, exist_ok=True)
    analyzer = VietnameseSentimentAnalyzer(adapter=args.adapter)
    analyzer.predict("khởi động mô hình")  # warmup — không tính vào latency

    trained = load_trained_texts()
    out = {"tag": args.tag, "adapter": args.adapter,
           "time": time.strftime("%Y-%m-%d %H:%M:%S"), "results": []}
    for name in args.datasets:
        print(f"[{args.tag}] {name} ...")
        r = run_dataset(analyzer, name, trained, args.limit)
        out["results"].append(r)
        clean = f" | clean(n={r['clean']['n']}): acc {r['clean']['accuracy']:.2%} macroF1 {r['clean']['macro_f1']:.4f}" if "clean" in r else ""
        print(f"  full(n={r['full']['n']}): acc {r['full']['accuracy']:.2%} "
              f"macroF1 {r['full']['macro_f1']:.4f} | nhiễm {r['n_contaminated']}"
              f" | lat p50 {r['latency_ms']['median']}ms p90 {r['latency_ms']['p90']}ms{clean}")

    path = os.path.join(REPORTS_DIR, f"benchmark_{args.tag}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print(f"-> {path}")


if __name__ == "__main__":
    main()
