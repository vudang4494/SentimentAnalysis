"""Verify Tier S qua quality gates (configs/gates.sentiment.yaml) — exit 0/1.

Chạy unit tests -> benchmark trên bộ test đóng băng -> so ngưỡng.
Nguyên tắc: gate FAIL = điều tra, KHÔNG nới ngưỡng trong gates.sentiment.yaml.
"""
import os
import subprocess
import sys

import yaml

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))
from scripts.evaluation.benchmark_std import (  # noqa: E402
    load_trained_texts, run_dataset)
from core.sentiment_analyzer import VietnameseSentimentAnalyzer  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
GATES = os.path.join(ROOT, "configs", "gates.sentiment.yaml")

results = []


def gate(name, ok, detail):
    results.append(ok)
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}: {detail}")


def main():
    g = yaml.safe_load(open(GATES, encoding="utf-8"))
    print(f"Gates profile: {g['profile']}")

    print("== 1. Unit tests ==")
    r = subprocess.run([sys.executable, "-m", "pytest", "-q"], cwd=ROOT,
                       capture_output=True, text=True)
    gate("unit_tests/must_pass", r.returncode == 0,
         r.stdout.strip().splitlines()[-1] if r.stdout else r.stderr[:100])

    print("== 2. Benchmark trên bộ test đóng băng ==")
    analyzer = VietnameseSentimentAnalyzer(adapter=g.get("adapter", "none"))
    analyzer.predict("khởi động")
    trained = load_trained_texts()

    lat_all = []
    for ds_name, th in g["datasets"].items():
        res = run_dataset(analyzer, ds_name, trained, limit=None)
        full = res["full"]
        lat_all.append(res["latency_ms"])
        if "accuracy_min" in th:
            gate(f"{ds_name}/accuracy_min", full["accuracy"] >= th["accuracy_min"],
                 f"{full['accuracy']:.2%} (ngưỡng >= {th['accuracy_min']:.0%})")
        if "macro_f1_min" in th:
            gate(f"{ds_name}/macro_f1_min", full["macro_f1"] >= th["macro_f1_min"],
                 f"{full['macro_f1']:.4f} (ngưỡng >= {th['macro_f1_min']})")
        for lbl, m in th.get("f1_min", {}).items():
            got = full["per_class_f1"][lbl]
            gate(f"{ds_name}/f1[{lbl}]", got >= m, f"{got:.4f} (ngưỡng >= {m})")

    print("== 3. Latency ==")
    lt = g["latency_ms"]
    worst_p50 = max(l["median"] for l in lat_all)
    worst_p90 = max(l["p90"] for l in lat_all)
    gate("latency/median_max", worst_p50 <= lt["median_max"],
         f"p50 {worst_p50}ms (ngưỡng <= {lt['median_max']}ms)")
    gate("latency/p90_max", worst_p90 <= lt["p90_max"],
         f"p90 {worst_p90}ms (ngưỡng <= {lt['p90_max']}ms)")

    ok = all(results)
    print(f"\n==> {'PASS' if ok else 'FAIL'} ({sum(results)}/{len(results)} gates)")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
