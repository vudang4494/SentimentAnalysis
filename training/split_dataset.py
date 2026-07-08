"""Chia GOLD_CLEAN thành train/test 80/20 STRATIFIED theo (source x label).
- Nhãn dùng gold ĐÃ CLEAN (star nhiễu đã sửa theo text bởi Gemma+Qwen).
- Stratify theo 6 tổ (source x label) => giữ tỉ lệ neutral hiếm ở cả 2 phía.
- Test giữ cờ source để tách riêng VSFC-người (số vàng) vs APB (nhãn LLM).
- Deterministic: random_state=42.
Đường dẫn dữ liệu: env STS_BENCH_DIR (mặc định ./data cạnh script)."""
import os
import json
from collections import Counter
from sklearn.model_selection import train_test_split

OUT = os.environ.get("STS_BENCH_DIR") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
rows = {json.loads(l)["id"]: json.loads(l) for l in open(f"{OUT}/sent_bench_10k.jsonl")}
gold = json.load(open(f"{OUT}/clean_eval.json"))["gold_clean"]

ids = sorted(gold)  # ổn định
data = [{"id": i, "text": rows[i]["text"], "label": gold[i], "source": rows[i]["source"]} for i in ids]
strat = [f'{d["source"]}|{d["label"]}' for d in data]

train, test = train_test_split(data, test_size=0.20, random_state=42, stratify=strat)

with open(f"{OUT}/ft_train.jsonl", "w", encoding="utf-8") as f:
    for d in train:
        f.write(json.dumps(d, ensure_ascii=False) + "\n")
with open(f"{OUT}/ft_test.jsonl", "w", encoding="utf-8") as f:
    for d in test:
        f.write(json.dumps(d, ensure_ascii=False) + "\n")


def summ(name, ds):
    c = Counter((d["source"], d["label"]) for d in ds)
    print(f"\n{name} n={len(ds)}")
    for k in sorted(c):
        print(f"  {k[0]:18s} {k[1]:10s} {c[k]}")


summ("TRAIN", train)
summ("TEST", test)
print("\nTest theo nguồn:", dict(Counter(d["source"] for d in test)))
