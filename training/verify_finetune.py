"""VERIFY TƯỜNG MINH — kiểm chứng độc lập mọi tuyên bố về fine-tune.
Không tin số training log; tái dựng bằng CHÍNH analyzer của service.
 (A) Toàn vẹn split: train ∩ test = ∅ theo id VÀ theo text (chống rò rỉ).
 (B) Stratification giữ tỉ lệ nguồn×nhãn.
 (C) Chạy BASE (adapter=none) + LoRA (adapter=lora_clean_v1) trên held-out qua analyzer.
 (D) Confusion matrix mỗi model + per-class.
 (E) McNemar (paired) base vs LoRA — tiến bộ có ý nghĩa thống kê?
Đường dẫn: env STS_BENCH_DIR (dữ liệu), STS_ADAPTER_OUT (adapter)."""
import os, sys, json, re, math
import numpy as np
from collections import Counter
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from core.sentiment_analyzer import VietnameseSentimentAnalyzer

OUT = os.environ.get("STS_BENCH_DIR") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
ADP = os.environ.get("STS_ADAPTER_OUT") or os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "models", "lora_clean_v1"))
LAB = ["Tiêu cực", "Tích cực", "Trung tính"]
train = [json.loads(l) for l in open(f"{OUT}/ft_train.jsonl")]
test = [json.loads(l) for l in open(f"{OUT}/ft_test.jsonl")]


def norm(t):
    return re.sub(r"\s+", " ", t.strip().lower())


tr_id, te_id = {r["id"] for r in train}, {r["id"] for r in test}
tr_tx, te_tx = {norm(r["text"]) for r in train}, {norm(r["text"]) for r in test}
id_overlap = tr_id & te_id; tx_overlap = tr_tx & te_tx
print("=== (A) TOÀN VẸN SPLIT ===")
print(f"  train {len(train)}  test {len(test)}  |  trùng id: {len(id_overlap)}  trùng text: {len(tx_overlap)}")
print(f"  => {'PASS: không rò rỉ' if not id_overlap and not tx_overlap else 'FAIL!'}")

print("\n=== (B) STRATIFICATION (tỉ lệ nhãn theo nguồn) ===")
for src in ("vsfc_test", "anotherpolarbear"):
    for name, ds in (("train", train), ("test", test)):
        c = Counter(r["label"] for r in ds if r["source"] == src); n = sum(c.values())
        print(f"  {src:18s} {name:5s} n={n:5d}  " + " ".join(f"{l}={c[l]/n*100:4.1f}%" for l in LAB))


def run(adapter, tag):
    an = VietnameseSentimentAnalyzer(adapter=adapter)
    preds = [an.predict(r["text"])[0] for r in test]
    y = [r["label"] for r in test]
    acc = np.mean([p == t for p, t in zip(preds, y)])
    def sacc(src):
        idx = [j for j, r in enumerate(test) if r["source"] == src]
        return np.mean([preds[j] == y[j] for j in idx]), len(idx)
    va, vn = sacc("vsfc_test"); aa, an_ = sacc("anotherpolarbear")
    cm = np.zeros((3, 3), int)
    for p, t in zip(preds, y):
        cm[LAB.index(t)][LAB.index(p)] += 1
    print(f"\n=== (C/D) {tag} ===")
    print(f"  ACC={acc*100:.1f}%  VSFC-người={va*100:.1f}% (n={vn})  APB={aa*100:.1f}% (n={an_})")
    print(f"  {'thực\\đoán':>12} " + "".join(f"{l:>11}" for l in LAB))
    for i, l in enumerate(LAB):
        print(f"  {l:>12} " + "".join(f"{cm[i][j]:>11}" for j in range(3)))
    for i, l in enumerate(LAB):
        tp = cm[i][i]; fp = cm[:, i].sum() - tp; fn = cm[i].sum() - tp
        p = tp/(tp+fp) if tp+fp else 0; r = tp/(tp+fn) if tp+fn else 0
        f1 = 2*p*r/(p+r) if p+r else 0
        print(f"    {l:10s} P={p:.3f} R={r:.3f} F1={f1:.3f} (sup {cm[i].sum()})")
    return preds, y, acc


base_p, y, base_acc = run("none", "BASE (wonrax gốc)")
lora_p, _, lora_acc = run(ADP, "LoRA lora_clean_v1")

b = sum(1 for bp, lp, t in zip(base_p, lora_p, y) if bp != t and lp == t)
c = sum(1 for bp, lp, t in zip(base_p, lora_p, y) if bp == t and lp != t)
n = b + c
p_two = 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, k) for k in range(min(b, c) + 1)) / 2**n)
print("\n=== (E) McNemar (paired, base vs LoRA) ===")
print(f"  LoRA sửa đúng ca base sai: b={b}  |  LoRA làm hỏng ca base đúng: c={c}")
print(f"  net +{b-c} câu  |  p-value (exact 2 phía) = {p_two:.2e}  => {'CÓ Ý NGHĨA (p<0.001)' if p_two<0.001 else 'p='+f'{p_two:.3f}'}")
print(f"\n  BASE {base_acc*100:.1f}%  ->  LoRA {lora_acc*100:.1f}%  (+{(lora_acc-base_acc)*100:.1f}đ)")
