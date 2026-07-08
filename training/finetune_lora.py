"""LoRA fine-tune PhoBERT (wonrax) 3 lớp trên GOLD_CLEAN đã sạch.
Thiết kế:
- Label->id GIỮ ĐÚNG head gốc: Tiêu cực=0(NEG) Tích cực=1(POS) Trung tính=2(NEU).
- LoRA r=16 a=32 trên query/key/value + train luôn classifier head (modules_to_save).
- Class-weighted CE (sqrt-inverse-freq) vì neutral chỉ 3.7% -> chống bỏ rơi neutral.
- Eval mỗi epoch trên held-out: ACC toàn, ACC VSFC-người (số vàng), ACC APB, macroF1.
- Lưu adapter tốt nhất theo macroF1 -> models/lora_clean_v1.
- So baseline base-wonrax lấy từ phobert_probs.jsonl nếu có (đúng test ids).
Đường dẫn: env STS_BENCH_DIR (dữ liệu), STS_ADAPTER_OUT (nơi lưu adapter)."""
import os, sys, json, time, random
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from peft import LoraConfig, get_peft_model, TaskType
from pyvi import ViTokenizer

SEED = 42
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)

OUT = os.environ.get("STS_BENCH_DIR") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
SAVE = os.environ.get("STS_ADAPTER_OUT") or os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "models", "lora_clean_v1"))
BASE = "wonrax/phobert-base-vietnamese-sentiment"
LAB = ["Tiêu cực", "Tích cực", "Trung tính"]      # idx 0,1,2 -> NEG,POS,NEU
L2I = {l: i for i, l in enumerate(LAB)}
DEV = "mps" if torch.backends.mps.is_available() else "cpu"
EPOCHS, BS, LR, MAXLEN = 6, 16, 3e-4, 256

tok = AutoTokenizer.from_pretrained(BASE, use_fast=False)


def load(fn):
    rows = [json.loads(l) for l in open(f"{OUT}/{fn}")]
    for r in rows:  # tiền xử lý giống inference: ViTokenizer -> tokenizer
        enc = tok(ViTokenizer.tokenize(r["text"]), truncation=True, max_length=MAXLEN)
        r["ids"] = enc["input_ids"]; r["y"] = L2I[r["label"]]
    return rows


print(f"device={DEV}  load+tokenize...", flush=True)
t0 = time.perf_counter()
train, test = load("ft_train.jsonl"), load("ft_test.jsonl")
print(f"  train {len(train)} test {len(test)}  ({time.perf_counter()-t0:.0f}s)", flush=True)

cnt = np.bincount([r["y"] for r in train], minlength=3).astype(float)
w = np.sqrt(cnt.sum() / (3 * cnt)); w = w / w.mean()
CW = torch.tensor(w, dtype=torch.float32, device=DEV)
print(f"class counts {cnt.tolist()}  weights {[round(x,2) for x in w.tolist()]}", flush=True)


def collate(batch):
    m = max(len(b["ids"]) for b in batch); pad = tok.pad_token_id
    ids = torch.tensor([b["ids"] + [pad] * (m - len(b["ids"])) for b in batch])
    att = torch.tensor([[1] * len(b["ids"]) + [0] * (m - len(b["ids"])) for b in batch])
    y = torch.tensor([b["y"] for b in batch])
    return ids, att, y


base = AutoModelForSequenceClassification.from_pretrained(BASE)
cfg = LoraConfig(task_type=TaskType.SEQ_CLS, r=16, lora_alpha=32, lora_dropout=0.1,
                 target_modules=["query", "key", "value"], modules_to_save=["classifier"])
model = get_peft_model(base, cfg).to(DEV)
model.print_trainable_parameters()

lossf = nn.CrossEntropyLoss(weight=CW)
opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=LR, weight_decay=0.01)
dl = DataLoader(train, batch_size=BS, shuffle=True, collate_fn=collate)


@torch.no_grad()
def evaluate(rows):
    model.eval(); preds = []
    for i in range(0, len(rows), 64):
        ids, att, _ = collate(rows[i:i + 64])
        logit = model(input_ids=ids.to(DEV), attention_mask=att.to(DEV)).logits
        preds.extend(logit.argmax(-1).cpu().tolist())
    return metrics(rows, preds)


def metrics(rows, preds):
    y = [r["y"] for r in rows]
    acc = np.mean([p == t for p, t in zip(preds, y)])
    def sacc(src):
        idx = [j for j, r in enumerate(rows) if r["source"] == src]
        return (np.mean([preds[j] == y[j] for j in idx]) if idx else 0.0, len(idx))
    va, vn = sacc("vsfc_test"); aa, an = sacc("anotherpolarbear")
    f1s, perc = [], {}
    for c in range(3):
        tp = sum(1 for p, t in zip(preds, y) if p == c and t == c)
        fp = sum(1 for p, t in zip(preds, y) if p == c and t != c)
        fn = sum(1 for p, t in zip(preds, y) if p != c and t == c)
        pr = tp / (tp + fp) if tp + fp else 0.0
        rc = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * pr * rc / (pr + rc) if pr + rc else 0.0
        f1s.append(f1); perc[LAB[c]] = {"p": round(pr, 3), "r": round(rc, 3), "f1": round(f1, 3), "sup": tp + fn}
    return {"acc": float(acc), "acc_vsfc": float(va), "n_vsfc": vn, "acc_apb": float(aa), "n_apb": an,
            "macroF1": float(np.mean(f1s)), "per": perc}


# baseline base-wonrax từ probs đã lưu (tùy chọn)
BASE_M = None
probs_fp = f"{OUT}/phobert_probs.jsonl"
if os.path.exists(probs_fp):
    pb = {json.loads(l)["id"]: json.loads(l) for l in open(probs_fp)}
    bpred = [int(np.argmax([pb[r["id"]]["p_neg"], pb[r["id"]]["p_pos"], pb[r["id"]]["p_neu"]]))
             for r in test if r["id"] in pb]
    if len(bpred) == len(test):
        BASE_M = metrics(test, bpred)
        print(f"\n[BASELINE base-wonrax, test] ACC={BASE_M['acc']*100:.1f}% VSFC={BASE_M['acc_vsfc']*100:.1f}%"
              f" APB={BASE_M['acc_apb']*100:.1f}% macroF1={BASE_M['macroF1']:.3f}", flush=True)

print(f"\n{'ep':>2} {'loss':>6} {'ACC':>6} {'VSFC':>6} {'APB':>6} {'mF1':>6} {'neuF1':>6} {'neuR':>6}  ({DEV})", flush=True)
best = {"macroF1": -1}; hist = []
for ep in range(1, EPOCHS + 1):
    model.train(); tl = 0.0; nb = 0
    for ids, att, y in dl:
        opt.zero_grad()
        logit = model(input_ids=ids.to(DEV), attention_mask=att.to(DEV)).logits
        loss = lossf(logit, y.to(DEV))
        loss.backward(); opt.step()
        tl += loss.item(); nb += 1
    m = evaluate(test); m["epoch"] = ep; m["loss"] = tl / nb; hist.append(m)
    nf = m["per"]["Trung tính"]
    print(f"{ep:2d} {m['loss']:6.3f} {m['acc']*100:5.1f}% {m['acc_vsfc']*100:5.1f}% {m['acc_apb']*100:5.1f}%"
          f" {m['macroF1']:6.3f} {nf['f1']:6.3f} {nf['r']:6.3f}", flush=True)
    if m["macroF1"] > best["macroF1"]:
        best = m
        model.save_pretrained(SAVE)
        tok.save_pretrained(SAVE)  # cần cho analyzer load lại (peft KHÔNG tự lưu tokenizer)

print(f"\n>>> BEST epoch {best['epoch']}: ACC={best['acc']*100:.1f}% VSFC={best['acc_vsfc']*100:.1f}%"
      f" APB={best['acc_apb']*100:.1f}% macroF1={best['macroF1']:.3f}")
for c in LAB:
    d = best["per"][c]
    print(f"    {c:10s} P={d['p']:.2f} R={d['r']:.2f} F1={d['f1']:.2f} (sup {d['sup']})")
json.dump({"baseline": BASE_M, "best": best, "history": hist, "class_weights": w.tolist(), "save_path": SAVE},
          open(f"{OUT}/ft_result.json", "w"), ensure_ascii=False, indent=2)
print(f"\nadapter -> {SAVE}\nmetrics -> {OUT}/ft_result.json")
