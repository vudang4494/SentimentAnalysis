"""DỰNG gold SẠCH từ đồng thuận 2-LLM ('bỏ nhãn sao nhiễm, đánh giá theo text').
Quy tắc gold:
  VSFC              : nhãn NGƯỜI (in-domain, academic) — giữ.
  APB star==gemma   : giữ star (đồng thuận, khỏi qwen).
  APB star!=gemma:
     qwen==gemma    : ĐỔI sang nhãn text (2 LLM đè star -> star nhiễm).
     qwen==star     : giữ star (gemma sai).
     3 khác nhau    : DROP (mập mờ).
Output: clean_eval.json = {stat, gold_clean}. Đánh giá base/LoRA nằm ở verify_finetune.py.
Đường dẫn dữ liệu: env STS_BENCH_DIR (mặc định ./data cạnh script)."""
import os, json
from collections import Counter

OUT = os.environ.get("STS_BENCH_DIR") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
rows = {json.loads(l)["id"]: json.loads(l) for l in open(f"{OUT}/sent_bench_10k.jsonl")}

# gemma relabels (APB pos/neg + neutral)
gem = {}
for fn in ("cleaned_neutral.jsonl", "relabel_apb_posneg.jsonl"):
    for l in open(f"{OUT}/{fn}"):
        d = json.loads(l)
        if d["new"]:
            gem[d["id"]] = d["new"]
# qwen adjudication (chỉ ca xung đột APB)
qwen = {json.loads(l)["id"]: json.loads(l)["qwen"] for l in open(f"{OUT}/qwen_adjudicate.jsonl") if json.loads(l)["qwen"]}

gold_clean = {}
stat = Counter()
for i, r in rows.items():
    src, star = r["source"], r["gold"]
    if src == "vsfc_test":
        gold_clean[i] = star; stat["vsfc_keep"] += 1
        continue
    g = gem.get(i)
    if g is None:            # gemma parse-fail -> giữ star
        gold_clean[i] = star; stat["apb_gemfail_keepstar"] += 1
    elif g == star:          # đồng thuận
        gold_clean[i] = star; stat["apb_consensus"] += 1
    else:                    # xung đột -> qwen
        q = qwen.get(i)
        if q == g:           # 2 LLM đè star -> đổi theo text
            gold_clean[i] = g; stat["apb_relabel_text"] += 1
        elif q == star:      # gemma sai -> giữ star
            gold_clean[i] = star; stat["apb_qwen_backs_star"] += 1
        else:                # 3 khác / qwen-fail -> drop
            stat["apb_drop_3way"] += 1

print("=== dựng gold ===")
for k, v in stat.items():
    print(f"  {k:26s}: {v}")
print(f"  GOLD_CLEAN n={len(gold_clean)}")

json.dump({"stat": dict(stat), "gold_clean": gold_clean},
          open(f"{OUT}/clean_eval.json", "w"), ensure_ascii=False)
print(f"\nwrote {OUT}/clean_eval.json")
