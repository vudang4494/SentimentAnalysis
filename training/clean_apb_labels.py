"""Relabel APB pos/neg từ TEXT bằng gemma review-rubric -> đo tỉ lệ nhãn-sao
NHIỄM (star != text). 'nhãn số sao bị nhiễm thì bỏ, chỉ đánh giá theo text'.
Shuffle seed cố định => partial cũng đại diện. Resumable. Cần Ollama local.
Đường dẫn dữ liệu: env STS_BENCH_DIR (mặc định ./data cạnh script)."""
import os, json, re, random, time
import requests

OUT = os.environ.get("STS_BENCH_DIR") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
OLLAMA = os.environ.get("OLLAMA_URL", "http://localhost:11434/api/generate")
LABELS = ("Tiêu cực", "Tích cực", "Trung tính")
RES = f"{OUT}/relabel_apb_posneg.jsonl"
rows = [json.loads(l) for l in open(f"{OUT}/sent_bench_10k.jsonl")]
apb = [r for r in rows if r["source"] == "anotherpolarbear" and r["gold"] in ("Tích cực", "Tiêu cực")]
random.seed(11)
random.shuffle(apb)  # partial-đại-diện
done = {json.loads(l)["id"] for l in open(RES)} if os.path.exists(RES) else set()
todo = [r for r in apb if r["id"] not in done]
print(f"relabel APB pos/neg: tổng {len(apb)} done {len(done)} todo {len(todo)}", flush=True)


def parse(out):
    m = re.search(r"nh[aã]n\s*[:\-]\s*(tiêu cực|tích cực|trung tính)", out, re.IGNORECASE)
    if m:
        for lab in LABELS:
            if lab.lower() == m.group(1).lower():
                return lab
    hits = [(out.lower().rfind(lab.lower()), lab) for lab in LABELS if lab.lower() in out.lower()]
    return max(hits)[1] if hits else None


def rubric(text):
    return ("Đây là câu đánh giá/nhận xét (thường về sản phẩm hoặc dịch vụ). "
            "Phân loại thái độ NGƯỜI VIẾT:\n"
            "- Tiêu cực: phàn nàn, chê, báo lỗi, thất vọng, khuyên KHÔNG nên.\n"
            "- Tích cực: khen, hài lòng, giới thiệu nên mua/dùng.\n"
            "- Trung tính: CHỈ khi thuần câu hỏi, mô tả khách quan, KHÔNG bày tỏ hài lòng hay không hài lòng.\n"
            "Nếu vừa khen vừa chê (mixed), chọn thái độ TRỘI hơn (thường là mặt bị nhấn mạnh).\n"
            f'Câu: "{text}"\n'
            "Trả về đúng MỘT dòng: Nhãn: <Tiêu cực|Tích cực|Trung tính>")


out = open(RES, "a", encoding="utf-8")
t0 = time.perf_counter()
for i, r in enumerate(todo, 1):
    try:
        resp = requests.post(OLLAMA, timeout=60, json={"model": "gemma4:e4b", "prompt": rubric(r["text"]),
                             "stream": False, "think": False, "keep_alive": "5m",
                             "options": {"temperature": 0.1, "num_predict": 48}}).json()
        new = parse((resp.get("response") or "") + " " + (resp.get("thinking") or ""))
    except Exception as e:  # noqa: BLE001
        new = None
        print(f"ERR {r['id']}: {str(e)[:60]}", flush=True)
    out.write(json.dumps({"id": r["id"], "source": r["source"], "old": r["gold"],
                          "new": new, "text": r["text"]}, ensure_ascii=False) + "\n"); out.flush()
    if i % 200 == 0 or i == len(todo):
        cur = [json.loads(l) for l in open(RES)]
        cur = [c for c in cur if c["new"]]
        agree = sum(1 for c in cur if c["new"] == c["old"])
        print(f"  {i}/{len(todo)} el={time.perf_counter()-t0:.0f}s | "
              f"đồng thuận {agree}/{len(cur)} ({100*agree/len(cur):.0f}%)", flush=True)
out.close()

res = [json.loads(l) for l in open(RES)]
res = [r for r in res if r["new"]]
from collections import Counter
n = len(res); agree = sum(1 for r in res if r["new"] == r["old"])
print(f"\n=== RELABEL APB pos/neg xong (n={n}) ===", flush=True)
print(f"  ĐỒNG THUẬN star==text: {agree} ({100*agree/n:.0f}%)  -> giữ", flush=True)
print(f"  MÂU THUẪN (nhiễm)    : {n-agree} ({100*(n-agree)/n:.0f}%)  -> bỏ", flush=True)
for old in ("Tích cực", "Tiêu cực"):
    ss = [r for r in res if r["old"] == old]
    cc = Counter(r["new"] for r in ss)
    ag = cc.get(old, 0)
    print(f"  [{old} (sao)] n={len(ss)}: khớp {ag} ({100*ag/len(ss):.0f}%) | "
          f"-> Trung {cc.get('Trung tính',0)} | -> {'Tiêu' if old=='Tích cực' else 'Tích'} "
          f"{cc.get('Tiêu cực' if old=='Tích cực' else 'Tích cực',0)}", flush=True)
