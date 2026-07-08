"""CLEAN nhãn Trung tính: relabel bằng gemma với rubric rõ ràng.
'Trung tính' cũ = thùng rác (VSFC khách quan + APB 3-sao mixed). Rubric mới:
mixed→cảm xúc TRỘI; chỉ Trung tính khi thuần câu hỏi/mô tả khách quan.
Output: cleaned_neutral.jsonl + thống kê nhiễu. Resumable. Cần Ollama local.
Đường dẫn dữ liệu: env STS_BENCH_DIR (mặc định ./data cạnh script)."""
import os, json, re, time
import requests

OUT = os.environ.get("STS_BENCH_DIR") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
OLLAMA = os.environ.get("OLLAMA_URL", "http://localhost:11434/api/generate")
LABELS = ("Tiêu cực", "Tích cực", "Trung tính")
RES = f"{OUT}/cleaned_neutral.jsonl"
rows = [json.loads(l) for l in open(f"{OUT}/sent_bench_10k.jsonl")]
neu = [r for r in rows if r["gold"] == "Trung tính"]
done = {json.loads(l)["id"] for l in open(RES)} if os.path.exists(RES) else set()
todo = [r for r in neu if r["id"] not in done]
print(f"clean neutral: tổng {len(neu)} done {len(done)} todo {len(todo)}", flush=True)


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
    out.write(json.dumps({"id": r["id"], "source": r["source"], "old": "Trung tính",
                          "new": new, "text": r["text"]}, ensure_ascii=False) + "\n"); out.flush()
    if i % 100 == 0 or i == len(todo):
        print(f"  {i}/{len(todo)} el={time.perf_counter()-t0:.0f}s", flush=True)
out.close()

res = [json.loads(l) for l in open(RES)]
from collections import Counter
c = Counter(r["new"] for r in res)
n = len(res); stay = c.get("Trung tính", 0)
print(f"\n=== CLEAN xong ({n} mẫu 'Trung tính' cũ) ===", flush=True)
print(f"  thực sự Trung tính: {stay} ({100*stay/n:.0f}%)", flush=True)
print(f"  thực ra Tiêu cực  : {c.get('Tiêu cực',0)} ({100*c.get('Tiêu cực',0)/n:.0f}%)", flush=True)
print(f"  thực ra Tích cực  : {c.get('Tích cực',0)} ({100*c.get('Tích cực',0)/n:.0f}%)", flush=True)
print(f"  => nhiễu nhãn Trung tính: {100*(n-stay)/n:.0f}%", flush=True)
for s in ("vsfc_test", "anotherpolarbear"):
    ss = [r for r in res if r["source"] == s]
    cc = Counter(r["new"] for r in ss)
    print(f"  [{s}] n={len(ss)}: Trung {cc.get('Trung tính',0)} | Tiêu {cc.get('Tiêu cực',0)} | Tích {cc.get('Tích cực',0)}", flush=True)
