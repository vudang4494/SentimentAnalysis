"""Qwen3.6-30B-A3B DUYỆT CHÉO các ca APB xung đột (gemma != star-label).
Chốt nhãn cuối theo quy tắc 2-model consensus + nhãn sao:
  star==gemma           -> giữ star (đồng thuận, khỏi qwen)
  star!=gemma & qwen==gemma -> nhãn TEXT (2 LLM đè star, star nhiễm) -> đổi
  star!=gemma & qwen==star  -> giữ star (gemma sai)
  3 khác nhau            -> 'drop' (mập mờ)
VSFC giữ nhãn người. Output qwen_adjudicate.jsonl. Resumable. Cần Ollama local.
Đường dẫn dữ liệu: env STS_BENCH_DIR (mặc định ./data cạnh script)."""
import os, json, re, time
import requests

OUT = os.environ.get("STS_BENCH_DIR") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
OLLAMA = os.environ.get("OLLAMA_URL", "http://localhost:11434/api/generate")
QWEN = os.environ.get("QWEN_MODEL", "batiai/qwen3.6-35b:iq3")
LABELS = ("Tiêu cực", "Tích cực", "Trung tính")
RES = f"{OUT}/qwen_adjudicate.jsonl"

gem = {}
for fn in ("cleaned_neutral.jsonl", "relabel_apb_posneg.jsonl"):
    for l in open(f"{OUT}/{fn}"):
        d = json.loads(l)
        if d["source"] == "anotherpolarbear" and d["new"]:
            gem[d["id"]] = d  # {id, source, old(=star), new(=gemma), text}
conf = [d for d in gem.values() if d["new"] != d["old"]]
print(f"APB total gemma-relabeled: {len(gem)} | XUNG ĐỘT (gemma!=star): {len(conf)}", flush=True)
done = {json.loads(l)["id"] for l in open(RES)} if os.path.exists(RES) else set()
todo = [d for d in conf if d["id"] not in done]
print(f"qwen todo {len(todo)} (done {len(done)})", flush=True)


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
for i, d in enumerate(todo, 1):
    try:
        resp = requests.post(OLLAMA, timeout=180, json={"model": QWEN, "prompt": rubric(d["text"]),
                             "stream": False, "think": False, "keep_alive": "10m",
                             "options": {"temperature": 0.1, "num_predict": 64}}).json()
        qw = parse((resp.get("response") or "") + " " + (resp.get("thinking") or ""))
    except Exception as e:  # noqa: BLE001
        qw = None
        print(f"ERR {d['id']}: {str(e)[:60]}", flush=True)
    out.write(json.dumps({"id": d["id"], "star": d["old"], "gemma": d["new"], "qwen": qw,
                          "text": d["text"]}, ensure_ascii=False) + "\n"); out.flush()
    if i % 50 == 0 or i == len(todo):
        el = time.perf_counter() - t0
        print(f"  qwen {i}/{len(todo)} el={el:.0f}s ({el/i:.1f}s/mẫu) eta={(len(todo)-i)*el/i:.0f}s", flush=True)
out.close()

res = [json.loads(l) for l in open(RES) if json.loads(l)["qwen"]]
n = len(res)
gq_agree = sum(1 for r in res if r["qwen"] == r["gemma"])
q_star = sum(1 for r in res if r["qwen"] == r["star"])
print(f"\n=== QWEN duyệt {n} ca xung đột ===", flush=True)
print(f"  qwen ĐỒNG Ý gemma (2 LLM đè star -> star NHIỄM, đổi nhãn): {gq_agree} ({100*gq_agree/n:.0f}%)", flush=True)
print(f"  qwen theo star (gemma sai -> giữ star)                   : {q_star} ({100*q_star/n:.0f}%)", flush=True)
print(f"  3 khác nhau (drop)                                       : {n-gq_agree-q_star}", flush=True)
print("wrote qwen_adjudicate.jsonl", flush=True)
