"""GÁC CHỐNG HALLUCINATION — đối chiếu số công bố với số tái tính.
Đọc: verified_metrics.json (sự thật, từ recompute_metrics.py) + benchmark_rules.yaml.
Với mỗi rule: (1) key có trong verified? (2) |giá trị - claim| <= tol? (3) gate đạt?
(4) mỗi doc liệt kê (nếu tồn tại) có chứa đúng chuỗi số? -> in bảng, exit 1 nếu FAIL.
Thêm: QUÉT SỐ MỒ CÔI — token % trong doc chưa được rule nào khai báo (cảnh báo).
Quy tắc dự án: FAIL = số sai/doc lệch -> SỬA SỐ, KHÔNG nới tol.
Chạy: STS_BENCH_DIR=<data> [STS_REPORT_HTML=<html>] .venv/bin/python training/verify_benchmark.py"""
import os, sys, re, json
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.environ.get("STS_BENCH_DIR") or os.path.join(HERE, "data")
V = json.load(open(f"{OUT}/verified_metrics.json"))
R = yaml.safe_load(open(f"{HERE}/benchmark_rules.yaml"))

C = {"g": "\033[32m", "r": "\033[31m", "y": "\033[33m", "d": "\033[2m", "x": "\033[0m"}


def resolve(path):
    path = os.path.expandvars(path)
    if not path or path.startswith("$"):
        return None
    if not os.path.isabs(path):
        path = os.path.normpath(os.path.join(HERE, path))
    return path if os.path.exists(path) else None


doc_paths = {name: resolve(p) for name, p in (R.get("docs") or {}).items()}
doc_text = {name: open(p, encoding="utf-8").read() for name, p in doc_paths.items() if p}
print(f"docs có mặt: {', '.join(k for k in doc_text) or '(không)'}\n")

fails, warns = [], []
declared_pct = {name: set() for name in doc_paths}   # cho quét mồ côi


def close(kind, val, claim, tol):
    if kind == "sci":
        return abs(val - claim) <= tol * abs(claim)
    return abs(val - claim) <= tol


print(f"{'id':22s} {'key':30s} {'tái tính':>11}  {'claim':>10}  kq")
print("-" * 88)
for rule in R["rules"]:
    rid, key, claim, kind, tol = rule["id"], rule["key"], rule["claim"], rule["kind"], rule["tol"]
    if key not in V:
        print(f"{rid:22s} {key:30s} {'THIẾU':>11}  {claim:>10}  {C['r']}FAIL (không tái tính được){C['x']}")
        fails.append(f"{rid}: key {key} không có trong verified_metrics.json"); continue
    val = V[key]["value"]
    ok = close(kind, val, claim, tol)
    # gate
    gate = rule.get("gate") or {}
    gmsg = ""
    if "min" in gate and val < gate["min"]:
        ok = False; gmsg = f" < gate.min {gate['min']}"
    if "max" in gate and val > gate["max"]:
        ok = False; gmsg = f" > gate.max {gate['max']}"
    vs = f"{val:11.3f}" if isinstance(val, float) else f"{val:11d}"
    cs = f"{claim:10.3g}" if isinstance(claim, float) else f"{claim:10d}"
    tag = f"{C['g']}PASS{C['x']}" if ok else f"{C['r']}FAIL{C['x']}"
    print(f"{rid:22s} {key:30s} {vs}  {cs}  {tag}{gmsg}")
    if not ok:
        fails.append(f"{rid}: tái tính {val:.4g} vs claim {claim}{gmsg}")
    # doc-string
    for dname, dstr in (rule.get("docs") or {}).items():
        if dname in doc_text:
            if re.search(r"\d+,\d+%|\d+%", dstr):
                declared_pct[dname].add(dstr)
            if dstr not in doc_text[dname]:
                print(f"{'':22s} {C['r']}  ↳ doc {dname}: THIẾU chuỗi \"{dstr}\"{C['x']}")
                fails.append(f"{rid}: doc {dname} không chứa \"{dstr}\"")

# ---------- nhất quán nội bộ ----------
print("\n=== nhất quán nội bộ ===")
for ck in R.get("consistency") or []:
    tgt = V.get(ck["equals"], {}).get("value")
    if "sum_of" in ck:
        got = sum(V.get(k, {}).get("value", 0) for k in ck["sum_of"])
    else:
        a, b = ck["diff_of"]; got = V.get(a, {}).get("value", 0) - V.get(b, {}).get("value", 0)
    ok = tgt == got
    print(f"  {ck['id']:24s} {ck['equals']}={tgt} vs {got}  {C['g']+'PASS' if ok else C['r']+'FAIL'}{C['x']}")
    if not ok:
        fails.append(f"consistency {ck['id']}: {tgt} != {got}")

# ---------- quét số mồ côi (SO THEO GIÁ TRỊ: token % nào không trùng claim nào) ----------
print("\n=== số % 'mồ côi' trong doc (giá trị không khớp claim/orphan_ok nào) ===")
claim_pcts = {round(rule["claim"], 1) for rule in R["rules"] if rule["kind"] == "percent"}
ok_cfg = R.get("orphan_ok") or {}
for dname, txt in doc_text.items():
    scan = re.sub(r"<style[\s\S]*?</style>", " ", txt)   # bỏ CSS block
    scan = re.sub(r'style="[^"]*"', " ", scan)            # bỏ style=... (width:34% v.v.)
    okvals = {round(float(str(v).replace(",", ".")), 1) for v in ok_cfg.get(dname, [])}
    orphan = []
    for tok in sorted(set(re.findall(r"\d+(?:,\d+)?%", scan))):
        val = round(float(tok[:-1].replace(",", ".")), 1)
        if val in claim_pcts or val in okvals:
            continue
        orphan.append(tok)
    if orphan:
        print(f"  {C['y']}{dname}{C['x']}: {', '.join(orphan)}")
        warns.append(f"{dname}: {len(orphan)} số % chưa gate/whitelist")
    else:
        print(f"  {C['g']}{dname}: mọi số % đều có nguồn (gate hoặc orphan_ok){C['x']}")

print("\n" + "=" * 60)
print(f"{len(R['rules'])} rules | {C['r'] if fails else C['g']}{len(fails)} FAIL{C['x']} | {C['y']}{len(warns)} nhóm cảnh báo{C['x']}")
if fails:
    print(f"\n{C['r']}FAIL — điều tra & SỬA SỐ (không nới tol):{C['x']}")
    for f in fails:
        print(f"  ✗ {f}")
    sys.exit(1)
print(f"{C['g']}✓ Mọi số công bố đều khớp dữ liệu tái tính. Không hallucination.{C['x']}")
