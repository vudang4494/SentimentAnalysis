"""NGUỒN SỰ THẬT DUY NHẤT cho mọi số liệu benchmark sentiment.
Đọc dữ liệu THÔ (STS_BENCH_DIR) + chạy LẠI model qua chính analyzer của service,
tái tính TẤT CẢ số đã công bố -> verified_metrics.json.
Nguyên tắc: KHÔNG doc/card/report nào được chứa số ngoài file này. Số nào không
tái tính được ở đây = không được viết ra ngoài.
Chạy: STS_BENCH_DIR=<thư mục data> .venv/bin/python training/recompute_metrics.py
Chậm (~vài phút) vì chạy analyzer base + LoRA trên held-out. Đó là cái giá của
'không hallucination' — số lấy từ model thật, không từ log cũ."""
import os, sys, json, re, math
import numpy as np
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from core.sentiment_analyzer import VietnameseSentimentAnalyzer

OUT = os.environ.get("STS_BENCH_DIR") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
ADP = os.environ.get("STS_ADAPTER_OUT") or os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "models", "lora_clean_v1"))
LAB = ["Tiêu cực", "Tích cực", "Trung tính"]
V = {}   # {key: {"value": x, "source": "...", "kind": "percent|count|ratio|float"}}


def put(k, val, source, kind):
    V[k] = {"value": val, "source": source, "kind": kind}


def jl(fn):
    p = f"{OUT}/{fn}"
    return [json.loads(l) for l in open(p)] if os.path.exists(p) else None


def pct(num, den):
    return 100.0 * num / den if den else 0.0


# ========== (1) SPLIT ==========
train, test = jl("ft_train.jsonl"), jl("ft_test.jsonl")
if train and test:
    def nrm(t): return re.sub(r"\s+", " ", t.strip().lower())
    tr_id, te_id = {r["id"] for r in train}, {r["id"] for r in test}
    tr_tx, te_tx = {nrm(r["text"]) for r in train}, {nrm(r["text"]) for r in test}
    put("split.train_n", len(train), "ft_train.jsonl", "count")
    put("split.test_n", len(test), "ft_test.jsonl", "count")
    put("split.test_vsfc_n", sum(1 for r in test if r["source"] == "vsfc_test"), "ft_test.jsonl", "count")
    put("split.test_apb_n", sum(1 for r in test if r["source"] == "anotherpolarbear"), "ft_test.jsonl", "count")
    put("split.id_overlap", len(tr_id & te_id), "ft_train∩ft_test", "count")
    put("split.text_overlap", len(tr_tx & te_tx), "ft_train∩ft_test", "count")


# ========== (2) MODEL base + LoRA trên held-out (chạy analyzer THẬT) ==========
def eval_model(adapter):
    an = VietnameseSentimentAnalyzer(adapter=adapter)
    return [an.predict(r["text"])[0] for r in test]


def model_metrics(preds, prefix, source):
    y = [r["label"] for r in test]
    put(f"{prefix}.acc", pct(sum(p == t for p, t in zip(preds, y)), len(y)), source, "percent")
    for src, tag in (("vsfc_test", "vsfc"), ("anotherpolarbear", "apb")):
        idx = [j for j, r in enumerate(test) if r["source"] == src]
        put(f"{prefix}.acc_{tag}", pct(sum(preds[j] == y[j] for j in idx), len(idx)), source, "percent")
    cm = np.zeros((3, 3), int)
    for p, t in zip(preds, y):
        cm[LAB.index(t)][LAB.index(p)] += 1
    f1s = []
    for i, l in enumerate(LAB):
        tp = cm[i][i]; fp = int(cm[:, i].sum() - tp); fn = int(cm[i].sum() - tp)
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * p * r / (p + r) if p + r else 0.0
        f1s.append(f1)
        tg = {"Tiêu cực": "neg", "Tích cực": "pos", "Trung tính": "neu"}[l]
        put(f"{prefix}.f1_{tg}", f1, source, "ratio")
        put(f"{prefix}.p_{tg}", p, source, "ratio")
        put(f"{prefix}.r_{tg}", r, source, "ratio")
    put(f"{prefix}.macroF1", sum(f1s) / 3, source, "ratio")
    return preds


def preds_cache_key():
    parts = [str(os.path.getmtime(f"{OUT}/ft_test.jsonl"))]
    for f in ("adapter_model.safetensors", "adapter_config.json"):
        p = os.path.join(ADP, f)
        if os.path.exists(p):
            parts.append(str(os.path.getmtime(p)))
    return "|".join(parts)


if test:
    # cache preds theo mtime (adapter + test); đổi adapter/test -> tự chạy lại
    cache_fp = f"{OUT}/preds_cache.json"
    key = preds_cache_key()
    cache = json.load(open(cache_fp)) if os.path.exists(cache_fp) else {}
    if cache.get("key") == key and "base" in cache and "lora" in cache:
        base_p, lora_p = cache["base"], cache["lora"]
        print("dùng preds cache (adapter+test không đổi)", flush=True)
    else:
        base_p = eval_model("none")
        lora_p = eval_model(ADP)
        json.dump({"key": key, "base": base_p, "lora": lora_p}, open(cache_fp, "w"))
    model_metrics(base_p, "base", "analyzer(adapter=none) trên ft_test")
    model_metrics(lora_p, "lora", "analyzer(adapter=lora_clean_v1) trên ft_test")
    y = [r["label"] for r in test]
    b = sum(1 for bp, lp, t in zip(base_p, lora_p, y) if bp != t and lp == t)
    c = sum(1 for bp, lp, t in zip(base_p, lora_p, y) if bp == t and lp != t)
    n = b + c
    p_two = 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, k) for k in range(min(b, c) + 1)) / 2 ** n)
    put("mcnemar.b", b, "paired base vs lora", "count")
    put("mcnemar.c", c, "paired base vs lora", "count")
    put("mcnemar.net", b - c, "paired base vs lora", "count")
    put("mcnemar.p", p_two, "McNemar exact 2 phía", "float")


# ========== (3) LÀM SẠCH NHÃN (2-LLM) ==========
cn = jl("cleaned_neutral.jsonl")
if cn:
    r = [x for x in cn if x["new"]]
    n = len(r)
    put("clean.neu_total", n, "cleaned_neutral.jsonl", "count")
    put("clean.neu_stay_pct", pct(sum(1 for x in r if x["new"] == "Trung tính"), n), "cleaned_neutral.jsonl", "percent")
    put("clean.neu_neg_pct", pct(sum(1 for x in r if x["new"] == "Tiêu cực"), n), "cleaned_neutral.jsonl", "percent")
    put("clean.neu_pos_pct", pct(sum(1 for x in r if x["new"] == "Tích cực"), n), "cleaned_neutral.jsonl", "percent")
    put("clean.neu_noise_pct", pct(sum(1 for x in r if x["new"] != "Trung tính"), n), "cleaned_neutral.jsonl", "percent")

ap = jl("relabel_apb_posneg.jsonl")
if ap:
    r = [x for x in ap if x["new"]]
    n = len(r)
    put("clean.apb_pn_total", n, "relabel_apb_posneg.jsonl", "count")
    put("clean.apb_pn_consensus_pct", pct(sum(1 for x in r if x["new"] == x["old"]), n), "relabel_apb_posneg.jsonl", "percent")
    put("clean.apb_pn_contam_pct", pct(sum(1 for x in r if x["new"] != x["old"]), n), "relabel_apb_posneg.jsonl", "percent")
    for old, tag in (("Tích cực", "pos"), ("Tiêu cực", "neg")):
        ss = [x for x in r if x["old"] == old]
        m = sum(1 for x in ss if x["new"] == old)
        put(f"clean.apb_{tag}star_match_pct", pct(m, len(ss)), "relabel_apb_posneg.jsonl", "percent")
        put(f"clean.apb_{tag}star_contam_pct", pct(len(ss) - m, len(ss)), "relabel_apb_posneg.jsonl", "percent")

qa = jl("qwen_adjudicate.jsonl")
if qa:
    r = [x for x in qa if x["qwen"]]
    n = len(r)
    put("clean.qwen_n", n, "qwen_adjudicate.jsonl", "count")
    put("clean.qwen_agree_gemma_pct", pct(sum(1 for x in r if x["qwen"] == x["gemma"]), n), "qwen_adjudicate.jsonl", "percent")
    put("clean.qwen_backs_star_pct", pct(sum(1 for x in r if x["qwen"] == x["star"]), n), "qwen_adjudicate.jsonl", "percent")
    put("clean.qwen_drop_pct", pct(sum(1 for x in r if x["qwen"] != x["gemma"] and x["qwen"] != x["star"]), n), "qwen_adjudicate.jsonl", "percent")

ce = None
try:
    ce = json.load(open(f"{OUT}/clean_eval.json"))
except Exception:
    pass
if ce:
    gold = ce["gold_clean"]
    put("gold.clean_n", len(gold), "clean_eval.json", "count")
    put("gold.neu_fraction_pct", pct(sum(1 for v2 in gold.values() if v2 == "Trung tính"), len(gold)),
        "clean_eval.json gold_clean", "percent")
    for k, v in (ce.get("stat") or {}).items():
        put(f"gold.stat.{k}", v, "clean_eval.json (build_gold_clean)", "count")


# ========== (4) SỐ trong HTML report ==========
# Section 04/05 (bảng gold + confusion): base = pred Tier-1 service (sent_results_tier1)
#   — ĐÚNG nguồn đã sinh số công bố. Calibration (sec 06): cần XÁC SUẤT -> phobert_probs.
rows = jl("sent_bench_10k.jsonl")
t1 = jl("sent_results_tier1.jsonl")
probs = jl("phobert_probs.jsonl")
pb = {r["id"]: r for r in probs} if probs else {}
t1pred = {r["id"]: r["pred"] for r in t1} if t1 else {}
def argmax3(d): return max(((d["p_neg"], "Tiêu cực"), (d["p_pos"], "Tích cực"), (d["p_neu"], "Trung tính")))[1]
tpa = lambda i: t1pred.get(i)  # noqa: E731  base pred = Tier-1 service


def macro_and_bacc(g, predof):
    ids = [i for i in g if predof(i) is not None]
    f1s = []
    for lab in LAB:
        tp = sum(1 for i in ids if g[i] == lab and predof(i) == lab)
        fp = sum(1 for i in ids if g[i] != lab and predof(i) == lab)
        fn = sum(1 for i in ids if g[i] == lab and predof(i) != lab)
        p = tp / (tp + fp) if tp + fp else 0
        r = tp / (tp + fn) if tp + fn else 0
        f1s.append(2 * p * r / (p + r) if p + r else 0)
    bids = [i for i in ids if g[i] != "Trung tính"]
    return sum(f1s) / 3, 100.0 * sum(predof(i) == g[i] for i in bids) / len(bids)


if rows:
    put("data.total_n", len(rows), "sent_bench_10k.jsonl", "count")
if rows and t1pred:
    gd = {r["id"]: r["gold"] for r in rows}
    dids = [i for i in gd if tpa(i) is not None]
    put("old.acc_dirty_10k", pct(sum(tpa(i) == gd[i] for i in dids), len(dids)),
        "sent_bench_10k gold vs Tier-1 pred", "percent")
    mf, ba = macro_and_bacc(gd, tpa)
    put("old.macroF1", mf, "dirty 10k, Tier-1", "ratio"); put("old.bacc", ba, "dirty 10k binary", "percent")
if ce and t1pred:
    gold = ce["gold_clean"]
    gids = [i for i in gold if tpa(i) is not None]
    put("clean.argmax_acc", pct(sum(tpa(i) == gold[i] for i in gids), len(gids)),
        "gold_clean vs Tier-1 pred", "percent")
    mf, ba = macro_and_bacc(gold, tpa)
    put("clean.macroF1_full", mf, "gold_clean, Tier-1", "ratio"); put("clean.bacc", ba, "gold_clean binary", "percent")
    # binary pos/neg khi model KHÔNG né neutral: gold!=neu & pred!=neu
    bidset = [i for i in gids if gold[i] != "Trung tính" and tpa(i) != "Trung tính"]
    put("clean.binary_posneg_acc", pct(sum(tpa(i) == gold[i] for i in bidset), len(bidset)),
        "gold_clean non-neu & pred non-neu", "percent")
    put("clean.binary_posneg_n", len(bidset), "gold_clean non-neu & pred non-neu", "count")
    # confusion full gold_clean (base = Tier-1)
    cm = {a: {b: 0 for b in LAB} for a in LAB}
    for i in gids:
        cm[gold[i]][tpa(i)] += 1
    pred_neu = sum(cm[a]["Trung tính"] for a in LAB)
    put("clean.base_pred_neu_total", pred_neu, "gold_clean confusion (Tier-1)", "count")
    put("clean.base_neu_correct", cm["Trung tính"]["Trung tính"], "gold_clean confusion (Tier-1)", "count")
    put("clean.base_neu_precision", (cm["Trung tính"]["Trung tính"] / pred_neu) if pred_neu else 0.0,
        "gold_clean confusion (Tier-1)", "ratio")
    put("clean.base_cm_neg_neg", cm["Tiêu cực"]["Tiêu cực"], "gold_clean confusion (Tier-1)", "count")
    put("clean.base_cm_pos_pos", cm["Tích cực"]["Tích cực"], "gold_clean confusion (Tier-1)", "count")
    put("clean.base_neu_dumped", cm["Tiêu cực"]["Trung tính"] + cm["Tích cực"]["Trung tính"],
        "Tier-1: neg+pos bị dồn sang neutral", "count")
    # gold_strict + section-04 STRICT row (cùng nguồn Tier-1)
    relabel_ids = {x["id"] for x in (qa or []) if x["qwen"] and x["qwen"] == x["gemma"]}
    gold_strict = {i: gold[i] for i in gold if i not in relabel_ids}  # strict = clean trừ ca relabel-text
    put("gold.strict_n", len(gold_strict), "gold_clean trừ apb_relabel_text", "count")
    sids = [i for i in gold_strict if tpa(i) is not None]
    put("clean.strict_argmax_acc", pct(sum(tpa(i) == gold_strict[i] for i in sids), len(sids)),
        "gold_strict Tier-1", "percent")
    mf, ba = macro_and_bacc(gold_strict, tpa)
    put("strict.macroF1", mf, "gold_strict, Tier-1", "ratio"); put("strict.bacc", ba, "gold_strict binary", "percent")

# ---- calibration (section 06): base xác suất = phobert_probs ----
if ce and pb:
    gold = ce["gold_clean"]
    relabel_ids = {x["id"] for x in (qa or []) if x["qwen"] and x["qwen"] == x["gemma"]}
    gold_strict = {i: gold[i] for i in gold if i not in relabel_ids}

    def cal_acc(g, tau):
        ids = [i for i in g if i in pb and pb[i].get("pred")]
        cor = 0
        for i in ids:
            d = pb[i]
            p = "Trung tính" if d["p_neu"] >= tau else ("Tiêu cực" if d["p_neg"] >= d["p_pos"] else "Tích cực")
            cor += (p == g[i])
        return 100.0 * cor / len(ids)

    taus = [t / 100 for t in range(34, 101)]
    put("cal.clean_max", max(cal_acc(gold, t) for t in taus), "quét τ trên gold_clean (phobert)", "percent")
    put("cal.strict_max", max(cal_acc(gold_strict, t) for t in taus), "quét τ trên gold_strict (phobert)", "percent")
    put("cal.strict_at_060", cal_acc(gold_strict, 0.60), "gold_strict τ=0.60 (phobert)", "percent")
    CT_CLEAN = [.34, .40, .45, .50, .55, .60, .65, .70, .75, .80, .85, .90]
    CT_STRICT = [.34, .50, .60, .70, .80, .85, .90]
    curves = {"clean": {"x": CT_CLEAN, "y": [round(cal_acc(gold, t), 1) for t in CT_CLEAN]},
              "strict": {"x": CT_STRICT, "y": [round(cal_acc(gold_strict, t), 1) for t in CT_STRICT]}}
    json.dump(curves, open(f"{OUT}/cal_curves.json", "w"))
    print("cal_curves:", json.dumps(curves))

# ========== (5) STT + latency + pipeline ceiling (từ artifact; SRH nặng nên không chạy lại) ==========
try:
    sa = json.load(open(f"{OUT}/stt_audit.json"))
    nb = sum(sa["bands"].values())
    put("stt.corpus_wer_pct", 100.0 * sa["corpus_wer"], "stt_audit.json (SRH 7794 audio)", "percent")
    put("stt.corpus_cer_pct", 100.0 * sa["corpus_cer"], "stt_audit.json (SRH 7794 audio)", "percent")
    put("stt.mean_pct", 100.0 * sa["per_sample_mean"], "stt_audit.json", "percent")
    put("stt.median_pct", 100.0 * sa["per_sample_median"], "stt_audit.json", "percent")
    put("stt.halluc_pct", 100.0 * sa["halluc_n"] / nb, "stt_audit.json halluc_n/7794", "percent")
except Exception:
    pass
try:
    rc = json.load(open(f"{OUT}/stt_refcheck.json"))
    put("stt.sub_only_pct", 100.0 * rc["sub_only_ref_ok"], "stt_refcheck.json", "percent")
    put("stt.trunc_pct", 100.0 * rc["trunc_pct"], "stt_refcheck.json", "percent")
except Exception:
    pass
try:
    lat = json.load(open(f"{OUT}/latency_clean_summary.json"))
    put("stt.rtf_med", lat["rtf_med"], "latency_clean_summary.json", "float")
except Exception:
    pass

# ========== (6) THAM SỐ LoRA (config-derived, xác định) ==========
try:
    from transformers import AutoModelForSequenceClassification
    from peft import LoraConfig, get_peft_model, TaskType
    _b = AutoModelForSequenceClassification.from_pretrained("wonrax/phobert-base-vietnamese-sentiment")
    _cfg = LoraConfig(task_type=TaskType.SEQ_CLS, r=16, lora_alpha=32, lora_dropout=0.1,
                      target_modules=["query", "key", "value"], modules_to_save=["classifier"])
    _m = get_peft_model(_b, _cfg)
    _tr, _tot = _m.get_nb_trainable_parameters()
    put("lora.trainable_m", _tr / 1e6, "get_peft_model(r16 a32 qkv+classifier)", "float")
    put("lora.trainable_pct", 100.0 * _tr / _tot, "get_peft_model(r16 a32 qkv+classifier)", "ratio")
except Exception as e:  # noqa: BLE001
    print(f"[warn] không tính được trainable params: {e}")

json.dump(V, open(f"{OUT}/verified_metrics.json", "w"), ensure_ascii=False, indent=2)
print(f"verified {len(V)} metrics -> {OUT}/verified_metrics.json")
for k in sorted(V):
    x = V[k]["value"]
    print(f"  {k:34s} = {x:.3f}" if isinstance(x, float) else f"  {k:34s} = {x}")
