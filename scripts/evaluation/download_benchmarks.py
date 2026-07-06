"""Tải + đóng băng bộ benchmark chuẩn cho sentiment (S1).

Nguồn (xem ATTRIBUTIONS.md):
1. UIT-VSFC official (uitnlp/vietnamese_students_feedback) — split chuẩn academic
   train/validation/test; nhãn gốc 0=negative, 1=neutral, 2=positive (assert
   bằng phân bố đã biết trước khi map sang nhãn VN của product).
2. E-commerce (anotherpolarbear/vietnamese-sentiment-analysis, MIT) — chỉ có
   split train (1-5 sao); cắt lát test đóng băng 1000 câu KHÔNG trùng text với
   data adapter ĐÃ TRAIN (grand_sentiment_dataset.csv) — held-out khỏi grand
   mix, cùng nguồn nên là in-domain, không phải OOD.

LƯU Ý NHIỄM: grand mix cũ trộn cả UIT-VSFC test split vào train pool, nên
benchmark trên uit_vsfc_test PHẢI đo overlap với grand csv (benchmark_std.py
tự làm việc này và báo cả số full lẫn số clean-subset).

Deterministic: không RNG — chọn lát e-commerce bằng sort theo sha1(text).
Output: data/benchmarks/*.csv + checksums.sha256. File đã tồn tại thì bỏ qua
(đóng băng — muốn làm lại phải xóa tay).
"""
import hashlib
import io
import os
import unicodedata
import urllib.request

import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
OUT_DIR = os.path.join(ROOT, "data", "benchmarks")

VSFC_PARQUET = ("https://huggingface.co/api/datasets/uitnlp/"
                "vietnamese_students_feedback/parquet/default/{split}/0.parquet")
# Phân bố nhãn train đã biết (đối chiếu mirror tridm/UIT-VSFC): dùng để ASSERT
# mapping id->nhãn trước khi tin — sai phân bố nghĩa là schema đã đổi.
VSFC_TRAIN_DIST = {0: 5325, 1: 458, 2: 5643}  # 0=neg, 1=neu, 2=pos
VSFC_LABELS = {0: "Tiêu cực", 1: "Trung tính", 2: "Tích cực"}

ECOM_PARQUET = ("https://huggingface.co/api/datasets/anotherpolarbear/"
                "vietnamese-sentiment-analysis/parquet/default/train/0.parquet")
ECOM_TEST_N = 1000


def norm_text(t: str) -> str:
    """Chuẩn hoá để so trùng text giữa các nguồn (NFC + lower + gộp space)."""
    return " ".join(unicodedata.normalize("NFC", str(t)).lower().split())


def fetch_parquet(url: str) -> pd.DataFrame:
    print(f"  tải {url}")
    with urllib.request.urlopen(url, timeout=120) as r:
        return pd.read_parquet(io.BytesIO(r.read()))


def build_vsfc():
    for split in ["train", "validation", "test"]:
        out = os.path.join(OUT_DIR, f"uit_vsfc_{split}.csv")
        if os.path.exists(out):
            print(f"  {out} đã có — giữ nguyên (đóng băng)")
            continue
        df = fetch_parquet(VSFC_PARQUET.format(split=split))
        assert {"sentence", "sentiment"} <= set(df.columns), df.columns
        if split == "train":
            dist = df["sentiment"].value_counts().to_dict()
            assert dist == VSFC_TRAIN_DIST, (
                f"Phân bố nhãn VSFC train {dist} != kỳ vọng {VSFC_TRAIN_DIST} "
                "— mapping 0/1/2 có thể đã đổi, DỪNG thay vì map bừa")
        out_df = pd.DataFrame({
            "text": df["sentence"].astype(str),
            "label": df["sentiment"].map(VSFC_LABELS),
        })
        assert out_df["label"].notna().all()
        out_df.to_csv(out, index=False, encoding="utf-8")
        print(f"  -> {out}: {len(out_df)} câu, {out_df['label'].value_counts().to_dict()}")


def build_ecom_test():
    out = os.path.join(OUT_DIR, "ecommerce_test_v1.csv")
    if os.path.exists(out):
        print(f"  {out} đã có — giữ nguyên (đóng băng)")
        return
    df = fetch_parquet(ECOM_PARQUET)
    assert {"comment", "label"} <= set(df.columns), df.columns

    def map_star(star):
        if star in (1, 2):
            return "Tiêu cực"
        if star == 3:
            return "Trung tính"
        return "Tích cực"

    df["text"] = df["comment"].astype(str)
    df["mapped"] = df["label"].map(map_star)
    df["key"] = df["text"].map(norm_text)

    # Anti-join với data adapter đã train (grand mix) — KHÔNG anti-join với
    # vietnamese_sentiment_standard.csv vì đó là dump toàn bộ nguồn (anti-join
    # với nó thì còn 0 câu — mọi row đều "đã tải" nhưng chỉ row trong grand
    # mix mới thực sự được train).
    used = set()
    p = os.path.join(ROOT, "data", "grand_sentiment_dataset.csv")
    if os.path.exists(p):
        used = set(pd.read_csv(p)["text"].map(norm_text))
    before = len(df)
    df = df[~df["key"].isin(used)].drop_duplicates(subset="key")
    print(f"  anti-join: {before} -> {len(df)} câu không dính data train")

    # Chọn deterministic: sort theo sha1(text), lấy đều mỗi nhãn
    df["h"] = df["key"].map(lambda t: hashlib.sha1(t.encode()).hexdigest())
    per_label = ECOM_TEST_N // 3
    parts = []
    for lbl in ["Tiêu cực", "Trung tính", "Tích cực"]:
        sub = df[df["mapped"] == lbl].sort_values("h")
        take = min(per_label, len(sub))
        if take < per_label:
            print(f"  (nhãn {lbl} chỉ còn {take} câu sau anti-join)")
        parts.append(sub.head(take))
    out_df = pd.concat(parts)[["text", "mapped"]].rename(columns={"mapped": "label"})
    out_df.to_csv(out, index=False, encoding="utf-8")
    print(f"  -> {out}: {len(out_df)} câu, {out_df['label'].value_counts().to_dict()}")


def write_checksums():
    lines = []
    for f in sorted(os.listdir(OUT_DIR)):
        if f.endswith(".csv"):
            h = hashlib.sha256(open(os.path.join(OUT_DIR, f), "rb").read()).hexdigest()
            lines.append(f"{h}  {f}")
    with open(os.path.join(OUT_DIR, "checksums.sha256"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"  checksums.sha256: {len(lines)} file")


if __name__ == "__main__":
    os.makedirs(OUT_DIR, exist_ok=True)
    print("[1/3] UIT-VSFC official (3 splits)...")
    build_vsfc()
    print("[2/3] E-commerce test slice (MIT, anti-join chống leakage)...")
    build_ecom_test()
    print("[3/3] Checksums...")
    write_checksums()
    print("XONG — data/benchmarks/ sẵn sàng cho benchmark_std.py")
