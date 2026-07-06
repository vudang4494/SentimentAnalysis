"""Test nhanh (không cần model/torch): schema data + tính nhất quán nhãn.

Chuẩn nhãn của component này: đúng 3 nhãn tiếng Việt, thứ tự index theo
wonrax/phobert-base-vietnamese-sentiment (0=Tiêu cực, 1=Tích cực, 2=Trung tính).
Mọi dataset/script phải map về chuẩn này — test dưới đây khóa contract đó.
"""
import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
VALID_LABELS = {"Tiêu cực", "Tích cực", "Trung tính"}


def _load_json(rel):
    # File data huấn luyện là tùy chọn (đã dọn sau tái cấu trúc) — skip rõ ràng
    # nếu vắng, nhưng KHI CÓ vẫn khóa schema (không im lặng bỏ qua).
    p = ROOT / rel
    if not p.exists():
        pytest.skip(f"thiếu {rel} (data đã dời) — bỏ qua kiểm schema")
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def test_test_cases_schema():
    cases = _load_json("data/test_cases.json")
    assert len(cases) >= 10
    ids = [c["id"] for c in cases]
    assert len(ids) == len(set(ids)), "id trùng trong test_cases.json"
    for c in cases:
        assert c["text"].strip(), f"text rỗng ở id={c['id']}"
        assert c["expected_label"] in VALID_LABELS, (
            f"nhãn lạ '{c['expected_label']}' ở id={c['id']}")


def test_train_data_schema():
    rows = _load_json("data/train_data.json")
    for r in rows:
        assert r["text"].strip()
        assert r["label"] in VALID_LABELS


def test_label_map_khop_analyzer():
    """LABEL_MAP trong train_grand_lora phải khớp thứ tự labels của analyzer
    (đọc từ source để không phải import torch trong test)."""
    ana_src = (ROOT / "core/sentiment_analyzer.py").read_text(encoding="utf-8")
    m = re.search(r"self\.labels\s*=\s*\[([^\]]+)\]", ana_src)
    assert m, "không tìm thấy self.labels trong sentiment_analyzer.py"
    analyzer_order = [s.strip().strip('"').strip("'") for s in m.group(1).split(",")]

    train_src = (ROOT / "scripts/training/train_grand_lora.py").read_text(encoding="utf-8")
    label_map = dict(re.findall(r'"(Tiêu cực|Tích cực|Trung tính)":\s*(\d)', train_src))
    assert label_map, "không tìm thấy LABEL_MAP trong train_grand_lora.py"
    for label, idx in label_map.items():
        assert analyzer_order[int(idx)] == label, (
            f"LABEL_MAP train ({label}={idx}) lệch với thứ tự labels của analyzer "
            f"{analyzer_order} — nhãn dự đoán sẽ sai hàng loạt")


def test_adapter_config_dung_base_model():
    """Adapter LoRA (nếu có) phải fine-tune từ đúng base model mà analyzer load."""
    cfg_path = ROOT / "models/fine_tuned_lora/adapter_config.json"
    if not cfg_path.exists():
        return  # chưa train adapter — analyzer dùng base model, hợp lệ
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    ana_src = (ROOT / "core/sentiment_analyzer.py").read_text(encoding="utf-8")
    assert cfg["base_model_name_or_path"] in ana_src, (
        "adapter train từ base model khác với model analyzer đang load")
