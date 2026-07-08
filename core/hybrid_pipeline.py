"""Hybrid router 2 tầng cho sentiment tiếng Việt (tối ưu cấu trúc + latency).

Luồng (đúng thiết kế): text → Tier 1 PhoBERT (nhanh ~30ms). Nếu confidence >=
threshold (mặc định 95%) → chốt luôn (fast track ~95% lưu lượng). Nếu < threshold
→ Tier 2 LLM Ollama (gemma4:e4b) suy luận CoT cho ca khó (teencode, mỉa mai).

Tối ưu latency ở Tier 2 (chặn trên chi phí đường chậm):
- `analyzer` INJECT được → dùng CHUNG model đã load của service, KHÔNG nạp lần 2.
  Mặc định lazy theo env SENTIMENT_ADAPTER (=none=base, khớp product).
- `keep_alive` giữ gemma4:e4b thường trú trong Ollama (tránh reload sau idle).
- `num_predict` chặn độ dài sinh (CoT không lê thê) → bounded worst-case.
- timeout ngắn + fallback THÔNG MINH: lỗi/quá giờ thì trả nhãn PhoBERT (Tier 1)
  đã có, KHÔNG trả mù "Trung tính".
- Nhồi score PhoBERT vào prompt làm prior → LLM quyết đoán hơn, suy luận ngắn hơn.
"""
import os
import re
import time

import requests

_OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434")


class HybridSentimentRouter:
    def __init__(self, confidence_threshold=0.95, llm_model_name="gemma4:e4b",
                 analyzer=None, timeout_s=20.0, keep_alive="10m", num_predict=64):
        self.threshold = confidence_threshold
        self.default_llm_model = llm_model_name
        self.timeout_s = timeout_s
        self.keep_alive = keep_alive
        self.num_predict = num_predict
        if analyzer is not None:
            # Dùng chung Tier 1 đã load (service warm sẵn) — không nạp model lần 2.
            self.fast_tracker = analyzer
        else:
            from core.sentiment_analyzer import VietnameseSentimentAnalyzer
            # Khớp product: mặc định BASE (adapter grand-v2 sập e-commerce).
            adapter = os.environ.get("SENTIMENT_ADAPTER", "none")
            print("Khởi tạo Tier 1: PhoBERT Classifier (Fast Track)...")
            self.fast_tracker = VietnameseSentimentAnalyzer(adapter=adapter)
        print(f"Hybrid Router sẵn sàng. Ngưỡng: {self.threshold:.0%} | "
              f"LLM: {self.default_llm_model} | keep_alive={self.keep_alive}")

    def warm_llm(self):
        """Nạp trước gemma vào RAM (num_predict=1) để request Tier 2 đầu không dính
        cold-load. Best-effort — Ollama chưa chạy thì bỏ qua, per-request có fallback."""
        try:
            requests.post(f"{_OLLAMA_URL}/api/generate", timeout=self.timeout_s, json={
                "model": self.default_llm_model, "prompt": "ok", "stream": False,
                "keep_alive": self.keep_alive, "options": {"num_predict": 1},
            })
            print(f"[Hybrid] đã warm LLM {self.default_llm_model}")
        except Exception as e:  # noqa: BLE001
            print(f"[Hybrid] warm LLM bỏ qua (Ollama chưa sẵn): {e}")

    def predict(self, text: str):
        """Định tuyến Tier 1 → (nếu thiếu tin cậy) Tier 2."""
        start_time = time.perf_counter()
        label, conf, scores = self.fast_tracker.predict(text)
        tier1_time = (time.perf_counter() - start_time) * 1000  # ms

        if conf is None or conf >= self.threshold:
            return {
                "text": text, "label": label, "confidence": conf,
                "scores": scores, "tier": "Tier 1 (PhoBERT)",
                "latency_ms": round(tier1_time, 1),
                "reasoning": "Confidence cao — chốt Tier 1, xử lý siêu tốc.",
            }
        # Đường chậm: Tier 2 LLM. Truyền nhãn Tier 1 để fallback thông minh.
        llm_start = time.perf_counter()
        llm_result = self._call_llm(text, scores, tier1_label=label)
        llm_time = (time.perf_counter() - llm_start) * 1000
        return {
            "text": text, "label": llm_result["label"], "confidence": conf,
            "scores": scores,
            "tier": f"Tier 2 (Ollama: {self.default_llm_model})",
            "latency_ms": round(tier1_time + llm_time, 1),
            "reasoning": llm_result["reasoning"],
        }

    # 3 nhãn hợp lệ — dò trực tiếp trong output (khớp cả "Nhãn: X" lẫn "X" trần).
    _LABELS = ("Tiêu cực", "Tích cực", "Trung tính")

    def _call_llm(self, text: str, phobert_scores: dict, model_name=None,
                  tier1_label=None) -> dict:
        """Gọi Ollama generate — prompt NGẮN GỌN đòi trả thẳng nhãn (KHÔNG bắt CoT
        <think> lê thê: gemma4:e4b với prompt CoT sinh 256 token rỗng ~9s; prompt
        trực tiếp ~600ms, nhanh 15×). Nhồi score PhoBERT làm prior. Lỗi/không parse
        được → fallback nhãn Tier 1 (informed), KHÔNG mù "Trung tính"."""
        target_model = model_name or self.default_llm_model
        hint = ""
        if phobert_scores:
            hint = "Mô hình nhanh dự đoán (tham khảo): " + ", ".join(
                f"{k} {v*100:.0f}%" for k, v in phobert_scores.items()) + ". "
        prompt = (
            "Phân loại cảm xúc câu tiếng Việt sau (hiểu cả lóng, teencode, mỉa mai) "
            "thành đúng MỘT nhãn: Tiêu cực, Tích cực, hoặc Trung tính.\n"
            f'Câu: "{text}"\n'
            f"{hint}Chỉ trả về nhãn, không giải thích."
        )
        safe = tier1_label or "Trung tính"  # fallback informed
        try:
            resp = requests.post(f"{_OLLAMA_URL}/api/generate", timeout=self.timeout_s, json={
                "model": target_model, "prompt": prompt, "stream": False,
                "keep_alive": self.keep_alive,
                "options": {"temperature": 0.1, "num_predict": self.num_predict},
            })
            resp.raise_for_status()
            body = resp.json()
            # Model reasoning tách "thinking" riêng → gộp cả 2 field khi dò nhãn.
            out = (body.get("response") or "") + " " + (body.get("thinking") or "")
            found = None
            for lab in self._LABELS:
                if re.search(lab, out, re.IGNORECASE):
                    found = lab
                    break
            if found:
                return {"label": found, "reasoning": "LLM chốt trực tiếp.",
                        "raw_output": out.strip()}
            return {"label": safe, "raw_output": out.strip(),
                    "reasoning": "LLM không trả nhãn hợp lệ — giữ nhãn Tier 1."}
        except Exception as e:  # noqa: BLE001
            print(f"[Ollama Error] {e} — fallback nhãn Tier 1: {safe}")
            return {"label": safe, "reasoning": f"LLM lỗi ({e}); giữ nhãn Tier 1."}


if __name__ == "__main__":
    router = HybridSentimentRouter()
    print(router.predict("Test warm up"))
