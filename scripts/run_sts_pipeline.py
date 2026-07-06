"""CLI chạy luồng STS đầy đủ: file ghi âm → STT → text chuẩn → sentiment.

Yêu cầu: voice-bench service (/v1/asr) đang chạy — mặc định http://127.0.0.1:8386.
  Bật ASR:  cd ../voice-bench && venv/bin/uvicorn voicebench.service:app --port 8386

Chạy (trong .venv của SentimentAnalysis):
  .venv/bin/python scripts/run_sts_pipeline.py <audio.wav>
  .venv/bin/python scripts/run_sts_pipeline.py <audio.wav> --adapter auto   # profile LoRA
  .venv/bin/python scripts/run_sts_pipeline.py <audio.wav> --hybrid         # bật Tier 2 Ollama
  .venv/bin/python scripts/run_sts_pipeline.py <audio.wav> --json           # in JSON thô
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from core.sts_pipeline import STSPipeline  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description="STS pipeline: audio → STT → sentiment")
    ap.add_argument("audio", help="đường dẫn file ghi âm (wav/mp3/m4a/...)")
    ap.add_argument("--asr-url", default=None,
                    help="base URL voice-bench service (mặc định env STS_ASR_URL hoặc :8386)")
    ap.add_argument("--adapter", default=None,
                    help="profile sentiment: none (base, mặc định) | auto | <path adapter>")
    ap.add_argument("--hybrid", action="store_true",
                    help="bật Tier 2 (Ollama) cho ca khó — cần ollama chạy local")
    ap.add_argument("--json", action="store_true", help="in JSON thô")
    args = ap.parse_args()

    router = None
    if args.hybrid:
        from core.hybrid_pipeline import HybridSentimentRouter
        router = HybridSentimentRouter()

    pipe = STSPipeline(asr_url=args.asr_url, adapter=args.adapter, router=router)
    try:
        res = pipe.analyze_audio(args.audio)
    except Exception as e:  # noqa: BLE001 — báo lỗi gọn cho người dùng CLI
        print(f"[LỖI] {type(e).__name__}: {e}", file=sys.stderr)
        if "Connection" in str(e) or "connect" in str(e).lower():
            print("  → voice-bench /v1/asr có đang chạy ở "
                  f"{pipe.asr_url} không? Xem hướng dẫn đầu file.", file=sys.stderr)
        sys.exit(1)

    if args.json:
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return

    s = res["sentiment"]
    lat = res["latency"]
    print("── STS pipeline ─────────────────────────────")
    print(f"Audio      : {res['audio'].get('path')} "
          f"({res['audio'].get('duration_s', '?')}s)")
    print(f"STT (thô)  : {res['asr']['text_raw']!r}  [{res['asr'].get('engine')}]")
    print(f"Text chuẩn : {res['text']['normalized']!r}")
    print(f"Cảm xúc    : {s['label']}  (conf {s.get('confidence', 0):.1%})  [{s.get('tier')}]")
    if s.get("scores"):
        chi_tiet = "  ".join(f"{k} {v:.0%}" for k, v in s["scores"].items())
        print(f"Chi tiết   : {chi_tiet}")
    if s.get("reasoning"):
        print(f"Suy luận   : {s['reasoning']}")
    print(f"Latency    : STT {lat['asr_s']}s + sentiment {lat['sentiment_ms']}ms "
          f"= {lat['total_s']}s")


if __name__ == "__main__":
    main()
