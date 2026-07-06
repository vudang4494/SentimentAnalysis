"""Demo end-to-end pipeline STS: speech → STT (voice-bench) → Tier S (sentiment).

Cần 2 service đang chạy:
  1. STT:      cd ../voice-bench && venv/bin/uvicorn voicebench.service:app --port 8386
  2. Tier S:   .venv/bin/uvicorn api.service:app --port 8388

Chạy:  .venv/bin/python scripts/demo_sts_pipeline.py <file.wav> [file2.wav ...]
"""
import sys
import time

import requests

STT_URL = "http://localhost:8386/v1/asr"
SENTIMENT_URL = "http://localhost:8388/v1/sentiment"


def run(audio_path: str):
    t0 = time.perf_counter()
    with open(audio_path, "rb") as f:
        r = requests.post(STT_URL, files={"file": f}, timeout=120)
    r.raise_for_status()
    text = r.json()["text"]
    stt_ms = (time.perf_counter() - t0) * 1000

    t1 = time.perf_counter()
    r2 = requests.post(SENTIMENT_URL, json={"text": text}, timeout=30)
    r2.raise_for_status()
    senti = r2.json()
    tier_s_ms = (time.perf_counter() - t1) * 1000

    print(f"\n{audio_path}")
    print(f"  STT ({stt_ms:.0f}ms): {text!r}")
    print(f"  Tier S ({tier_s_ms:.0f}ms): {senti['label']} "
          f"(conf {senti['confidence']:.2%}) {senti['scores']}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    for path in sys.argv[1:]:
        run(path)
