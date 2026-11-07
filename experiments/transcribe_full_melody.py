"""Transcribe the FULL 陶喆 - Melody.mp3 (269s) once and cache the notes.

The 90s clip we used so far was only a preview. This produces the real input
for the complete fingerstyle score, plus a mono wav of the whole song for the
beat grid and the audio chord recogniser.
"""
from __future__ import annotations

import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

SRC = os.path.join(ROOT, "fixtures", "audio", "陶喆 - Melody.mp3")
OUT_DIR = os.path.join(ROOT, "output", "melody")
FULL_WAV = os.path.join(OUT_DIR, "melody_full.wav")
NOTES_JSON = os.path.join(OUT_DIR, "notes_full.json")


def main() -> None:
    import soundfile as sf
    from transcribe import transcribe_audio
    from pipeline import _notes_to_json

    os.makedirs(OUT_DIR, exist_ok=True)
    data, sr = sf.read(SRC, dtype="float32", always_2d=True)
    mono = data.mean(axis=1)
    sf.write(FULL_WAV, mono, sr)
    print(f"[audio] {len(mono)/sr:.1f}s @ {sr}Hz -> {FULL_WAV}", flush=True)

    t = time.time()
    notes = transcribe_audio(SRC, amt="muscriptor")
    print(f"[L3] {len(notes)} notes in {time.time()-t:.1f}s", flush=True)
    payload = {"source": os.path.basename(SRC), "amt": "muscriptor",
               "count": len(notes), "notes": _notes_to_json(notes)}
    with open(NOTES_JSON, "w", encoding="utf-8") as f:
        json.dump(payload, f)
    print(f"[done] {NOTES_JSON}", flush=True)


if __name__ == "__main__":
    main()
