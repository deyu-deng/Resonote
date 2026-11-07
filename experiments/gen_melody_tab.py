"""Generate the six-line tablature for 陶喆 - Melody using the LATEST pipeline.

Cuts the first ~90s of the real song (full mix: bass + harmony), runs the
whole L1->L8 stack (now defaulting to the audio chord recogniser), and writes:
  - a .gp5  (open in Guitar Pro / TabView)
  - an HTML preview (alphaTab six-line render)
  - a WAV audio preview (rendered from the arranged tab)
  - prints the ASCII six-line tab to stdout for a quick look
"""
from __future__ import annotations
import os, sys

import soundfile as sf
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

SRC = os.path.join(ROOT, "fixtures", "audio", "陶喆 - Melody.mp3")
SECS = 90
OUT_DIR = os.path.join(ROOT, "output", "melody")
CACHE = os.path.join(OUT_DIR, "notes_cache.json")
CLIP = os.path.join(OUT_DIR, "melody_clip.wav")


def make_clip() -> None:
    os.makedirs(OUT_DIR, exist_ok=True)
    # Rewriting the clip on every run bumps its mtime, which invalidates the
    # notes cache (load_notes_cache compares source_mtime) and forces a fresh
    # 3-minute transcription. Only write it when it is missing or wrong.
    if os.path.exists(CLIP):
        try:
            info = sf.info(CLIP)
            if abs(info.duration - SECS) < 0.01:
                print(f"[clip] reusing {CLIP} ({info.duration:.1f}s)")
                return
        except Exception:
            pass
    data, sr = sf.read(SRC, dtype="float32", always_2d=True)
    n = int(SECS * sr)
    clip = data[:n].mean(axis=1)
    sf.write(CLIP, clip, sr)
    print(f"[clip] wrote {SECS}s clip @ {sr}Hz -> {CLIP}")


def main() -> None:
    make_clip()
    from pipeline import run
    res = run(
        CLIP,
        gp5_path=os.path.join(OUT_DIR, "melody.gp5"),
        html_path=os.path.join(OUT_DIR, "melody.html"),
        wav_path=os.path.join(OUT_DIR, "melody_preview.wav"),
        notes_cache=CACHE,
        title="Melody (陶喆)",
    )
    print("=" * 72)
    print("ANALYSIS SUMMARY")
    print("=" * 72)
    print(res.summary)
    print()
    print(f"tempo={res.tempo:.1f}  key={res.key}  roles={res.role_counts}")
    print(f"techniques marked: {res.technique_count}")
    print()
    print("=" * 72)
    print("ASCII SIX-LINE TAB (first bars)")
    print("=" * 72)
    print(res.ascii_tab)
    print()
    print(f"[done] gp5  -> {os.path.join(OUT_DIR, 'melody.gp5')}")
    print(f"[done] html -> {os.path.join(OUT_DIR, 'melody.html')}")
    print(f"[done] wav  -> {os.path.join(OUT_DIR, 'melody_preview.wav')}")


if __name__ == "__main__":
    main()
