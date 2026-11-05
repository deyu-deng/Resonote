"""Real-song A/B validation of the two chord backends on 陶喆 - Melody.

We compare chord timelines produced by:
  * "note-based"  -- chords inferred from the AMT transcript (default)
  * "chord-audio" -- chords inferred from the waveform chromagram (librosa)

Both backends share the same audio-driven beat grid, so the ONLY difference
is where the chord label comes from. The point of the exercise is to show
whether the audio path recovers bass/harmony that the transcript misses --
which is exactly the gap the synthetic test exposed (4/4 vs 0/4).

No ground truth for a commercial song, so we report both timelines verbatim
plus a qualitative read; we do NOT compute an auto score.
"""
import os
import sys
import numpy as np
import soundfile as sf

sys.path.insert(0, os.getcwd())

from pipeline import transcribe_audio, _load_for_beats
from analysis import analyze

SRC = "fixtures/audio/陶喆 - Melody.mp3"
LIMIT = 60.0  # seconds to validate (verse+chorus)
TMP_WAV = "/tmp/melody_clip.wav"
CACHE = "/tmp/melody_clip_notes.json"


def clip():
    y, sr = sf.read(SRC, dtype="float32", always_2d=True)
    y = y.mean(axis=1)
    n = int(LIMIT * sr)
    y = y[:n]
    sf.write(TMP_WAV, y, sr)
    return sr


def load_cache(path):
    import json
    if not os.path.exists(path):
        return None
    try:
        with open(path) as f:
            data = json.load(f)
        from models import Note
        return [Note(pitch=n["pitch"], onset=n["onset"],
                     duration=n["duration"], velocity=n.get("velocity", 80))
                for n in data]
    except Exception as e:
        print("[cache] read failed:", e)
        return None


def save_cache(path, notes):
    import json
    with open(path, "w") as f:
        json.dump([{"pitch": n.pitch, "onset": n.onset,
                    "duration": n.duration, "velocity": n.velocity}
                   for n in notes], f)


def main():
    sr = clip()
    print(f"[clip] wrote {TMP_WAV} ({LIMIT:.0f}s @ {sr})")

    notes = load_cache(CACHE)
    if notes is None:
        print("[transcribe] running AMT on clip ...")
        notes = transcribe_audio(TMP_WAV, use_separation=True, amt="auto")
        save_cache(CACHE, notes)
        print(f"[transcribe] {len(notes)} notes")
    else:
        print(f"[cache] {len(notes)} notes from {CACHE}")

    audio, audio_sr = _load_for_beats(TMP_WAV)

    print("\n=== note-based ===")
    a_nb = analyze(notes, audio=audio, sr=audio_sr, backend="note-based")
    print(f"tempo={a_nb.tempo:.1f}  key={a_nb.key}  backend={a_nb.backend}")
    for c in a_nb.chords:
        print(f"  {c.start:6.2f}-{c.end:6.2f}  {c.label:7s}")

    print("\n=== chord-audio ===")
    a_au = analyze(notes, audio=audio, sr=audio_sr, backend="chord-audio")
    print(f"tempo={a_au.tempo:.1f}  key={a_au.key}  backend={a_au.backend}")
    for c in a_au.chords:
        print(f"  {c.start:6.2f}-{c.end:6.2f}  {c.label:7s}")

    # --- where do they differ? ---
    print("\n=== diff (note-based vs chord-audio) ===")
    nb = {(round(c.start, 2), round(c.end, 2)): c.label for c in a_nb.chords}
    au = {(round(c.start, 2), round(c.end, 2)): c.label for c in a_au.chords}
    all_keys = sorted(set(nb) | set(au))
    diff = 0
    for k in all_keys:
        l_nb, l_au = nb.get(k, "-"), au.get(k, "-")
        mark = "" if l_nb == l_au else "  <-- differ"
        if l_nb != l_au:
            diff += 1
        print(f"  {k[0]:6.2f}-{k[1]:6.2f}  nb={l_nb:7s} au={l_au:7s}{mark}")
    print(f"\nsegments: nb={len(a_nb.chords)} au={len(a_au.chords)} "
          f"differing={diff}")


if __name__ == "__main__":
    main()
