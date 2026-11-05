"""Controlled validation that the audio chord route beats note-based on a mix.

GuitarSet cannot show this -- it is solo guitar with no bass. This script
synthesises a *known* 4-bar progression (C - Am - F - G) as a full mix: a bass
line, a sustained chord pad and a melody. It then compares the two chord
backends against the known ground truth:

  * note-based, fed ONLY the melody notes -- the realistic case where the AMT
    either cannot pull the low bass / harmony pad out of a dense mix, or the
    input is just a lead line. Should fail.
  * note-based, fed the FULL transcript (bass + pad + melody) -- the best case
    for the note engine. Should succeed (the contrast shows the gap is the
    *missing bass*, not the algorithm).
  * audio-based, fed the full mix -- should recover the progression because the
    chromagram hears the bass directly, independent of transcription.

This proves the mechanism. A real-song run is the final confirmation.
"""
from __future__ import annotations

import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from models import Note
from analysis import _chord_timeline, _build_bars
from chord_audio import recognize_chords
from experiments.eval_guitarset import parse_chord

SR = 22050
BAR_DUR = 2.0
N_BARS = 4


def midi_to_hz(m: int) -> float:
    return 440.0 * 2.0 ** ((m - 69) / 12.0)


def synth_note(freq: float, dur: float, gain: float, sr: int = SR) -> np.ndarray:
    """A simple harmonic-rich tone with a short attack / release."""
    n = int(dur * sr)
    t = np.arange(n) / sr
    env = np.ones(n)
    atk = int(0.01 * sr)
    rel = int(0.05 * sr)
    env[:atk] = np.linspace(0, 1, atk)
    if n > rel:
        env[-rel:] = np.linspace(1, 0, rel)
    out = np.zeros(n)
    for k, amp in enumerate((1.0, 0.5, 0.3, 0.15), start=1):
        out += amp * np.sin(2 * np.pi * freq * k * t)
    return gain * env * out


# Each bar: (midi, start_sec, dur_sec, gain) per sounding note. The melody is a
# fixed motif (E5 G5 A5 G5) repeated every bar so it does NOT spell the chord --
# this is the realistic case where the transcript carries no harmonic cue and
# only the audio (bass + pad) reveals the progression.
# Progression C - Am - F - G, 2 beats per bar, 4 bars.
PROG = [
    {   # bar 0: C major
        "bass": [(36, 0.0, 2.0, 0.9)],
        "pad":  [(60, 0.0, 2.0, 0.25), (64, 0.0, 2.0, 0.25), (67, 0.0, 2.0, 0.25)],
        "mel":  [(76, 0.0, 0.5, 0.3), (79, 0.5, 0.5, 0.3), (81, 1.0, 0.5, 0.3),
                 (79, 1.5, 0.5, 0.3)],
    },
    {   # bar 1: A minor
        "bass": [(33, 2.0, 2.0, 0.9)],
        "pad":  [(57, 2.0, 2.0, 0.25), (60, 2.0, 2.0, 0.25), (64, 2.0, 2.0, 0.25)],
        "mel":  [(76, 2.0, 0.5, 0.3), (79, 2.5, 0.5, 0.3), (81, 3.0, 0.5, 0.3),
                 (79, 3.5, 0.5, 0.3)],
    },
    {   # bar 2: F major
        "bass": [(41, 4.0, 2.0, 0.9)],
        "pad":  [(53, 4.0, 2.0, 0.25), (57, 4.0, 2.0, 0.25), (60, 4.0, 2.0, 0.25)],
        "mel":  [(76, 4.0, 0.5, 0.3), (79, 4.5, 0.5, 0.3), (81, 5.0, 0.5, 0.3),
                 (79, 5.5, 0.5, 0.3)],
    },
    {   # bar 3: G major
        "bass": [(43, 6.0, 2.0, 0.9)],
        "pad":  [(55, 6.0, 2.0, 0.25), (59, 6.0, 2.0, 0.25), (62, 6.0, 2.0, 0.25)],
        "mel":  [(76, 6.0, 0.5, 0.3), (79, 6.5, 0.5, 0.3), (81, 7.0, 0.5, 0.3),
                 (79, 7.5, 0.5, 0.3)],
    },
]

GT_LABELS = ["C", "Am", "F", "G"]


def build_audio() -> np.ndarray:
    total = int(N_BARS * BAR_DUR * SR)
    buf = np.zeros(total)
    for bar in PROG:
        for role in ("bass", "pad", "mel"):
            for (m, start_s, dur_s, gain) in bar[role]:
                s = int(start_s * SR)
                e = s + int(dur_s * SR)
                e = min(e, total)
                if e <= s:
                    continue
                tone = synth_note(midi_to_hz(m), dur_s, gain)
                buf[s:e] += tone[: e - s]
    buf /= max(1.0, np.abs(buf).max())
    return buf


def notes_for(roles) -> list[Note]:
    out = []
    for bar in PROG:
        for role in roles:
            for (m, start_s, dur_s, _g) in bar[role]:
                out.append(Note(pitch=m, onset=start_s, duration=dur_s))
    return sorted(out, key=lambda n: n.onset)


def main() -> None:
    y = build_audio()
    bars = [(b * BAR_DUR, (b + 1) * BAR_DUR) for b in range(N_BARS)]

    # 1) note-based on MELODY ONLY (realistic AMT / lead-line case)
    nb_mel = _chord_timeline(notes_for(("mel",)), bars, allow_extensions=False)
    # 2) note-based on FULL transcript (best case for note engine)
    nb_full = _chord_timeline(notes_for(("bass", "pad", "mel")), bars,
                              allow_extensions=True)
    # 3) audio-based on the full mix
    au = recognize_chords(y, SR, bars)

    def _start(c):
        return c.start if hasattr(c, "start") else c[3]

    def _end(c):
        return c.end if hasattr(c, "end") else c[4]

    def _lab(c):
        return c.label if hasattr(c, "label") else c[0]

    def label_of(seg, b0, b1):
        # pick the chord active at the bar midpoint
        mid = 0.5 * (b0 + b1)
        active = [c for c in seg if _start(c) <= mid < _end(c)]
        if not active:
            active = [c for c in seg if _start(c) < b1 and _end(c) > b0]
        return _lab(active[-1]) if active else "N"

    print(f"{'bar':>3} {'GT':>4} | {'note(mel)':>9} {'note(full)':>10} "
          f"{'audio':>9}")
    print("-" * 48)
    nbm_ok = nbf_ok = au_ok = 0
    for b in range(N_BARS):
        b0, b1 = bars[b]
        g = parse_chord(GT_LABELS[b])
        l_nbm = label_of(nb_mel, b0, b1)
        l_nbf = label_of(nb_full, b0, b1)
        l_au = label_of(au, b0, b1)
        nbm_ok += (parse_chord(l_nbm) == g)
        nbf_ok += (parse_chord(l_nbf) == g)
        au_ok += (parse_chord(l_au) == g)
        print(f"{b+1:>3} {GT_LABELS[b]:>4} | {l_nbm:>9} {l_nbf:>10} {l_au:>9}")

    print("-" * 48)
    print(f"agreement vs GT:  note(melody-only) {nbm_ok}/{N_BARS}  "
          f"note(full) {nbf_ok}/{N_BARS}  audio(full mix) {au_ok}/{N_BARS}")


if __name__ == "__main__":
    main()
