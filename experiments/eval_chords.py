"""Chord-only diagnostic — isolates L4 harmony quality from transcription noise.

The end-to-end eval (eval_guitarset.py) runs the *whole* pipeline, so a low
chord_agreement could mean either (a) the transcription is too sparse to reveal
harmony, or (b) the chord estimator itself is weak. This script separates the
two by feeding GuitarSet's *ground-truth notes* straight into the note-based
analysis path — no AMT, no demucs — and scoring the resulting chord timeline.

Two note feeds per file:

* ``full``  — every transcribed string (what a dense mix / comp track gives).
* ``mono``  — only the top note in each ~120 ms window, simulating a solo
              fingerstyle recording whose melody line the AMT caught but whose
              inner voices it dropped. This is the hard case the product must
              survive (its headline promise is "give me the tune, I build around
              it").

Usage:
    python experiments/eval_chords.py                # all 6 fixtures
    python experiments/eval_chords.py 05_BN3-119-G_solo
"""

import glob
import os
import statistics
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from models import Note
import analysis
from experiments.eval_guitarset import (load_ground_truth, parse_chord,
                                        score_chords)

FIX = os.path.join(ROOT, "fixtures", "guitarset")


def _to_notes(gt):
    return [Note(pitch=n["pitch"], onset=n["onset"], duration=n["duration"])
            for n in gt["notes"]]


def _mono(notes, win=0.12):
    """Keep only the highest note inside each sliding window — a melody line.

    Two notes within ``win`` seconds are treated as concurrent; among them the
    higher pitch survives (a melody sits above any inner voice the AMT dropped).
    """
    notes = sorted(notes, key=lambda n: (n.onset, -n.pitch))
    merged = []
    for n in notes:
        if merged and abs(merged[-1].onset - n.onset) < win:
            if n.pitch > merged[-1].pitch:
                merged[-1] = n
        else:
            merged.append(n)
    return merged


def _analyze(notes):
    return analysis.analyze(notes, audio=None, backend="note-based")


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="*")
    a = ap.parse_args()

    names = a.names or sorted(
        os.path.basename(p)[:-len("_mic.wav")]
        for p in glob.glob(os.path.join(FIX, "audio", "*_mic.wav")))

    for mode in ("full", "mono"):
        print(f"\n===== note feed: {mode} =====")
        print(f"{'name':24} {'chord%':>8}   GT-vocab (top)")
        allv = []
        for name in names:
            gt = load_ground_truth(name)
            notes = _to_notes(gt)
            if mode == "mono":
                notes = _mono(notes)
            res = _analyze(notes)
            ca = score_chords(gt["chords"], res.chords)
            allv.append(ca)
            vocab = sorted({parse_chord(c.label) for c in res.chords
                            if parse_chord(c.label)})
            print(f"{name:24} {('-' if ca is None else f'{ca:.3f}'):>8}   "
                  f"n_pred={len(res.chords)} vocab={len(vocab)}")
        vals = [v for v in allv if v is not None]
        print(f"{'MEAN':24} {statistics.mean(vals):.3f}")
        print("GT chords sample:",
              [c["label"] for c in gt["chords"][:6]])


if __name__ == "__main__":
    main()
