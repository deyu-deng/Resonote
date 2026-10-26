"""Score a fingering model on GuitarSet's own notes.

This is the L6 measurement, deliberately taken with the transcription taken
out of the picture: the model is handed the exact notes the player played and
is asked only where to put them. Whatever it scores here is the ceiling the
pipeline can reach -- ``experiments/eval_guitarset.py`` measures how much of
that ceiling survives contact with real audio.

Usage
-----
    python experiments/eval_fingering.py                 # both models, test split
    python experiments/eval_fingering.py --split train
    python experiments/eval_fingering.py --json out.json
    python experiments/eval_fingering.py --record        # pin the shipped weights
"""

import argparse
import os
import statistics
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np                                            # noqa: E402

from fingering_data import load_all                            # noqa: E402
from fingering import decode, DEFAULT_WEIGHTS                  # noqa: E402
from models import Note                                        # noqa: E402


class _N:
    """The only thing the decoder reads from a note."""
    __slots__ = ("pitch", "onset", "duration")

    def __init__(self, pitch, onset, duration):
        self.pitch, self.onset, self.duration = pitch, onset, duration


def score(items, weights=None, label=""):
    w = DEFAULT_WEIGHTS if weights is None else weights
    per = []
    for it in items:
        notes = [_N(n["pitch"], n["onset"], max(n["duration"], 1e-3))
                 for n in it["notes"]]
        pos = decode(notes, w)
        ok = sum(1 for n, (s, f) in zip(it["notes"], pos)
                 if n["string"] == s)
        per.append((ok / len(it["notes"]), len(it["notes"])))
    tot = sum(n for _, n in per)
    acc = sum(a * n for a, n in per) / tot
    print(f"{label:>12s}  string agreement {acc:.4f}   "
          f"({tot} notes, {len(per)} excerpts)")
    return acc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test", choices=["test", "train", "all"])
    ap.add_argument("--json", default=None)
    ap.add_argument("--record", action="store_true",
                    help="write fingering_weights.json from the weights that "
                         "actually ship (fingering.DEFAULT_WEIGHTS), with the "
                         "score they measured. train_fingering.py writes the "
                         "same file from its own run, so without this the file "
                         "records a training run that is not the shipped model")
    a = ap.parse_args()

    items = load_all(a.split)
    print(f"split: {a.split}  ({len(items)} excerpts)")
    acc = score(items, label="fingering")
    if a.record:
        import json
        import fingering as F
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                            "fingering_weights.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"features": F.FEATURES,
                       "weights": [round(float(x), 4)
                                   for x in F.DEFAULT_WEIGHTS],
                       "split": a.split,
                       "excerpts": len(items),
                       "string_agreement": round(acc, 4),
                       "note": "the vector fingering.DEFAULT_WEIGHTS ships, "
                               "scored on the split named here; written by "
                               "eval_fingering.py --record, not by training"},
                      f, indent=2)
        print(f"wrote {path}")
    if a.json:
        import json
        with open(a.json, "w", encoding="utf-8") as f:
            json.dump({"split": a.split, "string_agreement": acc}, f, indent=2)


if __name__ == "__main__":
    main()
