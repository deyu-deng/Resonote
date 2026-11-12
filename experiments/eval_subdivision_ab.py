"""A/B the L4.5 beat-grid subdivision on the GuitarSet end-to-end eval.

Why: ``fingering._groups`` splits notes into simultaneous groups by onset, so
the grid resolution silently changes what the L6 Viterbi sees. An eighth grid
merges a rolled chord's slightly-offset notes into one group; the decoder then
forces them to share a hand position and forbids the same string. Measured on
GT notes alone, eighth quantisation drops string agreement 0.819 -> 0.707 and
sixteenths recover 0.791.

Each fixture gets its own notes cache so BOTH subdivisions consume the exact
same transcription -- subdivision is the only variable. Reports the four
"能弹" numbers plus rhythm-granularity stats, because a finer grid can make a
chart look busy even when it scores better.

Usage
-----
    python experiments/eval_subdivision_ab.py
    python experiments/eval_subdivision_ab.py --subdivisions 2 4 8
"""

import argparse
import glob
import json
import os
import statistics
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from eval_guitarset import run_one  # noqa: E402

CACHE_DIR = os.path.join(ROOT, "runs", "cache")
FIX = os.path.join(ROOT, "fixtures", "guitarset")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subdivisions", type=int, nargs="+", default=[2, 4])
    ap.add_argument("--amt", default="muscriptor")
    ap.add_argument("--json", default=None)
    a = ap.parse_args()

    os.makedirs(CACHE_DIR, exist_ok=True)
    names = sorted({
        os.path.basename(p)[:-len("_mic.wav")]
        for p in glob.glob(os.path.join(FIX, "audio", "*_mic.wav"))})

    rows = []
    for name in names:
        cache = os.path.join(CACHE_DIR, f"ab_{name}.notes.json")
        for sd in a.subdivisions:
            print(f"[A/B] {name} subdivision={sd} ...", flush=True)
            r = run_one(name, amt=a.amt, subdivision=sd, notes_cache=cache)
            rows.append(r)

    print()
    cols = ["name", "sd", "F1", "melF1", "finger%", "onset_ms",
            "chord%", "bpm"]
    print(" | ".join(f"{c:>24}" if c == "name" else f"{c:>9}" for c in cols))
    print("-" * 100)
    for r in rows:
        o = r["overall"]
        print(" | ".join([
            f"{r['name']:>24}", f"{r['subdivision']:>9}",
            f"{o['f1']:9.3f}", f"{r['melody']['f1']:9.3f}",
            f"{o['fingering_agreement']:9.3f}",
            f"{o['onset_err_median_ms']:9.1f}",
            f"{r['chord_agreement']:9.3f}",
            f"{r['tempo_pred']:9.1f}"]))

    print()
    for sd in a.subdivisions:
        subset = [r for r in rows if r["subdivision"] == sd]
        print(f"subdivision={sd}  mean F1 "
              f"{statistics.mean(r['overall']['f1'] for r in subset):.4f}"
              f"   mean finger% "
              f"{statistics.mean(r['overall']['fingering_agreement'] for r in subset):.4f}"
              f"   mean onset_ms "
              f"{statistics.mean(r['overall']['onset_err_median_ms'] for r in subset):.1f}"
              f"   mean chord% "
              f"{statistics.mean(r['chord_agreement'] for r in subset):.4f}")

    if a.json:
        with open(a.json, "w", encoding="utf-8") as f:
            json.dump(rows, f, indent=2, ensure_ascii=False)
        print(f"\nwrote {a.json}")


if __name__ == "__main__":
    main()
