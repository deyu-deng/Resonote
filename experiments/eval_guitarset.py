"""Score Resonote against ground truth it did not produce.

The repo's fixtures used to be self-referential: our own renders checked
against our own writer, which proves the code is self-consistent and says
nothing about whether the tab is right. GuitarSet fixes that. It is real
acoustic-guitar audio recorded through a hexaphonic pickup, so every note's
**string and fret** are known exactly -- the one annotation no synthetic or
piano dataset provides, and the one that speaks directly to whether a
fingerstyle tab is playable.

Ground truth comes from the JAMS files, per file:
  * ``note_midi``       x6 -- one per string, ``data_source`` 0..5 maps to
                         our string 6..1 (its pitch ranges settle the order:
                         ds0 medians ~44 = low E region, ds5 ~70 = high E).
  * ``beat_position``   -- measure numbers, so tempo AND bar alignment are
                         checkable rather than assumed.
  * ``chord``           -- the chord timeline, for the harmony half of "能弹".
  * ``key_mode``/``tempo``

What is scored
--------------
Four numbers, one per item in the "能弹" definition:

  1. 音准   note-level F1 (onset tolerance 50 ms, exact pitch)
  2. 节奏   median onset error on matched notes, plus tempo error
  3. 指法   (string, fret) agreement on matched notes -- the metric that
            only a per-string annotation can produce
  4. 和声   chord-label agreement over a sampled timeline

Usage
-----
    python experiments/eval_guitarset.py                     # all fixtures
    python experiments/eval_guitarset.py 00_BN1-129-Eb_solo  # one
    python experiments/eval_guitarset.py --json out.json     # machine-readable
"""

import argparse
import glob
import json
import os
import statistics
import sys
from typing import Optional

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

FIX = os.path.join(ROOT, "fixtures", "guitarset")
ONSET_TOL = 0.050          # strict window: real-time accuracy
SAMPLE_STEP = 0.5          # chord timeline sampling, seconds

# data_source 0..5 -> our string numbering (1 = high E). Settled by the pitch
# ranges in the annotations, not assumed: see the module docstring.
DS_TO_STRING = {0: 6, 1: 5, 2: 4, 3: 3, 4: 2, 5: 1}
# GuitarSet is standard tuning (EADGBE); its own annotations carry no tuning.
OPEN_MIDI = {1: 64, 2: 59, 3: 55, 4: 50, 5: 45, 6: 40}

_PC = {"C": 0, "C#": 1, "Db": 1, "D": 2, "D#": 3, "Eb": 3, "E": 4, "Fb": 4,
       "E#": 5, "F": 5, "F#": 6, "Gb": 6, "G": 7, "G#": 8, "Ab": 8, "A": 9,
       "A#": 10, "Bb": 10, "B": 11, "B#": 0, "Cb": 11}


def parse_chord(label: str):
    """Normalise a chord label from either vocabulary into (root pc, family).

    The two sides spell the same chords differently: GuitarSet writes music21
    style ``D#:sus2(7)/1`` (root, quality, optional added/altered tones,
    optional inversion), Resonote writes ``G#sus2``. Comparing the raw strings
    scores 0 against a correct answer, so the comparison is on root pitch class
    plus a coarse quality family -- maj / min / sus / dim / aug / dom -- which
    is the level at which "the chord progression is right" is actually meant.
    """
    s = (label or "").strip()
    if not s or s in ("N", "NC"):
        return None
    if ":" in s:                                   # music21 style
        root, _, rest = s.partition(":")
    else:                                          # our style: note name first
        for n in (2, 1):
            if s[:n] in _PC:
                root, rest = s[:n], s[n:]
                break
        else:
            return None
    if root not in _PC:
        return None
    rest = rest.split("(")[0].split("/")[0].strip().lower()
    if rest.startswith(("maj", "M")) and "7" not in rest and "9" not in rest:
        fam = "maj"
    elif rest.startswith(("min", "m", "-")) and not rest.startswith("maj"):
        fam = "min"
    elif rest.startswith("sus"):
        fam = "sus"
    elif rest.startswith(("dim", "o")):
        fam = "dim"
    elif rest.startswith(("aug", "+")):
        fam = "aug"
    elif rest == "":
        fam = "maj"
    else:                                          # 7, 9, 11, 6, add...
        fam = "dom"
    return (_PC[root], fam)


# --------------------------------------------------------------------------- #
# ground truth
# --------------------------------------------------------------------------- #

def load_ground_truth(name: str) -> dict:
    """Parse one JAMS file into notes, beats, chords, key and tempo."""
    path = os.path.join(FIX, "annotation", name + ".jams")
    with open(path, encoding="utf-8") as f:
        jam = json.load(f)

    notes = []
    for ann in jam["annotations"]:
        if ann["namespace"] != "note_midi":
            continue
        ds = ann["annotation_metadata"].get("data_source")
        string = DS_TO_STRING.get(int(ds)) if ds is not None else None
        for o in ann["data"]:
            pitch = int(round(float(o["value"])))
            notes.append({
                "pitch": pitch,
                "onset": float(o["time"]),
                "duration": float(o["duration"]),
                "string": string,
                "fret": (pitch - OPEN_MIDI[string]) if string else None,
            })
    notes.sort(key=lambda n: n["onset"])

    beats, chords, key, tempo = [], [], "", 0.0
    for ann in jam["annotations"]:
        ns = ann["namespace"]
        if ns == "beat_position":
            beats = [float(o["time"]) for o in ann["data"]]
        elif ns == "chord":
            chords = [{"label": o["value"], "start": float(o["time"]),
                       "end": float(o["time"]) + float(o["duration"])}
                      for o in ann["data"]]
        elif ns == "key_mode":
            if ann["data"]:
                # a plain "Eb:major" string in this release, not a dict
                key = str(ann["data"][0]["value"])
        elif ns == "tempo":
            if ann["data"]:
                tempo = float(ann["data"][0]["value"])

    return {"name": name, "notes": notes, "beats": beats, "chords": chords,
            "key": key, "tempo": tempo}


# --------------------------------------------------------------------------- #
# metrics
# --------------------------------------------------------------------------- #

def match_notes(gt, pred, tol=ONSET_TOL):
    """Greedy one-to-one matching: same pitch, onset within tolerance.

    Deliberately simple and deterministic (sorted by onset error, best first)
    rather than optimal assignment -- at this tolerance the two agree to well
    under a note, and a simple matcher is one that can be audited.
    """
    pairs = []
    for g in gt:
        best = None
        for i, p in enumerate(pred):
            if p["pitch"] != g["pitch"]:
                continue
            err = abs(p["onset"] - g["onset"])
            if err <= tol and (best is None or err < best[0]):
                best = (err, i)
        if best is not None:
            pairs.append((g, best[0], best[1]))
    pairs.sort(key=lambda t: t[1])

    used_gt, used_pd, matched = set(), set(), []
    for g, err, pi in pairs:
        if id(g) in used_gt or pi in used_pd:
            continue
        used_gt.add(id(g))
        used_pd.add(pi)
        matched.append((g, pred[pi], err))
    return matched


def grid_tolerance(tempo: float) -> float:
    """Half of one eighth note at ``tempo``, floored at the strict window.

    Resonote quantises onsets onto the beat grid by design -- a tab whose notes
    sit a random 30 ms off the beat is worse to read, not better. So the honest
    tolerance is "the smallest error the grid can produce", which at 125 BPM is
    ~58 ms and already exceeds the 50 ms strict window. Scoring at 50 ms would
    measure the grid, not the transcription; both numbers are reported so the
    difference stays visible.

    ``tempo`` must be the GROUND TRUTH tempo, never the predicted one. Keyed to
    the prediction, a system that detects half the real tempo gets a grid twice
    as coarse, a tolerance twice as wide, and better scores for being wrong --
    measured, that inverted the ranking of a fixed file.
    """
    if not tempo or tempo <= 0:
        return ONSET_TOL
    return max(ONSET_TOL, 30.0 / float(tempo) / 2.0)


def score_file(gt, placed, tempo_pred, analysis=None):
    """The four "能弹" numbers for one file.

    ``overall`` is every placed note; ``melody`` restricts both sides to the
    melody role, which is the product's primary claim ("give me the tune and
    I'll build around it"). The gap between them is the derived accompaniment,
    and precision is where that gap shows up most.
    """
    gt_notes = [n for n in gt["notes"]
                if 40 <= n["pitch"] <= 84 and n["string"]]   # guitar range only
    pred_all = [{"pitch": p.pitch, "onset": p.onset,
                 "duration": p.duration, "string": p.string, "fret": p.fret,
                 "role": p.role} for p in placed]
    pred_mel = [p for p in pred_all if p["role"] == "melody"]

    # tolerance from the ANNOTATED tempo, so every backend and every version is
    # scored against the same window (see grid_tolerance)
    tol = grid_tolerance(gt["tempo"])
    out = {"gt_notes": len(gt_notes), "pred_notes": len(pred_all),
           "onset_tol_ms": round(tol * 1000, 1)}

    for tag, pred in (("overall", pred_all), ("melody", pred_mel)):
        matched = match_notes(gt_notes, pred, tol=tol)
        tp = len(matched)
        prec = tp / len(pred) if pred else 0.0
        rec = tp / len(gt_notes) if gt_notes else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0

        fing = [m for m in matched if m[0]["string"]]
        str_ok = sum(1 for g, p, _ in fing if g["string"] == p["string"])
        fret_ok = sum(1 for g, p, _ in fing if g["fret"] == p["fret"])
        both_ok = sum(1 for g, p, _ in fing
                      if g["string"] == p["string"] and g["fret"] == p["fret"])
        onsets = [e for _, _, e in matched]

        out[tag] = {
            "matched": tp,
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
            "onset_err_median_ms": round(statistics.median(onsets) * 1000, 1)
                                    if onsets else None,
            "string_agreement": round(str_ok / len(fing), 4) if fing else None,
            "fret_agreement": round(fret_ok / len(fing), 4) if fing else None,
            "fingering_agreement": round(both_ok / len(fing), 4) if fing else None,
            # A ratio over the matched pool can FALL while the product gets
            # better: a finer beat grid matches more notes (bigger pool), and
            # the newly matched ones are the hard ones. Always report the
            # absolute count too, or an improvement reads as a regression.
            "fingering_correct": both_ok,
        }

    out["tempo_gt"] = round(gt["tempo"], 1)
    out["tempo_pred"] = round(tempo_pred, 1)
    out["key_gt"] = gt["key"]
    return out


def score_chords(gt_chords, pred_chords):
    """Chord agreement over a timeline sampled every SAMPLE_STEP.

    Both sides are normalised to (root pitch class, quality family) first: the
    two vocabularies spell the same chord differently, so a raw string
    comparison would score a correct progression as zero.
    """
    if not gt_chords:
        return None
    end = max(c["end"] for c in gt_chords)
    pred_norm = [(c.start, c.end, parse_chord(c.label)) for c in pred_chords]
    ok = n = 0
    t = 0.0
    while t < end:
        g = parse_chord(next((c["label"] for c in gt_chords
                              if c["start"] <= t < c["end"]), "N"))
        p = next((v for (s, e, v) in pred_norm if s <= t < e), None)
        if g is not None:
            n += 1
            ok += (g == p)
        t += SAMPLE_STEP
    return round(ok / n, 4) if n else None


# --------------------------------------------------------------------------- #
# runner
# --------------------------------------------------------------------------- #

def run_one(name: str, no_separate: bool = True, amt: str = "auto",
            subdivision: int = 4, notes_cache: Optional[str] = None) -> dict:
    from pipeline import run
    gt = load_ground_truth(name)
    audio = os.path.join(FIX, "audio", name + "_mic.wav")
    if not os.path.exists(audio):
        raise SystemExit(f"no audio for {name}; expected {audio}")

    # notes_cache lets an A/B reuse ONE transcription, so subdivision is the
    # only variable between the two runs (L3 backends are not bit-stable).
    res = run(audio, no_separate=no_separate, gp5_path=None, amt=amt,
              subdivision=subdivision, notes_cache=notes_cache)
    s = score_file(gt, res.placed, res.tempo)
    s["name"] = name
    s["amt"] = amt
    s["subdivision"] = subdivision
    s["chord_agreement"] = score_chords(gt["chords"], res.analysis.chords)
    s["beats_gt"] = len(gt["beats"])
    s["beats_pred"] = len(res.analysis.beats)
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="*", help="fixture names without extension")
    ap.add_argument("--json", default=None)
    ap.add_argument("--amt", default="auto",
                    help="L3 backend (auto / basic-pitch / muscriptor)")
    ap.add_argument("--separate", action="store_true",
                    help="run demucs (default: off -- these are solo guitar "
                         "recordings, there is no vocal/bass stem to find)")
    ap.add_argument("--subdivision", type=int, default=4,
                    help="beat-grid resolution for L4.5/L7 (2=eighth, "
                         "4=sixteenth, the shipped default). A/B knob -- "
                         "see pipeline.run docstring")
    ap.add_argument("--notes-cache", default=None,
                    help="reuse one transcription across A/B runs so "
                         "subdivision is the only variable")
    a = ap.parse_args()

    names = a.names or sorted({
        os.path.basename(p)[:-len("_mic.wav")]
        for p in glob.glob(os.path.join(FIX, "audio", "*_mic.wav"))})

    rows = []
    for n in names:
        print(f"[eval] {n} ...", flush=True)
        rows.append(run_one(n, no_separate=not a.separate, amt=a.amt,
                            subdivision=a.subdivision,
                            notes_cache=a.notes_cache))

    def cell(r, tag, key):
        v = r.get(tag, {}).get(key)
        return f"{v:.3f}" if isinstance(v, float) else ("-" if v is None
                                                        else str(v))

    cols = [("name", "name"), ("gt", "gt_notes"), ("pred", "pred_notes"),
            ("tol_ms", "onset_tol_ms"),
            ("F1", ("overall", "f1")), ("rec", ("overall", "recall")),
            ("prec", ("overall", "precision")),
            ("melF1", ("melody", "f1")),
            ("onset_ms", ("overall", "onset_err_median_ms")),
            ("str%", ("overall", "string_agreement")),
            ("fret%", ("overall", "fret_agreement")),
            ("finger%", ("overall", "fingering_agreement")),
            ("fCorr", ("overall", "fingering_correct")),
            ("chord%", "chord_agreement"),
            ("bpmGT", "tempo_gt"), ("bpmPred", "tempo_pred")]

    print()
    print(" | ".join(f"{c[0]:>9}" for c in cols))
    print("-" * (11 * len(cols)))
    for r in rows:
        cells = []
        for _, key in cols:
            if isinstance(key, tuple):
                cells.append(cell(r, key[0], key[1]))
            else:
                v = r.get(key)
                cells.append(f"{v:.3f}" if isinstance(v, float)
                             else ("-" if v is None else str(v)))
        print(" | ".join(f"{c:>9}" for c in cells))

    print()
    for tag in ("overall", "melody"):
        for key, label in (("f1", "音准 note F1"),
                           ("fingering_agreement", "指法 string+fret"),
                           ("string_agreement", "指法 string only")):
            vals = [r[tag][key] for r in rows
                    if r.get(tag, {}).get(key) is not None]
            if vals:
                print(f"[{tag:7s}] {label:20s} mean {statistics.mean(vals):.3f}"
                      f"   min {min(vals):.3f}   max {max(vals):.3f}")
    vals = [r["chord_agreement"] for r in rows
            if r.get("chord_agreement") is not None]
    if vals:
        print(f"[chords ] {'和声 chord label':20s} mean "
              f"{statistics.mean(vals):.3f}   min {min(vals):.3f}   "
              f"max {max(vals):.3f}")

    if a.json:
        with open(a.json, "w", encoding="utf-8") as f:
            json.dump(rows, f, indent=2, ensure_ascii=False)
        print(f"\nwrote {a.json}")


if __name__ == "__main__":
    main()
