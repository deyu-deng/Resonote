"""Quantify MUSICALITY (texture), not accuracy.

The existing eval measures pitch F1, chord agreement, string accuracy and
tempo -- all of which can be perfect while the arrangement still sounds like a
machine holding down block chords. Before changing L5 we need a number that
can tell us whether a change made the texture more like a human fingerstyle
performance, otherwise "more musical" is just an opinion.

Reference = GuitarSet JAMS ground truth (a human playing fingerstyle guitar).
Subject   = what Resonote's L4->L5->L6 chain actually puts on the page for a
            real full-mix song (default: the cached 陶喆 - Melody transcription).

The two are different songs, so these are STYLE statistics (style-independent
by construction), not a note-for-note comparison. Every metric has a plain
English definition in DEFINITIONS and is printed with the reference mean so a
future change can be judged against it.

Usage:
    python experiments/eval_musicality.py
    python experiments/eval_musicality.py --compare      # delta vs saved baseline
    python experiments/eval_musicality.py --ref-limit 40 # quicker reference pass
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import statistics
import sys
from collections import Counter
from types import SimpleNamespace

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from experiments.eval_guitarset import load_ground_truth

FIX = os.path.join(ROOT, "fixtures", "guitarset", "annotation")
DEFAULT_CACHE = os.path.join(ROOT, "output", "melody", "notes_full.json")
DEFAULT_WAV = os.path.join(ROOT, "output", "melody", "melody_full.wav")
DEFAULT_JSON = os.path.join(ROOT, "experiments", "musicality_baseline.json")

DEFINITIONS = {
    "notes_per_beat": "notes / beats; overall density",
    "chord_ratio": "fraction of onset groups holding 2+ simultaneous notes "
                   "(block-chord-ness; human fingerstyle interleaves voices)",
    "mean_simultaneous": "mean notes per onset group",
    "silence_ratio": "fraction of eighth-note slots with no attack (breathing room)",
    "ioi_entropy": "normalised entropy of quantised inter-onset intervals "
                   "(rhythmic variety; 0 = one repeated rhythm)",
    "long_note_ratio": "fraction of notes ringing longer than one beat",
    "cross_bar_ratio": "fraction of notes crossing a barline -- each one "
                       "becomes a <tie> and hence a long arc on the TAB staff",
    "bar_density_cv": "coefficient of variation of per-bar note counts "
                      "(phrase-level ebb and flow; 0 = perfectly flat)",
    "voice_overlap": "fraction of onset groups mixing 2+ roles (bass/harmony/"
                     "melody struck at the exact same instant); only defined "
                     "for the arranged output",
}

# Metrics where LOWER is expected to be closer to a human performance.
LOWER_IS_BETTER = {"chord_ratio", "mean_simultaneous", "long_note_ratio",
                   "cross_bar_ratio", "voice_overlap"}


def _as_dicts(notes):
    """Accept dicts or objects with .onset / .duration / .role."""
    out = []
    for n in notes:
        if isinstance(n, dict):
            out.append({"onset": float(n["onset"]),
                        "duration": float(n.get("duration", 0.0)),
                        "role": n.get("role")})
        else:
            out.append({"onset": float(n.onset),
                        "duration": float(n.duration),
                        "role": getattr(n, "role", None)})
    return out


def texture_metrics(notes, tempo: float) -> dict:
    """Style statistics for one performance. Pure function of a note list."""
    notes = sorted(_as_dicts(notes), key=lambda n: n["onset"])
    if not notes:
        return {k: 0.0 for k in DEFINITIONS}
    beat = 60.0 / float(tempo or 120.0)
    eighth = beat / 2.0
    bar = 4.0 * beat
    onsets = [n["onset"] for n in notes]
    total = max(onsets[-1] + max(n["duration"] for n in notes), beat)

    # Onset groups: attacks within 30 ms are one struck event. Keep INDICES
    # into the sorted note list so the roles can be looked up without
    # accidentally pairing a role with a different onset.
    groups, cur, last = [], [], None
    for i, t in enumerate(onsets):
        if last is None or t - last <= 0.030:
            cur.append(i)
        else:
            groups.append(cur)
            cur = [i]
        last = t
    groups.append(cur)
    sizes = [len(g) for g in groups]
    by_group = [{notes[i]["role"] for i in g if notes[i]["role"]}
                for g in groups]

    # Silence on an eighth grid.
    slots = {int(round(t / eighth)) for t in onsets}
    span = max(int(round(total / eighth)), 1)
    silence = 1.0 - len(slots) / span

    # Rhythmic variety: quantised IOIs, capped at 16 eighths.
    diffs = [max(1, min(16, int(round((b - a) / eighth))))
             for a, b in zip(onsets, onsets[1:])]
    hist = Counter(diffs)
    if diffs and len(hist) > 1:
        h = -sum((c / len(diffs)) * math.log(c / len(diffs))
                 for c in hist.values())
        entropy = h / math.log(len(hist))
    else:
        entropy = 0.0

    per_bar = Counter(int(t // bar) for t in onsets)
    vals = list(per_bar.values())
    cv = (statistics.pstdev(vals) / statistics.mean(vals)
          if len(vals) > 1 and statistics.mean(vals) else 0.0)

    return {
        "notes_per_beat": len(notes) / max(total / beat, 1.0),
        "chord_ratio": sum(1 for k in sizes if k >= 2) / len(sizes),
        "mean_simultaneous": len(notes) / len(groups),
        "silence_ratio": silence,
        "ioi_entropy": entropy,
        "long_note_ratio": sum(1 for n in notes if n["duration"] > beat) / len(notes),
        "cross_bar_ratio": sum(
            1 for n in notes
            if int(n["onset"] // bar) != int((n["onset"] + n["duration"] - 1e-6) // bar)
        ) / len(notes),
        "bar_density_cv": cv,
        "voice_overlap": (sum(1 for r in by_group if len(r) >= 2) / len(by_group)
                          if any(by_group) else 0.0),
    }


def reference_metrics(limit: int = 0) -> dict:
    """Human-performance distribution over GuitarSet JAMS annotations."""
    files = sorted(glob.glob(os.path.join(FIX, "*.jams")))
    if limit:
        files = files[:limit]
    if not files:
        raise RuntimeError(f"no JAMS under {FIX}")
    per_file = {}
    for path in files:
        name = os.path.splitext(os.path.basename(path))[0]
        gt = load_ground_truth(name)
        per_file[name] = texture_metrics(gt["notes"], float(gt["tempo"]))
    means = {k: statistics.mean(v[k] for v in per_file.values())
             for k in DEFINITIONS}
    spread = {k: (min(v[k] for v in per_file.values()),
                  max(v[k] for v in per_file.values()))
              for k in DEFINITIONS}
    # Keep the distribution summary, not 360 per-take rows: the takes are
    # reproducible from the JAMS fixtures by re-running this script, and a
    # 100 KB blob in git helps nobody read the baseline.
    return {"source": f"GuitarSet JAMS ground truth, {len(files)} takes",
            "n_takes": len(files), "mean": means, "range": spread}


def _analysis_for(raw, y, sr, wav: str, cache_path: str = ""):
    """L4 is expensive (beat tracking + CQT chroma over a full song) and does
    not depend on L5, so A/B-ing texture passes should not pay for it every
    time. Cache the AnalysisResult fields the arrangement actually reads,
    keyed to the waveform's mtime so a changed song invalidates it."""
    stamp = os.path.getmtime(wav)
    if cache_path and os.path.exists(cache_path):
        try:
            d = json.load(open(cache_path, encoding="utf-8"))
            if abs(d.get("source_mtime", -1) - stamp) < 1e-6:
                return SimpleNamespace(
                    tempo=d["tempo"], key=d["key"], beats=d["beats"],
                    downbeats=d.get("downbeats", []),
                    sections=[SimpleNamespace(**s) for s in d.get("sections", [])],
                    chords=[SimpleNamespace(**c) for c in d["chords"]],
                    backend=d.get("backend", "cached"),
                    grid_backend=d.get("grid_backend", "cached"))
        except (ValueError, KeyError, OSError):
            pass                       # a stale/corrupt cache is not fatal
    from analysis import analyze
    an = analyze(raw, audio=y, sr=sr)
    if cache_path:
        os.makedirs(os.path.dirname(cache_path) or ".", exist_ok=True)
        json.dump({
            "source_mtime": stamp,
            "tempo": an.tempo, "key": an.key, "beats": an.beats,
            "downbeats": list(getattr(an, "downbeats", [])),
            "sections": [{"label": s.label, "start": s.start, "end": s.end,
                          "bars": s.bars} for s in an.sections],
            "chords": [{"label": c.label, "root": c.root,
                        "quality": c.quality, "start": c.start, "end": c.end,
                        "confidence": c.confidence} for c in an.chords],
            "backend": an.backend, "grid_backend": an.grid_backend,
        }, open(cache_path, "w", encoding="utf-8"))
    return an


def subject_metrics(cache: str, wav: str, analysis_cache: str = "") -> dict:
    """Exactly what the current L4->L5->L6 chain puts on the page."""
    import soundfile as sf
    from models import Note
    from quantize import quantize_notes, quantize_placed
    from arrange import arrange

    payload = json.load(open(cache, encoding="utf-8"))
    raw = [Note(pitch=int(n["pitch"]), onset=float(n["onset"]),
                duration=float(n["duration"]),
                velocity=int(n.get("velocity", 100)),
                instrument=str(n.get("instrument", "")))
           for n in payload["notes"]]
    y, sr = sf.read(wav, dtype="float32", always_2d=True)
    y = y.mean(axis=1)
    an = _analysis_for(raw, y, sr, wav, analysis_cache)
    placed = quantize_placed(
        arrange(quantize_notes(raw, an, subdivision=2), analysis=an),
        an, subdivision=2)
    tempo = float(an.tempo)
    return {
        "source": f"Resonote full chain on {os.path.basename(cache)}",
        "notes": len(placed),
        "tempo": tempo,
        "key": an.key,
        "arranged": texture_metrics(placed, tempo),
        "transcription_input": texture_metrics(raw, tempo),
    }


def _fmt(v):
    return f"{v:.3f}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref-limit", type=int, default=0,
                    help="only use the first N JAMS files (0 = all)")
    ap.add_argument("--cache", default=DEFAULT_CACHE)
    ap.add_argument("--wav", default=DEFAULT_WAV)
    ap.add_argument("--json", default=DEFAULT_JSON)
    ap.add_argument("--analysis-cache", default=os.path.join(
        ROOT, "output", "melody", "analysis_full.json"),
        help="cache the (L5-independent) L4 result for fast texture A/B runs")
    ap.add_argument("--skip-reference", action="store_true",
                    help="reuse the reference numbers from the saved baseline")
    ap.add_argument("--compare", action="store_true",
                    help="also print the delta against a saved baseline")
    args = ap.parse_args()

    if args.skip_reference and os.path.exists(args.json):
        ref = json.load(open(args.json, encoding="utf-8"))["reference"]
    else:
        ref = reference_metrics(args.ref_limit)
    sub = subject_metrics(args.cache, args.wav, args.analysis_cache)

    print(f"reference : {ref['source']}")
    print(f"subject   : {sub['source']}  ({sub['notes']} notes, "
          f"{sub['tempo']:.1f} BPM, {sub['key']})")
    print()
    header = f"{'metric':<20} {'human mean':>11} {'human range':>17} " \
             f"{'Resonote':>10} {'transcr.in':>11}  direction"
    print(header)
    print("-" * len(header))
    for k in DEFINITIONS:
        rm = ref["mean"][k]
        lo, hi = ref["range"][k]
        sv = sub["arranged"][k]
        tv = sub["transcription_input"][k]
        # GuitarSet annotations carry no voice roles, so the human column is
        # undefined for this one -- print n/a rather than a misleading 0.
        human = "        n/a" if k == "voice_overlap" else _fmt(rm)
        rng = "              n/a" if k == "voice_overlap" \
            else f"[{lo:.2f}, {hi:.2f}]"
        gap = sv - rm
        flag = ""
        if k in LOWER_IS_BETTER and gap > 0.05:
            flag = "   <-- above human"
        elif k == "voice_overlap":
            flag = "   (arrangement only)"
        print(f"{k:<20} {human:>11} {rng:>17} "
              f"{_fmt(sv):>10} {_fmt(tv):>11}  {gap:+.3f}{flag}")

    print("\nDefinitions:")
    for k, v in DEFINITIONS.items():
        print(f"  {k:<20} {v}")

    result = {"definitions": DEFINITIONS,
              "lower_is_better": sorted(LOWER_IS_BETTER),
              "reference": ref, "subject": sub}
    if args.compare and os.path.exists(args.json):
        old = json.load(open(args.json, encoding="utf-8"))
        # The saved file keeps the PRE-texture snapshot so a delta still means
        # "how far the L5 work moved the needle", not "how far since last run".
        prior = old.get("subject_pre_texture", old["subject"])
        print("\nDelta vs pre-L5-texture snapshot (arranged):")
        for k in DEFINITIONS:
            d = sub["arranged"][k] - prior["arranged"][k]
            print(f"  {k:<20} {d:+.3f}")
    else:
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2, ensure_ascii=False)
        print(f"\n[baseline written] {args.json}")


if __name__ == "__main__":
    main()
