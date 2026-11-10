"""Produce the printable six-line tablature PDF for 陶喆 - Melody, WITH
fingerstyle techniques (hammer-ons / pull-offs / slides).

Reuses a cached L3 transcription so we do not pay for another multi-minute
transcription, then runs the full L4 -> L8 chain exactly as pipeline.run does
-- including infer_techniques(), which is what puts the h / p / slide marks
onto the score. The PDF is engraved from MusicXML (never from .gp5: MuseScore's
GP5 importer ignores the tablature flag and prints a treble staff). MusicXML
carries both the semantically correct <hammer-on>/<slide> and the
<slur>/<glissando> pairs that MuseScore draws.

Defaults to the FULL song (269s). Pass --clip to use the old 90s preview.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import xml.etree.ElementTree as ET

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

OUT_DIR = os.path.join(ROOT, "output", "melody")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--clip", action="store_true",
                    help="use the 90s preview audio/notes instead of the full song")
    args = ap.parse_args()

    if args.clip:
        cache = os.path.join(OUT_DIR, "notes_cache.json")
        wav = os.path.join(OUT_DIR, "melody_clip.wav")
        suffix = ""
    else:
        cache = os.path.join(OUT_DIR, "notes_full.json")
        wav = os.path.join(OUT_DIR, "melody_full.wav")
        suffix = "_full"

    gp5 = os.path.join(OUT_DIR, f"melody{suffix}.gp5")
    html = os.path.join(OUT_DIR, f"melody{suffix}.html")
    musicxml = os.path.join(OUT_DIR, f"melody{suffix}.musicxml")
    pdf = os.path.join(OUT_DIR, f"melody{suffix}.pdf")

    import soundfile as sf
    from models import Note
    from analysis import analyze
    from quantize import quantize_notes, quantize_placed
    from arrange import arrange
    from technique import infer_techniques
    from pipeline import measure_anchor
    from gp_export import to_gp5
    from musicxml_export import write_musicxml
    from preview import html_preview_string
    from engraving import engrave, engraver_version, find_engraver

    payload = json.load(open(cache, encoding="utf-8"))
    notes = [Note(pitch=int(n["pitch"]), onset=float(n["onset"]),
                  duration=float(n["duration"]),
                  velocity=int(n.get("velocity", 100)),
                  instrument=str(n.get("instrument", "")))
             for n in payload["notes"]]
    y, sr = sf.read(wav, dtype="float32", always_2d=True)
    y = y.mean(axis=1)
    print(f"[in] {len(notes)} notes from {os.path.basename(cache)}; "
          f"{len(y)/sr:.1f}s audio", flush=True)

    analysis = analyze(notes, audio=y, sr=sr)
    eff_tempo = float(analysis.tempo)
    qnotes = quantize_notes(notes, analysis, subdivision=2)
    placed = arrange(qnotes, analysis=analysis, instructions="",
                     style="fingerstyle", llm=False, edits_file="")
    placed = quantize_placed(placed, analysis, subdivision=2)
    placed = infer_techniques(placed, eff_tempo)
    anchor = measure_anchor(analysis)
    if anchor is None:
        anchor = analysis.beats[0] if analysis.beats else 0.0

    h = sum(1 for p in placed if p.technique is not None and p.technique.hammer)
    po = sum(1 for p in placed if p.technique is not None and p.technique.pull_off)
    sl = sum(1 for p in placed if p.technique is not None and p.technique.slide)
    from collections import Counter
    roles = dict(Counter(p.role for p in placed))
    # infer_techniques.last_count counts ONLY the pairs it marked itself;
    # L5.8 designed some ornaments up front and the inference skips those, so
    # printing last_count as "total" under-reports the page (71 vs 39).
    print(f"[L6.5] techniques: hammer={h} pull_off={po} slide={sl} "
          f"total={h + po + sl} (inference added {infer_techniques.last_count}, "
          f"rest designed by L5.8)  ({len(placed)} placed notes)",
          flush=True)
    print(f"[L5] roles={roles}", flush=True)
    print(f"[L4] backend={analysis.backend} key={analysis.key} "
          f"tempo={eff_tempo:.1f} chords={len(analysis.chords)} "
          f"bars={len(analysis.downbeats)}", flush=True)

    title = "Melody (陶喆)"
    to_gp5(placed, gp5, tempo=eff_tempo, anchor=anchor, title=title)
    with open(html, "w", encoding="utf-8") as f:
        f.write(html_preview_string(placed, tempo=eff_tempo,
                                    subtitle=analysis.key))
    write_musicxml(placed, musicxml, tempo=eff_tempo, title=title,
                   anchor=measure_anchor(analysis),
                   key=getattr(analysis, "key", "") or "",
                   chords=getattr(analysis, "chords", None),
                   staves=2)   # published form: five-line staff over TAB

    root = ET.parse(musicxml).getroot()
    counts = {}
    for tag in ("hammer-on", "pull-off", "slide", "glissando", "slur",
                "fingering", "staff-lines", "staff-tuning"):
        counts[tag] = len(root.findall(f".//{tag}"))
    clef = [c.findtext("sign") for c in root.findall(".//clef")]
    print("[MusicXML] " + "  ".join(f"{k}={v}" for k, v in counts.items())
          + f"  clef={clef}", flush=True)

    eng = find_engraver()
    if not eng:
        raise RuntimeError("MuseScore not found -- cannot engrave PDF")
    if not engrave(musicxml, pdf, timeout=600):
        raise RuntimeError("MuseScore did not produce a PDF")
    print(f"[PDF] {pdf}  ({os.path.getsize(pdf)} bytes, "
          f"by {engraver_version(eng)})", flush=True)
    print(f"[done] gp5={gp5}  html={html}  musicxml={musicxml}", flush=True)


if __name__ == "__main__":
    main()
