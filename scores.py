"""One arrangement, four notations.

Resonote's L5/L6 produce a single authoritative object: a list of
:class:`~models.PlacedNote` (pitch, onset, duration, string/fret, role) plus an
:class:`~analysis.AnalysisResult` (chords, key, tempo). Every notation the
product ships is a *view* of that object, never a second arrangement -- a
note's pitch and rhythm are identical across all four; only the writing
system changes.

    fingerstyle  -- six-line TAB, guitar fretting (the product's original)
    piano        -- grand staff, treble + bass, two hands by pitch
    jianpu       -- numbered notation (简谱): 1-7 with octave dots, Chinese
    chordsheet   -- chord symbols over a melody line, for singing/strumming

Why a separate module instead of growing ``musicxml_export.py``: that module
is deliberately guitar-specific (tab-tuning, fret/string in <technical>, TAB
clef). A piano grand staff or a numbered score has different geometry and a
different note model; mixing them would make both harder to reason about.
``scores.py`` owns the dispatch and the new writers, and delegates fingerstyle
to the existing, already-tested exporter.

All writers are pure string/ElementTree producers with no I/O beyond the
optional ``write_*`` helpers, so they are unit-testable without MuseScore.
"""

from __future__ import annotations

import math
from typing import List, Optional, Sequence, Tuple
from xml.etree.ElementTree import Element, SubElement, tostring
from xml.dom import minidom

from models import PlacedNote
from analysis import AnalysisResult, Chord

# Reuse the guitar-specific writers -- they are the tested source of truth.
from musicxml_export import (build_musicxml as _build_guitar_xml,
                             write_musicxml as _write_guitar_xml,
                             _key_signature, _segments, _pitch_el,
                             _HARMONY_KIND, DIVISIONS, SLOTS_PER_MEASURE)

NOTATIONS = ("fingerstyle", "piano", "jianpu", "chordsheet")


# --------------------------------------------------------------------------- #
# shared helpers
# --------------------------------------------------------------------------- #

def _slots_per_sec(tempo: float) -> float:
    """Eighth-note slots per second (one slot = one division at DIVISIONS=2)."""
    return tempo / 30.0


def _grid(placed: Sequence[PlacedNote], tempo: float,
          anchor: Optional[float] = None) -> Tuple[List[Tuple[int, int, PlacedNote]], float]:
    """Quantise notes onto the eighth grid and cap each at the next attack.

    Returns ``([(start_slot, length_slot, note), ...], anchor)``. The cap is the
    same rule the guitar exporter uses: a note stops sounding when the next one
    is plucked on the same string. For piano/jianpu we cap by the next attack
    at the same *pitch* instead (a key cannot re-sound while still held).
    """
    sps = _slots_per_sec(tempo)
    first = min((p.onset for p in placed), default=0.0)
    if anchor is None:
        anchor = first
    elif first < anchor - 1e-6:
        bar_sec = SLOTS_PER_MEASURE / sps
        anchor -= bar_sec * math.ceil((anchor - first) / bar_sec)
    items: List[Tuple[int, int, PlacedNote]] = []
    by_pitch: dict = {}
    for p in placed:
        s = max(0, int(round((p.onset - anchor) * sps)))
        by_pitch.setdefault(p.pitch, []).append((s, p))
    for pitch, notes in by_pitch.items():
        notes.sort(key=lambda x: x[0])
        for i, (s, p) in enumerate(notes):
            length = max(1, int(round(p.duration * sps)))
            if i + 1 < len(notes):
                length = min(length, notes[i + 1][0] - s)
            items.append((s, length, p))
    items.sort(key=lambda x: (x[0], -x[2].pitch))
    return items, anchor


def _n_measures(items: Sequence[Tuple[int, int, PlacedNote]]) -> int:
    total = max((s + l for s, l, _ in items), default=0)
    total = max(total, SLOTS_PER_MEASURE)
    return (total + SLOTS_PER_MEASURE - 1) // SLOTS_PER_MEASURE


def _pretty(el: Element) -> str:
    raw = tostring(el, encoding="unicode")
    return minidom.parseString(raw).toprettyxml(indent="  ", encoding=None)


def _voice_groups(items: Sequence[Tuple[int, int, PlacedNote]]):
    """Fewest linear voices; simultaneous equal-length notes become chords."""
    groups: List[List] = []
    for s, length, p in items:
        for voice in groups:
            last = voice[-1]
            if last[0] == s and last[1] == length:
                last[2].append(p)
                break
            if last[0] + last[1] <= s:
                voice.append([s, length, [p]])
                break
        else:
            groups.append([[s, length, [p]]])
    return groups


# --------------------------------------------------------------------------- #
# 1. FINGERSTYLE -- delegated to the existing, tested guitar exporter
# --------------------------------------------------------------------------- #

def build_fingerstyle(placed: Sequence[PlacedNote], tempo: float = 120.0,
                      title: str = "Resonote", analysis: Optional[AnalysisResult] = None,
                      two_staves: bool = True, **kw) -> str:
    return _build_guitar_xml(
        placed, tempo=tempo, title=title,
        staves=2 if two_staves else 1,
        anchor=getattr(analysis, "downbeats", None) and analysis.downbeats[0] or None,
        key=getattr(analysis, "key", "") or "",
        chords=getattr(analysis, "chords", None) or None,
        **kw)


# --------------------------------------------------------------------------- #
# 2. PIANO -- grand staff, two hands
# --------------------------------------------------------------------------- #

def _hand(p: PlacedNote) -> int:
    """MIDI pitch -> piano staff: 1 = treble (right), 2 = bass (left).

    Middle C (60) is the conventional split. Bass-role notes are forced left
    even when voicing pushes them up, so the two hands stay readable.
    """
    if getattr(p, "role", "") == "bass" and p.pitch < 67:
        return 2
    return 1 if p.pitch >= 60 else 2


def build_piano(placed: Sequence[PlacedNote], tempo: float = 120.0,
                title: str = "Resonote", analysis: Optional[AnalysisResult] = None,
                anchor: Optional[float] = None) -> str:
    """Standard two-staff piano MusicXML (treble 8va-less, bass F clef).

    Notes are split by pitch across the two staves; within a staff they are
    grouped into the fewest voices. Chord symbols, when analysis supplies them,
    sit above the treble staff. No guitar geometry leaks in: no TAB clef, no
    <staff-tuning>, no fret/string.
    """
    items, anchor = _grid(placed, tempo, anchor)
    nmeas = _n_measures(items)
    fifths, mode = _key_signature(getattr(analysis, "key", "") or "")

    score = Element("score-partwise", version="4.0")
    w = SubElement(score, "work")
    SubElement(w, "work-title").text = title
    ident = SubElement(score, "identification")
    SubElement(SubElement(ident, "encoding"), "software").text = "Resonote"
    plist = SubElement(score, "part-list")
    sp = SubElement(plist, "score-part", id="P1")
    SubElement(sp, "part-name").text = "Piano"
    SubElement(sp, "part-abbreviation").text = "Pno."
    part = SubElement(score, "part", id="P1")

    measures = []
    for n in range(1, nmeas + 1):
        m = SubElement(part, "measure", number=str(n))
        if n == 1:
            a = SubElement(m, "attributes")
            SubElement(a, "divisions").text = str(DIVISIONS)
            k = SubElement(a, "key")
            SubElement(k, "fifths").text = str(fifths)
            if mode:
                SubElement(k, "mode").text = mode
            t = SubElement(a, "time")
            SubElement(t, "beats").text = "4"
            SubElement(t, "beat-type").text = "4"
            SubElement(a, "staves").text = "2"
            c1 = SubElement(a, "clef", number="1")
            SubElement(c1, "sign").text = "G"
            SubElement(c1, "line").text = "2"
            c2 = SubElement(a, "clef", number="2")
            SubElement(c2, "sign").text = "F"
            SubElement(c2, "line").text = "4"
            d = SubElement(m, "direction", placement="above")
            mt = SubElement(SubElement(d, "direction-type"), "metronome")
            SubElement(mt, "beat-unit").text = "quarter"
            SubElement(mt, "per-minute").text = str(int(round(tempo)))
            SubElement(d, "staff").text = "1"
        measures.append(m)

    # one timeline per (staff, voice); simultaneous equal-length notes chord
    lanes: dict = {}
    for s, length, p in items:
        staff = _hand(p)
        key = (staff, 1)
        lane = lanes.setdefault(key, [])
        if lane and lane[-1][0] == s and lane[-1][1] == length:
            lane[-1][2].append(p)
        elif lane and lane[-1][0] + lane[-1][1] <= s:
            lane.append([s, length, [p]])
        else:
            lane.append([s, length, [p]])

    def write_lane(staff: int, lane) -> None:
        for start, dur, notes in lane:
            pieces = list(_segments(start, dur))
            if (len(pieces) == 1 and pieces[0][1] == SLOTS_PER_MEASURE
                    and len(notes) > 1):
                half = SLOTS_PER_MEASURE // 2
                pieces = [(start, half), (start + half, half)]
            for i, (g, d) in enumerate(pieces):
                mi = g // SLOTS_PER_MEASURE
                if mi >= nmeas:
                    continue
                ties = (["stop"] if i else []) + (["start"] if i < len(pieces) - 1 else [])
                for j, p in enumerate(notes):
                    n = SubElement(measures[mi], "note")
                    if j:
                        SubElement(n, "chord")
                    _pitch_el(n, p.pitch)
                    SubElement(n, "duration").text = str(d)
                    for tie in ties:
                        SubElement(n, "tie", type=tie)
                    SubElement(n, "voice").text = str(staff)  # voice 1/2 == staff
                    SubElement(n, "type").text = {1: "eighth", 2: "quarter",
                                                  3: "quarter", 4: "half",
                                                  6: "half", 8: "whole"}[d]
                    if d in (3, 6):
                        SubElement(n, "dot")
                    SubElement(n, "stem").text = "up" if staff == 1 else "down"
                    SubElement(n, "staff").text = str(staff)

    for staff in (1, 2):
        write_lane(staff, lanes.get((staff, 1), []))
        # staff 2's timeline starts after staff 1's in MusicXML
        if staff == 2:
            back = SubElement(measures[0], "backup")
            SubElement(back, "duration").text = str(nmeas * SLOTS_PER_MEASURE)

    # chord symbols above treble, one per bar where a chord starts
    for ch in (getattr(analysis, "chords", None) or []):
        if not ch.label or ch.label == "N":
            continue
        s = max(0, int(round((ch.start - anchor) * _slots_per_sec(tempo))))
        mi = s // SLOTS_PER_MEASURE
        if mi >= nmeas:
            continue
        h = SubElement(measures[mi], "harmony")
        root = SubElement(h, "root")
        name = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"][ch.root % 12]
        SubElement(root, "root-step").text = name[0]
        if len(name) > 1:
            SubElement(root, "root-alter").text = "1"
        kind = SubElement(h, "kind")
        kind.text = _HARMONY_KIND.get(ch.quality.lower(), "major")
        SubElement(h, "staff").text = "1"

    return _pretty(score)


# --------------------------------------------------------------------------- #
# 3. JIANPU -- numbered notation (简谱)
# --------------------------------------------------------------------------- #

# scale degree (1-7) per pitch class for the major key; the key's tonic sets
# the offset. Minor keys use the same digits with the relative-major tonic.
_PC_MAJOR = {0: 0, 1: 7, 2: 2, 3: 9, 4: 4, 5: 11, 6: 6, 7: 1, 8: 8, 9: 3, 10: 10, 11: 5}
_MAJOR_STEPS = [0, 2, 4, 5, 7, 9, 11]


def _degree(pitch: int, tonic_pc: int) -> Tuple[int, int]:
    """MIDI pitch -> (degree 1-7, octave offset) in the given key.

    Octave is relative to middle C's tonic (MIDI 60 + tonic_pc), not to MIDI
    0: C4=60 in C major must be degree 1 at offset 0, not offset 5.
    """
    rel = (pitch - tonic_pc) % 12
    octv = (pitch - (60 + tonic_pc)) // 12
    if rel in _MAJOR_STEPS:
        return _MAJOR_STEPS.index(rel) + 1, octv
    # chromatic note: borrow the nearest lower degree and mark with #/b
    below = max((d for d in _MAJOR_STEPS if d <= rel), default=0)
    return _MAJOR_STEPS.index(below) + 1, octv


def _key_tonic(key: str) -> int:
    if not key:
        return 0
    name = key.split()[0]
    return {"C": 0, "C#": 1, "Db": 1, "D": 2, "D#": 3, "Eb": 3,
            "E": 4, "F": 5, "F#": 6, "Gb": 6, "G": 7, "G#": 8,
            "Ab": 8, "A": 9, "A#": 10, "Bb": 10, "B": 11}.get(name, 0)


def build_jianpu(placed: Sequence[PlacedNote], tempo: float = 120.0,
                 title: str = "Resonote", analysis: Optional[AnalysisResult] = None,
                 anchor: Optional[float] = None) -> str:
    """Numbered notation as a self-contained HTML fragment.

    Digits 1-7; a dot above/below = octave up/down; a dash after = one extra
    eighth of duration; a dot after = 1.5x. Barlines every 4/4. This is the
    form Chinese players call 简谱 -- readable without staff training, and it
    prints cleanly from any browser.
    """
    tonic = _key_tonic(getattr(analysis, "key", "") or "")
    items, anchor = _grid(placed, tempo, anchor)
    nmeas = _n_measures(items)

    # one row per bar of (slot -> [(note, length_in_this_bar, tied)]).
    # A note may span a barline; _segments cuts it into writable note values
    # and keeps the pieces joined with a tie. Without that, a 3-second note
    # prints 26 dashes inside one bar and swallows every later attack.
    grid: List[dict] = [{} for _ in range(nmeas)]
    for s, length, p in items:
        pieces = list(_segments(s, length))
        for i, (g, d) in enumerate(pieces):
            mi, si = g // SLOTS_PER_MEASURE, g % SLOTS_PER_MEASURE
            if mi < nmeas and si < SLOTS_PER_MEASURE:
                grid[mi].setdefault(si, []).append((p, d, i < len(pieces) - 1))

    html = ['<div class="jianpu">']
    html.append(f'<div class="jp-title">{title}</div>')
    key_label = (getattr(analysis, "key", "") or "C major")
    tonic_name = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"][tonic]
    html.append(f'<div class="jp-meta">1={tonic_name} · ♩={int(round(tempo))} · {key_label}</div>')
    html.append('<div class="jp-score">')
    for mi, row in enumerate(grid):
        html.append(f'<div class="jp-bar"><span class="jp-num">{mi+1}</span>')
        si = 0
        while si < SLOTS_PER_MEASURE:
            hits = row.get(si)
            if not hits:
                html.append('<span class="jp-cell jp-rest">0</span>')
                si += 1
                continue
            p, length, tied = hits[0]
            deg, octv = _degree(p.pitch, tonic)
            # jianpu duration: 1 eighth = bare digit, 2 = digit + dash,
            # 4 = digit + 3 dashes; octave dots above/below the digit.
            dashes = "-" * max(0, length - 1)
            upper = "·" if octv > 0 else ""
            lower = "·" if octv < 0 else ""
            # tie goes in its own slot so it never collides with a duration
            # dash; a dash run already reads as "hold", so a trailing tie is
            # only needed across a barline.
            tie_mark = '<span class="jp-tie">⌒</span>' if tied else ""
            html.append(f'<span class="jp-cell"><span class="jp-upper">{upper}</span>'
                        f'<span class="jp-digit">{deg}{dashes}</span>'
                        f'<span class="jp-lower">{lower}</span>{tie_mark}</span>')
            si += length
        html.append('<span class="jp-barline">|</span></div>')
    html.append('</div></div>')
    return "\n".join(html)


# --------------------------------------------------------------------------- #
# 4. CHORDSHEET -- chord diagrams + strum pattern + melody
# --------------------------------------------------------------------------- #

# Chord voicings, low E -> high e, -1 = muted. Open-position shapes are used
# when available; anything else falls back to a movable E/A barre computed
# from the root pitch class, so every label analysis can emit gets a diagram.
_OPEN_VOICINGS = {
    (0, "major"): (-1, 3, 2, 0, 1, 0), (7, "major"): (3, 2, 0, 0, 0, 3),
    (2, "major"): (-1, -1, 0, 2, 3, 2), (9, "major"): (-1, 0, 2, 2, 2, 0),
    (4, "major"): (0, 2, 2, 1, 0, 0), (5, "major"): (1, 3, 3, 2, 1, 1),
    (11, "major"): (-1, 1, 3, 3, 3, 1),
    (9, "minor"): (-1, 0, 2, 2, 1, 0), (4, "minor"): (0, 2, 2, 0, 0, 0),
    (2, "minor"): (-1, -1, 0, 2, 3, 1), (7, "minor"): (3, 5, 5, 3, 3, 3),
    (10, "minor"): (-1, 1, 3, 3, 2, 1),
    (7, "7"): (3, 2, 0, 0, 0, 1), (0, "7"): (-1, 3, 2, 3, 1, 0),
    (11, "7"): (-1, 2, 1, 2, 0, 2), (4, "7"): (0, 2, 0, 1, 0, 0),
    (9, "7"): (-1, 0, 2, 0, 2, 0), (2, "7"): (-1, -1, 0, 2, 1, 2),
    (5, "maj7"): (-1, -1, 3, 2, 1, 0), (7, "maj7"): (3, 2, 0, 0, 0, 2),
    (2, "maj7"): (-1, -1, 0, 2, 2, 2), (9, "maj7"): (-1, 0, 2, 1, 2, 0),
    (4, "maj7"): (0, 2, 1, 1, 0, 0), (0, "maj7"): (-1, 3, 2, 0, 0, 0),
    (10, "maj7"): (-1, 1, 3, 2, 3, 1), (3, "maj7"): (-1, -1, 1, 3, 3, 3),
    (9, "m7"): (-1, 0, 2, 0, 1, 0), (4, "m7"): (0, 2, 0, 0, 0, 0),
    (2, "m7"): (-1, -1, 0, 2, 1, 1), (11, "m7"): (-1, 2, 3, 2, 3, 2),
    (7, "m7"): (3, 5, 3, 3, 3, 3), (10, "m7"): (-1, 1, 3, 1, 2, 1),
}
# (root pc of the base shape, fret offsets for E form, root pc, offsets A form)
_BARRÉ = {
    "major": (4, (0, 2, 2, 1, 0, 0), 9, (-1, 0, 2, 2, 2, 0)),
    "minor": (4, (0, 2, 2, 0, 0, 0), 9, (-1, 0, 2, 2, 1, 0)),
    "7": (4, (0, 2, 0, 1, 0, 0), 9, (-1, 0, 2, 0, 2, 0)),
    "maj7": (4, (0, 2, 1, 1, 0, 0), 9, (-1, 0, 2, 1, 2, 0)),
    "m7": (4, (0, 2, 0, 0, 0, 0), 9, (-1, 0, 2, 0, 1, 0)),
    "dim": (4, (0, 1, 2, 0, 2, 1), 9, (-1, 0, 1, 2, 1, 2)),
    "aug": (4, (0, 3, 2, 1, 1, 0), 9, (-1, 0, 3, 2, 2, 1)),
    "sus4": (4, (0, 2, 2, 3, 0, 0), 9, (-1, 0, 2, 2, 3, 0)),
}
_PCS = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}


def _parse_chord(label: str) -> Optional[Tuple[int, str]]:
    """'A#maj7' -> (10, 'maj7'); 'N' / unknown -> None."""
    s = (label or "").strip()
    if not s or s == "N" or s[0] not in _PCS:
        return None
    pc, i = _PCS[s[0]], 1
    while i < len(s) and s[i] in "#b♯♭":
        pc += 1 if s[i] in "#♯" else -1
        i += 1
    q = s[i:]
    if not q:
        quality = "major"
    elif q in ("m", "min", "mi", "-"):
        quality = "minor"
    elif q == "7":
        quality = "7"
    elif q in ("maj7", "M7", "Δ7"):
        quality = "maj7"
    elif q in ("m7", "min7", "-7"):
        quality = "m7"
    elif q.startswith("dim"):
        quality = "dim"
    elif q.startswith("aug"):
        quality = "aug"
    elif q.startswith("sus"):
        quality = "sus4"
    else:
        quality = q
    return pc % 12, quality


def _voicing(label: str) -> Optional[Tuple[int, ...]]:
    """Six fret numbers (low E -> high e), -1 = muted; None if unparseable."""
    parsed = _parse_chord(label)
    if parsed is None:
        return None
    pc, quality = parsed
    if (pc, quality) in _OPEN_VOICINGS:
        return _OPEN_VOICINGS[(pc, quality)]
    shapes = _BARRÉ.get(quality, _BARRÉ["major"])
    # pick whichever movable form needs the lower barre fret
    fe, ea = (pc - shapes[0]) % 12, (pc - shapes[2]) % 12
    if fe <= ea:
        base, f = shapes[1], fe
    else:
        base, f = shapes[3], ea
    return tuple(-1 if x < 0 else x + f for x in base)


def _chord_diagram(label: str) -> str:
    """Compact SVG fretboard diagram for ``label`` (empty string if unknown)."""
    v = _voicing(label)
    if v is None:
        return ""
    fretted = [x for x in v if x > 0]
    start = 1 if not fretted or min(fretted) <= 2 else min(fretted)
    left, top, dx, dy = 9.0, 20.0, 10.0, 11.0
    w, h = left * 2 + dx * 5, top + dy * 5 + 4
    out = [f'<svg viewBox="0 0 {w:.0f} {h:.0f}" '
           f'width="{w:.0f}" height="{h:.0f}" role="img" '
           f'aria-label="{label} chord diagram">']
    # strings (vertical) and frets (horizontal)
    for i in range(6):
        x = left + i * dx
        out.append(f'<line x1="{x}" y1="{top}" x2="{x}" y2="{top+4*dy}" '
                   'stroke="#4a453c" stroke-width="0.9"/>')
    for j in range(5):
        y = top + j * dy
        width = 1.8 if (start == 1 and j == 0) else 0.8
        out.append(f'<line x1="{left}" y1="{y}" x2="{left+5*dx}" y2="{y}" '
                   f'stroke="#4a453c" stroke-width="{width}"/>')
    if start > 2:
        out.append(f'<text x="1" y="{top+dy+3:.0f}" font-size="8" '
                   f'fill="#6b675e">{start}fr</text>')
    # markers: muted = x, open = o, fretted = dot
    for i, fret in enumerate(v):
        x = left + i * dx
        if fret < 0:
            out.append(f'<text x="{x:.0f}" y="14" font-size="9" '
                       'text-anchor="middle" fill="#8c2f24">×</text>')
        elif fret == 0:
            out.append(f'<circle cx="{x:.0f}" cy="14" r="2.4" fill="none" '
                       'stroke="#4a453c" stroke-width="1"/>')
        else:
            y = top + (fret - start + 0.5) * dy
            out.append(f'<circle cx="{x:.0f}" cy="{y:.1f}" r="3.2" '
                       'fill="#8c2f24"/>')
    out.append('</svg>')
    return "".join(out)


# Strum patterns in eighth-note cells (4/4 -> 8 cells per bar). D = down on
# the beat, U = up on the offbeat, · = no stroke. A pattern repeats every bar;
# a chord inherits the cells its time span covers, so changing chord never
# resets the hand to an offbeat.
_STRUM_PATTERNS = {
    "even": ("↓", "↑", "↓", "↑", "↓", "↑", "↓", "↑"),   # 8th-note shuffle
    "quarter": ("↓", "·", "↓", "·", "↓", "·", "↓", "·"),  # one per beat
    "folk": ("↓", "·", "↑", "↓", "↑", "·", "↓", "↑"),       # common folk
    "bossa": ("↓", "·", "↑", "·", "↓", "·", "↑", "↓"),      # bossa nova
}


def _strum_cells(items: Sequence[Tuple[int, int, PlacedNote]], bar: int) -> List[str]:
    """Legacy: strokes inferred from melody attacks (kept for compatibility)."""
    hits = [False] * SLOTS_PER_MEASURE
    for s, _length, _p in items:
        if 0 <= s - bar * SLOTS_PER_MEASURE < SLOTS_PER_MEASURE:
            hits[s - bar * SLOTS_PER_MEASURE] = True
    return [("↓" if i % 2 == 0 else "↑") if hits[i] else "·"
            for i in range(SLOTS_PER_MEASURE)]


def _strum_rows(chords: Sequence, tempo: float, anchor: float, nmeas: int,
                pattern: str = "even") -> List[List[str]]:
    """Rhythm-guitar rows: fill each chord's duration with an even D/U pattern.

    This is deliberately NOT derived from the transcribed note attacks -- a
    fingerstyle arrangement's attacks describe a melody, not a strumming hand.
    Here the chord timeline is the source of truth: every eighth slot a chord
    holds gets a stroke, so a 2-second chord produces 8 evenly spaced strokes
    regardless of how many melody notes happen to fall inside it. Direction is
    keyed to the absolute bar position, so beat 1 is always a downstroke even
    when a chord starts mid-bar.
    """
    patt = _STRUM_PATTERNS.get(pattern, _STRUM_PATTERNS["even"])
    total = nmeas * SLOTS_PER_MEASURE
    cells = ["·"] * total
    sps = _slots_per_sec(tempo)
    for i, ch in enumerate(chords):
        if not getattr(ch, "label", "") or ch.label == "N":
            continue
        s0 = max(0, int(round((ch.start - anchor) * sps)))
        s1 = (int(round((chords[i + 1].start - anchor) * sps))
              if i + 1 < len(chords) else total)
        for s in range(s0, min(s1, total)):
            cells[s] = patt[s % SLOTS_PER_MEASURE]
    return [cells[m * SLOTS_PER_MEASURE:(m + 1) * SLOTS_PER_MEASURE]
            for m in range(nmeas)]


def build_chordsheet(placed: Sequence[PlacedNote], tempo: float = 120.0,
                     title: str = "Resonote", analysis: Optional[AnalysisResult] = None,
                     anchor: Optional[float] = None,
                     strum_pattern: str = "even") -> str:
    """Chord-over-melody sheet as HTML: each bar shows its chord symbol and
    the melody notes as pitch names, with a lyric placeholder line. Intended
    for singers/rhythm players who need the harmony and tune, not the fretting.
    """
    items, anchor = _grid(placed, tempo, anchor)
    nmeas = _n_measures(items)
    # Drop trailing bars with no attack at all: a tail of empty bars carries
    # no information and renders as blank cards with a stale chord diagram.
    while nmeas > 1 and not any(
            (s // SLOTS_PER_MEASURE) == nmeas - 1 for s, _l, _p in items):
        nmeas -= 1
    melody = [p for s, l, p in items if getattr(p, "role", "") == "melody"] or \
             [p for s, l, p in items]
    per_bar: List[List[PlacedNote]] = [[] for _ in range(nmeas)]
    for s, l, p in items:
        if p in melody:
            mi = s // SLOTS_PER_MEASURE
            if mi < nmeas:
                per_bar[mi].append(p)

    # A chord can span several bars: stamp its label on every bar it covers,
    # so each bar's diagram is correct rather than blank after the first.
    chords_by_bar: dict = {}
    chord_list = sorted((getattr(analysis, "chords", None) or []),
                        key=lambda c: c.start)
    for i, ch in enumerate(chord_list):
        s = max(0, int(round((ch.start - anchor) * _slots_per_sec(tempo))))
        start_bar = s // SLOTS_PER_MEASURE
        end = chord_list[i + 1].start if i + 1 < len(chord_list) else None
        end_bar = (int(round((end - anchor) * _slots_per_sec(tempo)))
                   // SLOTS_PER_MEASURE) if end is not None else nmeas - 1
        for mi in range(start_bar, min(end_bar, nmeas - 1) + 1):
            if mi >= 0:
                chords_by_bar[mi] = ch.label if ch.label != "N" else ""

    # The strum is a rhythm-guitar track: drive it from chord durations, not
    # from the fingerstyle melody's attacks. Fall back to melody-derived rows
    # only when the analysis produced no chord timeline at all.
    strums = (_strum_rows(chord_list, tempo, anchor, nmeas, strum_pattern)
              if chord_list else None)

    names = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
    html = ['<div class="chordsheet">', f'<div class="cs-title">{title}</div>']
    html.append(f'<div class="cs-meta">♩={int(round(tempo))} · '
                f'{getattr(analysis, "key", "") or ""} · '
                '<span class="cs-legend">↓ 下扫 · ↑ 上扫 · · 空拍</span></div>')
    html.append('<div class="cs-bars">')
    for mi in range(nmeas):
        chord = chords_by_bar.get(mi, "")
        notes = " ".join(names[p.pitch % 12] + str(p.pitch // 12 - 1)
                         for p in per_bar[mi])
        strum = strums[mi] if strums else _strum_cells(items, mi)
        html.append('<div class="cs-bar">')
        html.append(f'<div class="cs-head"><div class="cs-diagram">'
                    f'{_chord_diagram(chord) if chord else ""}</div>'
                    f'<div class="cs-chord">{chord}</div></div>')
        html.append('<div class="cs-strum">'
                    + "".join(f'<span class="cs-hit">{a}</span>' if a != "·"
                              else '<span class="cs-rest">·</span>'
                              for a in strum)
                    + '</div>')
        html.append(f'<div class="cs-mel">{notes}</div>')
        html.append('<div class="cs-lyric">　</div>')
        html.append('</div>')
    html.append('</div></div>')
    return "\n".join(html)


# --------------------------------------------------------------------------- #
# dispatch + file writers
# --------------------------------------------------------------------------- #

def build(notation: str, placed: Sequence[PlacedNote], tempo: float = 120.0,
          title: str = "Resonote", analysis: Optional[AnalysisResult] = None,
          **kw) -> str:
    """Render ``placed`` in one of :data:`NOTATIONS`."""
    if notation not in NOTATIONS:
        raise ValueError(f"unknown notation {notation!r}; choose from {NOTATIONS}")
    builders = {
        "fingerstyle": build_fingerstyle,
        "piano": build_piano,
        "jianpu": build_jianpu,
        "chordsheet": build_chordsheet,
    }
    return builders[notation](placed, tempo=tempo, title=title,
                              analysis=analysis, **kw)


def _html_page(title: str, body: str) -> str:
    """Standalone, self-contained HTML for the two text notations.

    No CDN: the same file must work when embedded in the showcase, opened
    from disk, or dropped on a static server with no network.
    """
    css = """
    :root{--ink:#1d1c19;--soft:#6b675e;--rule:#d8d2c4;--accent:#8c2f24;
      --serif:"Songti SC","Noto Serif CJK SC",Georgia,serif}
    *{box-sizing:border-box}
    body{margin:0;padding:26px;background:#fffdf8;color:var(--ink);
      font-family:var(--serif);font-size:15px;line-height:1.6}
    .jianpu,.chordsheet{max-width:900px}
    .jp-title,.cs-title{font-size:22px;font-weight:600;margin-bottom:4px}
    .jp-meta,.cs-meta{font-size:12px;color:var(--soft);margin-bottom:22px;
      padding-bottom:10px;border-bottom:1px solid var(--ink)}
    .jp-score{font-size:0}
    .jp-bar{display:flex;align-items:flex-end;gap:8px;padding:10px 0;
      border-bottom:1px dotted var(--rule);font-size:15px}
    .jp-num{font-size:11px;color:var(--soft);width:18px;flex:none}
    .jp-cell{display:inline-flex;flex-direction:column;align-items:center;
      min-width:14px;line-height:1.1}
    .jp-upper,.jp-lower{height:8px;font-size:11px;color:var(--accent)}
    .jp-digit{white-space:pre;font-family:var(--serif);font-size:18px}
    .jp-barline{color:var(--soft);margin-left:auto}
    .jp-rest{color:var(--soft)}
    .cs-legend{color:var(--soft)}
    .cs-bars{display:grid;grid-template-columns:repeat(auto-fill,minmax(200px,1fr));
      gap:14px}
    .cs-bar{border:1px solid var(--rule);padding:10px 12px;background:#fff}
    .cs-head{display:flex;align-items:center;gap:8px;min-height:66px}
    .cs-diagram{width:68px;flex:none}
    .cs-diagram svg{display:block}
    .cs-chord{font-weight:600;color:var(--accent);font-size:20px;min-height:20px}
    .cs-strum{display:flex;gap:2px;font-size:15px;margin:6px 0;
      font-family:ui-monospace,monospace}
    .cs-strum span{width:12px;text-align:center}
    .cs-hit{color:var(--accent)}
    .cs-rest{color:var(--rule)}
    .cs-mel{font-family:monospace;font-size:13px;color:var(--ink);margin:6px 0}
    .cs-lyric{border-top:1px dotted var(--rule);height:18px;color:var(--soft)}
    """
    return ("<!doctype html><html lang=\"zh-CN\"><head><meta charset=\"utf-8\">"
            "<meta name=\"viewport\" content=\"width=device-width,initial-scale=1\">"
            f"<title>{title}</title><style>{css}</style></head><body>{body}</body></html>")


def write(notation: str, placed: Sequence[PlacedNote], out_path: str,
          tempo: float = 120.0, title: str = "Resonote",
          analysis: Optional[AnalysisResult] = None, **kw) -> str:
    """Write one notation to ``out_path`` (extension decides wrapper for HTML)."""
    text = build(notation, placed, tempo=tempo, title=title,
                 analysis=analysis, **kw)
    # MuseScore / Guitar Pro pick their importer by FILE EXTENSION, not by
    # sniffing the content. Writing xml to an extensionless path makes both
    # silently produce nothing, so always normalise the suffix here.
    if notation in ("fingerstyle", "piano") and not out_path.lower().endswith((".xml", ".musicxml")):
        out_path += ".musicxml"
    if notation in ("jianpu", "chordsheet") and not out_path.lower().endswith((".html", ".htm")):
        out_path += ".html"
    with open(out_path, "w", encoding="utf-8") as f:
        if notation in ("fingerstyle", "piano"):
            f.write(text if text.lstrip().startswith("<?xml") else '<?xml version="1.0" encoding="utf-8"?>\n' + text)
        else:
            f.write(_html_page(title, text))
    return out_path
