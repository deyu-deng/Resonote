"""Export placed notes to MusicXML 4.0 tablature — the standard interchange
format that MuseScore, Finale, Sibelius, Guitar Pro 7, alphaTab and OSMD all
read.

Why this exists: the hand-written PDF is a fallback for machines with no
notation software. MusicXML hands the arrangement to engravers whose whole
job is making scores look right, and gives the user a file they can open and
edit anywhere. Syntax follows the MusicXML tablature tutorial
(musicxml.com/tutorial/tablature): fret/string live in
notations/technical (fret first), tunings in attributes/staff-details with
line 1 = lowest string, clef sign TAB.

Timing model: notes are quantized to the eighth-note grid the exporter uses;
a note's duration is how long it rings (capped at the next attack on the same
string), split across barlines and note values with ties as needed.

Voice model: the fewest voices that need no <backup>. Notes starting and
stopping together share a voice as a <chord>; only genuinely independent
timelines open another voice. One voice per string reads fine but spreads a
fingerstyle arrangement over far too many pages, and one voice with <backup>
is refused by alphaTab.
"""
import math
from typing import List, Optional, Sequence
from xml.etree.ElementTree import Element, SubElement, tostring
from xml.dom import minidom

from models import PlacedNote
from technique import legato_max_span

SLOTS_PER_MEASURE = 8          # 4/4, one slot = one eighth note
DIVISIONS = 2                  # divisions per quarter -> one slot = 1 division
STANDARD_TUNING = [64, 59, 55, 50, 45, 40]   # string 1..6, MIDI

_STEP = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]

# Technique elements that hang off <notations> itself, not off <technical>.
# The MusicXML spec puts <slur>, <slide> and <glissando> there, beside <tied>;
# inside <technical> they are invalid and every reader ignores them.
_NOTATION_LEVEL = {"slur", "slide", "glissando"}
# slot length -> notated type + dots. Only these lengths exist as a single
# note; 5 and 7 do not, which is why ringing lengths are split into tie
# chains by _split().
_TYPES = {1: ("eighth", 0), 2: ("quarter", 0), 3: ("quarter", 1),
          4: ("half", 0), 6: ("half", 1), 8: ("whole", 0)}
_CLEAN = sorted(_TYPES, reverse=True)

# Pitch class -> number of sharps (negative = flats) for the MAJOR key with
# that tonic. A minor key shares its relative major's signature, so the mode
# is carried by <mode> rather than by a second table.
_MAJOR_FIFTHS = {0: 0, 1: 7, 2: 2, 3: -3, 4: 4, 5: -1,
                 6: 6, 7: 1, 8: -4, 9: 3, 10: -2, 11: 5}
_PC_OF_NAME = {"C": 0, "C#": 1, "D": 2, "D#": 3, "E": 4, "F": 5,
               "F#": 6, "G": 7, "G#": 8, "A": 9, "A#": 10, "B": 11}

# Chord quality -> MusicXML <kind>. The analysis layer's quality strings are
# the short guitar-player spellings; MuseScore needs the spec's words.
_HARMONY_KIND = {
    "": "major", "maj": "major", "M": "major",
    "m": "minor", "min": "minor",
    "7": "dominant", "dom": "dominant",
    "maj7": "major-seventh", "M7": "major-seventh",
    "m7": "minor-seventh", "min7": "minor-seventh",
    "maj9": "major-ninth", "m9": "minor-ninth", "9": "dominant-ninth",
    "6": "major-sixth", "m6": "minor-sixth",
    "m7b5": "half-diminished", "dim7": "diminished-seventh",
    "dim": "diminished", "aug": "augmented",
    "sus": "suspended-fourth", "sus2": "suspended-second",
    "sus4": "suspended-fourth",
}


def _key_signature(key_str: str):
    """"B major" / "C# minor" -> (fifths, mode). Unknown text stays C major."""
    if not key_str:
        return 0, None
    parts = key_str.strip().split()
    pc = _PC_OF_NAME.get(parts[0])
    if pc is None:
        return 0, None
    mode = parts[1].lower() if len(parts) > 1 else "major"
    if mode.startswith("min"):
        return _MAJOR_FIFTHS[(pc + 3) % 12], "minor"
    return _MAJOR_FIFTHS[pc], "major"


def _harmony_el(measure, chord, staff: int = 0) -> None:
    """One chord name over a bar. MusicXML <harmony> is what engravers turn
    into the 'F#m7' text above the staff; without it a tab tells the player
    which frets to hold but not what the harmony is doing."""
    root_pc = int(getattr(chord, "root", 0)) % 12
    name = _STEP[root_pc]
    label = str(getattr(chord, "label", "") or "")
    suffix = label[len(name):] if label.startswith(name) else ""
    harmony = SubElement(measure, "harmony")
    root = SubElement(harmony, "root")
    SubElement(root, "root-step").text = name[0]
    if len(name) > 1:
        SubElement(root, "root-alter").text = "1"
    attrs = {"text": suffix} if suffix else {}
    kind = SubElement(harmony, "kind", **attrs)
    kind.text = _HARMONY_KIND.get(str(getattr(chord, "quality", "") or "").lower(),
                                  "major")
    if staff:                     # chord names belong above the FIVE-LINE staff
        SubElement(harmony, "staff").text = str(staff)


def _segments(slot: int, slots: int):
    """Yield (start, length) covering [slot, slot+slots), where every piece
    stays inside one bar and every piece has a real note type.

    <duration> and <type> have to agree: write duration=5 against type=half
    and a reader lays the voice out on the type, so everything after it in
    that voice drifts by a slot. Five eighths is a half tied to an eighth.
    """
    remaining, cur = slots, slot
    while remaining > 0:
        room = SLOTS_PER_MEASURE - (cur % SLOTS_PER_MEASURE)
        take = next((c for c in _CLEAN if c <= remaining and c <= room), 1)
        yield cur, take
        cur += take
        remaining -= take


def _pitch_el(parent, midi: int):
    p = SubElement(parent, "pitch")
    name = _STEP[midi % 12]
    SubElement(p, "step").text = name[0]
    if len(name) > 1:                       # sharp
        SubElement(p, "alter").text = "1"
    SubElement(p, "octave").text = str(midi // 12 - 1)
    return p


def _staff_el(n, staff: int):
    """A note belongs to EXACTLY ONE staff.

    The old writer put two <staff> children on a single <note> to mean "draw
    this on the staff and on the tab". MusicXML has no such thing: <staff> is
    singular, and MuseScore 4.7.5 answered by importing an empty five-line
    staff with the fret numbers floating above it. The published layout needs
    one full pass over the measure per staff, separated by <backup>.
    """
    if staff:
        SubElement(n, "staff").text = str(staff)


def _note_el(measure, midi: int, dur: int, string: int, fret: int,
             voice: str = "1", ties: Sequence[str] = (), chord: bool = False,
             staves: int = 1, technique=None, finger: int = 0,
             pluck: str = "", marks=None, staff: int = 0,
             tab: bool = True, stem_up: bool = True):
    n = SubElement(measure, "note")
    if chord:                             # <chord> must be the first child
        SubElement(n, "chord")
    # <pitch> stays at the SOUNDING pitch on both staves. The 8vb treble clef
    # (clef-octave-change=-1) is what moves the written position up an octave
    # for the player; the engraver does that itself. The old writer added 12 to
    # staff-1 pitches as well, and MuseScore 4.7.5 then moved them up AGAIN --
    # verified on a rendered sample: melody notes floated 3-4 ledger lines
    # above the staff. The TAB ignores <pitch> and reads <fret>/<string>.
    _pitch_el(n, midi)
    SubElement(n, "duration").text = str(dur)
    for tie in ties:                    # <tie> sits between duration and voice
        SubElement(n, "tie", type=tie)
    SubElement(n, "voice").text = voice
    tname, dots = _TYPES[dur]
    SubElement(n, "type").text = tname
    for _ in range(dots):
        SubElement(n, "dot")
    # One stem direction per voice. Without it MuseScore decides per note and
    # a four-voice tab ends up with stems poking both ways inside the same
    # beat, which reads as four unrelated parts. Voice 1 (melody) points up,
    # every lower part down -- the convention in printed fingerstyle scores.
    SubElement(n, "stem").text = "up" if stem_up else "down"
    _staff_el(n, staff)
    notations = SubElement(n, "notations")
    for tie in ties:                    # <tied> is what the tab staff draws
        SubElement(notations, "tied", type=tie)
    tech = SubElement(notations, "technical")
    if tab:
        SubElement(tech, "fret").text = str(fret)      # fret BEFORE string
        SubElement(tech, "string").text = str(string)
    # Fingerings are what turn a tab into a *fingerstyle* tab: 1-4 is the left
    # hand, p/i/m/a the right. Both are already decided upstream (the left hand
    # by the decode's hand position, the right by which string the note landed
    # on), so this is a mapping, not a guess. Omitted when unset -- a "0" or an
    # empty element would be an instruction to the player that says nothing.
    if finger:
        SubElement(tech, "fingering").text = str(int(finger))
    if pluck:
        # MusicXML calls the right-hand p/i/m/a marker <pluck>. <right-hand>
        # is not an element of <technical> at all, so every reader (MuseScore
        # included) silently dropped it and the printed tab showed no right-
        # hand fingering whatsoever.
        SubElement(tech, "pluck").text = str(pluck)
    marks = marks or {"starts": [], "stops": []}
    # Two levels: <hammer-on>/<pull-off> belong inside <technical>, while
    # <slur>/<slide>/<glissando> belong directly under <notations>, beside
    # <tied>. Both are start/stop pairs (see _xml_technique_marks).
    for el, attrs in marks["starts"]:
        if el not in _NOTATION_LEVEL:
            SubElement(tech, el, type="start", **attrs)
    for el, attrs in marks["stops"]:
        if el not in _NOTATION_LEVEL:
            SubElement(tech, el, type="stop")
    _technique_el(tech, technique)
    for el, attrs in marks["starts"]:
        if el in _NOTATION_LEVEL:
            SubElement(notations, el, type="start", **attrs)
    for el, attrs in marks["stops"]:
        if el in _NOTATION_LEVEL:
            SubElement(notations, el, type="stop")
    # An empty <technical/> (or <notations/>) is not valid in every importer,
    # and the five-line staff deliberately carries no fret/string data.
    if len(tech) == 0:
        notations.remove(tech)
    if len(notations) == 0:
        n.remove(notations)
    return n


def _technique_el(tech, technique) -> None:
    """Single-note techniques into <notations><technical>.

    Hammer-on/pull-off and slide are *not* here: they span two notes and are
    written as start/stop pairs by ``_note_el`` from ``_xml_technique_marks``,
    because a lone ``type="start"`` is drawn by nothing. What remains is the
    set that belongs to one note.

    alphaTab reads every one of these, which is what makes the MusicXML path as
    expressive as the GP5 path rather than a lossy export of it.
    """
    if technique is None or technique.is_empty():
        return
    if technique.bend:
        bend = SubElement(tech, "bend")
        SubElement(bend, "bend-alter").text = str(int(technique.bend))
    if technique.harmonic:
        SubElement(tech, "harmonic")


def _rest_el(measure, dur: int, voice: str = "1", staves: int = 1,
             hidden: bool = False, staff: int = 0):
    # <print-object="no"> keeps the rest in the timeline (each voice still has
    # to add up to a whole bar or engravers misalign everything after it) but
    # stops it being DRAWN. On a TAB staff the rhythm is read from the stems,
    # beams and flags over the fret numbers, NOT from a forest of squiggly
    # rests between them; MuseScore's handbook recommends this attribute for
    # the unwanted rests that multiple voices produce. Once L5 started weaving
    # the parts onto off-beats, voice 1 gained hundreds of short rests too,
    # and printed them all over the page -- so all voices are hidden now.
    attrs = {"print-object": "no"} if hidden else {}
    n = SubElement(measure, "note", **attrs)
    SubElement(n, "rest")
    SubElement(n, "duration").text = str(dur)
    SubElement(n, "voice").text = voice
    tname, dots = _TYPES[dur]
    SubElement(n, "type").text = tname
    for _ in range(dots):
        SubElement(n, "dot")
    _staff_el(n, staff)
    return n


def _rest_run(measure, start_slot: int, slots: int, voice: str, staves: int = 1,
              hidden: bool = False, staff: int = 0):
    """Silence, split the same way notes are — a 5-eighth gap is not one rest
    any more than it is one note."""
    for g, dur in _segments(start_slot, slots):
        _rest_el(measure, dur, voice=voice, staves=staves,
                 hidden=hidden, staff=staff)


def _tuning_name(midi: int):
    """MIDI pitch -> (step, alter, octave) for staff-tuning."""
    name = _STEP[midi % 12]
    step, alter = name[0], ("1" if len(name) > 1 else None)
    return step, alter, midi // 12 - 1


def _xml_technique_marks(placed: Sequence[PlacedNote],
                         tempo: float = 120.0) -> dict:
    """Turn the single-flag techniques into the start/stop *pairs* MusicXML wants.

    GP5 stores a hammer-on as one flag on the note the left hand produces, and
    that is how ``technique.py`` records it. MusicXML does not: ``<hammer-on>``
    and ``<pull-off>`` bracket the pair, ``type="start"`` on the note the finger
    leaves and ``type="stop"`` on the one it arrives at -- and a lone ``start``
    with no ``stop`` is drawn by nothing.

    But the elements a *reader* understands are not the ones an *engraver*
    draws, and that distinction is the whole story of why the first attempt
    produced a tab with no technique symbols at all:

    * MuseScore has no hammer-on glyph. Its own manual says hammer-ons and
      pull-offs "are notated by **slurs**", so a ``<slur>`` pair is what puts
      the curved line on the page. The ``<hammer-on>`` element is still written
      -- it is the semantically correct one and other readers use it -- but it
      is not what makes the PDF show anything.
    * Same for the slide: MuseScore draws a ``<glissando>`` (from its Arpeggios
      and glissandi palette), and ignores ``<slide>`` entirely. Both are
      written, for the same reason.

    Slurs and glissandi carry a ``number`` because several can overlap (two
    strings sliding at once); the numbers are handed out from a pool and
    released on stop, so no two open pairs share one.

    Returns ``{id(note): {"starts": [...], "stops": [...]}}``.
    """
    by_string: dict = {}
    for p in sorted(placed, key=lambda n: (n.onset, n.pitch)):
        by_string.setdefault(p.string, []).append(p)

    marks: dict = {}

    def _add(note, kind, el, **attrs):
        slot = marks.setdefault(id(note), {"starts": [], "stops": []})
        slot[kind].append((el, attrs))

    # Pairs first, numbers second. A slur number has to stay free for as long
    # as the slur is open, so two hammers on different strings inside the same
    # beat need different numbers -- handing them out pair-by-pair in string
    # order gave both of them "1", which makes a reader close the wrong one.
    pairs = []                       # (start_note, stop_note, kind, extra)
    # Second line of defence: a technique can arrive here from an import or a
    # hand-edited note list without having gone through infer_techniques. A
    # slur across half a bar is worse than no slur, so refuse to draw it. The
    # threshold is shared with the inference side (LEGATO_MAX_SPAN_BEATS).
    max_span = legato_max_span(tempo)
    for seq in by_string.values():
        for a, b in zip(seq, seq[1:]):
            if b.onset - a.onset > max_span + 1e-6:
                continue
            t = b.technique
            if t is not None and (t.hammer or t.pull_off):
                pairs.append((a, b, "hammer-on" if t.hammer else "pull-off", {}))
            ta = a.technique
            if ta is not None and ta.slide and ta.slide == b.fret:
                pairs.append((a, b, "slide", {"number": str(int(ta.slide))}))

    free_at: dict = {}               # number -> the onset it becomes free again
    for a, b, kind, extra in sorted(pairs, key=lambda q: (q[0].onset, q[1].onset)):
        n = 1
        while free_at.get(n, -1.0) > a.onset:
            n += 1
        free_at[n] = b.onset + max(b.duration, 0.0)
        num = str(n)

        if kind in ("hammer-on", "pull-off"):
            _add(a, "starts", kind)
            _add(a, "starts", "slur", number=num)
            _add(b, "stops", kind)
            _add(b, "stops", "slur", number=num)
        else:
            _add(a, "starts", "slide", **extra)
            _add(a, "starts", "glissando", number=num,
                 **{"line-type": "straight"})
            _add(b, "stops", "slide")
            _add(b, "stops", "glissando", number=num)
    return marks


def _finger_marks(placed: Sequence[PlacedNote], tempo: float) -> set:
    """Ids of the notes that print a left-hand finger.

    Printed fingerstyle scores do not put a digit over every note. They mark
    the fingering where the hand has to make a DECISION -- at the start of a
    phrase and whenever the hand changes position -- and let the player carry
    it in between. One per beat was already a long way from one per note, but
    still put 455 numbers on the four-page Melody score, colliding with stems
    and with the slurs the page exists to show.

    So: one marking per two-beat block. Tempting as it is to add one at every
    hand-position change, a chord puts four different frets at the SAME onset
    -- sorting the notes flat makes a "position change" of nearly every note,
    and the first attempt at that rule raised the printed digits from 455 to
    654. A stable time sample is both sparser and more honest about what a
    player can read.

    The GP5 keeps all of them: Guitar Pro draws fingerings next to the fret
    number and lets the user switch them off, which is a different display
    problem from a printed page.
    """
    beat = 60.0 / float(tempo or 120.0)
    block = 2.0 * beat
    keep = set()
    last_block = None
    for p in sorted(placed, key=lambda n: (n.onset, n.pitch)):
        if not getattr(p, "finger", 0):
            continue                    # open string: no left-hand finger
        here = int(p.onset / block)
        if here != last_block:
            keep.add(id(p))
            last_block = here
    return keep


def build_musicxml(placed: Sequence[PlacedNote], tempo: float = 120.0,
                   title: str = "Resonote",
                   tuning: Optional[Sequence[int]] = None,
                   staves: int = 1,
                   anchor: Optional[float] = None,
                   key: str = "",
                   chords: Optional[Sequence] = None,
                   print_fingering: bool = False) -> str:
    """Render an arrangement as MusicXML.

    ``staves=1`` is tablature only. ``staves=2`` is the published fingerstyle
    form -- a five-line staff above the TAB -- written as two complete passes
    over each measure separated by a full-measure <backup>. A note can belong
    to only one staff; the earlier "one note, two <staff> children" encoding
    looked plausible but made MuseScore 4.7.5 import an empty five-line staff.

    ``print_fingering`` defaults to False. Printed fingerstyle charts do not
    put 1-4 under every note -- the fret numbers already tell the player where
    the hand goes, and HubPages' published Marv Pontkalleg arrangement says
    plainly: "Fretting-hand fingering isn't shown in the notation staff as it
    can be worked out from the tab". The GP5 keeps the full fingering, where it
    is a per-note setting the player can switch off.

    ``anchor`` is the timeline position of measure 1's first beat, in seconds
    -- the first detected downbeat when the tracker found one. Left None, the
    grid starts at the first note, which puts the bar lines wherever the
    transcription happened to begin rather than where the music's bars are.
    A pickup before the anchor is handled by backing the grid off whole
    measures, so the pickup gets its own leading measure (rests in front of
    it) instead of being clamped onto beat 1 of measure 1.

    ``key`` (e.g. "B major") writes the real key signature instead of a
    hardcoded C, and ``chords`` (an AnalysisResult's chord segments) writes
    one <harmony> name above each bar. Both are optional: imported tabs have
    no analysis to pass.
    """
    if staves not in (1, 2):
        raise ValueError(f"staves must be 1 (tab) or 2 (staff + tab), got {staves}")
    tuning = list(tuning) if tuning else list(STANDARD_TUNING)
    if len(tuning) != 6:
        raise ValueError(f"tuning must list 6 pitches, got {len(tuning)}")

    slots_per_sec = tempo / 30.0                  # eighth notes per second
    first = min((p.onset for p in placed), default=0.0)
    if anchor is None:
        anchor = first
    elif first < anchor - 1e-6:
        bar_sec = SLOTS_PER_MEASURE / slots_per_sec
        anchor -= bar_sec * math.ceil((anchor - first) / bar_sec)
    finger_marks = _finger_marks(placed, tempo)
    tech_marks = _xml_technique_marks(placed, tempo)

    # (start_slot, length, note) -- length capped at the next attack on the
    # same string, exactly like the GP5 exporter
    items: List = []
    by_string: dict = {}
    for p in placed:
        s = max(0, int(round((p.onset - anchor) * slots_per_sec)))
        by_string.setdefault(p.string, []).append((s, p))
    for string, notes in by_string.items():
        notes.sort(key=lambda x: x[0])
        for i, (s, p) in enumerate(notes):
            length = max(1, int(round(p.duration * slots_per_sec)))
            if i + 1 < len(notes):
                length = min(length, notes[i + 1][0] - s)
            items.append((s, length, p))
    items.sort(key=lambda x: (x[0], x[2].string))

    total = max((s + l for s, l, _ in items), default=0)
    total = max(total, SLOTS_PER_MEASURE)
    n_measures = ((total + SLOTS_PER_MEASURE - 1) // SLOTS_PER_MEASURE)

    score = Element("score-partwise", version="4.0")
    work = SubElement(score, "work")
    SubElement(work, "work-title").text = title
    ident = SubElement(score, "identification")
    enc = SubElement(ident, "encoding")
    SubElement(enc, "software").text = "Resonote"

    plist = SubElement(score, "part-list")
    spart = SubElement(plist, "score-part", id="P1")
    SubElement(spart, "part-name").text = "Guitar"

    part = SubElement(score, "part", id="P1")

    # measure 1 attributes: divisions, key, time, staves, clefs, string tunings
    m1 = SubElement(part, "measure", number="1")
    attrs = SubElement(m1, "attributes")
    SubElement(attrs, "divisions").text = str(DIVISIONS)
    # The real key, not a hardcoded C. Verified on MuseScore 4.7.5: on a TAB
    # staff it does not draw a key signature at all (the glyphs near the TAB
    # clef belong to the 4/4 time signature), so writing fifths=5 for a
    # B-major song costs nothing visually and is correct for every reader that
    # DOES use <key> -- including the staff+tab layout once that works.
    fifths, mode = _key_signature(key)
    key_el = SubElement(attrs, "key")
    SubElement(key_el, "fifths").text = str(fifths)
    if mode:
        SubElement(key_el, "mode").text = mode
    time = SubElement(attrs, "time")
    SubElement(time, "beats").text = "4"
    SubElement(time, "beat-type").text = "4"
    if staves == 2:
        # the published form of a fingerstyle score: pitch on top so the rhythm
        # and voicing are readable, tab underneath so the fingers are. One
        # voice serves both staves; each note says which staves to draw on.
        SubElement(attrs, "staves").text = str(staves)
        std = SubElement(attrs, "clef", number="1")
        SubElement(std, "sign").text = "G"
        SubElement(std, "line").text = "2"
        # guitar sounds an octave below the treble clef; the note is written
        # without that offset, so the clef has to say it
        SubElement(std, "clef-octave-change").text = "-1"
        tab = SubElement(attrs, "clef", number="2")
        SubElement(tab, "sign").text = "TAB"
        SubElement(tab, "line").text = "5"
    else:
        clef = SubElement(attrs, "clef")
        SubElement(clef, "sign").text = "TAB"
        SubElement(clef, "line").text = "5"
    if staves == 2:
        # staff 1 has to be declared as an ordinary five-line staff or a reader
        # inherits the tab setup below it and draws fret numbers on both
        std_details = SubElement(attrs, "staff-details", number="1")
        SubElement(std_details, "staff-lines").text = "5"
    details = SubElement(attrs, "staff-details",
                         **({"number": "2"} if staves == 2 else {}))
    SubElement(details, "staff-lines").text = "6"
    # MusicXML staff line 1 = LOWEST string -> our string 6
    for line in range(1, 7):
        midi = tuning[6 - line]
        st = SubElement(details, "staff-tuning", line=str(line))
        step, alter, octv = _tuning_name(midi)
        SubElement(st, "tuning-step").text = step
        if alter:
            SubElement(st, "tuning-alter").text = alter
        SubElement(st, "tuning-octave").text = str(octv)
    direction = SubElement(m1, "direction", placement="above")
    dtype = SubElement(direction, "direction-type")
    metro = SubElement(dtype, "metronome")
    SubElement(metro, "beat-unit").text = "quarter"
    SubElement(metro, "per-minute").text = str(int(round(tempo)))
    if staves == 2:
        SubElement(direction, "staff").text = "1"

    # Group the notes into as few voices as possible: two notes that start and
    # stop together share a voice as a <chord>, and a voice only takes its next
    # note once the previous one has stopped, which keeps every voice a linear
    # timeline.
    #
    # Both extremes fail, differently. Cramming everything into voice 1 needs
    # <backup> to interleave a ringing bass with a moving melody, and alphaTab
    # refuses that ("cannot fill new beats into already filled area of voice").
    # One voice per string is machine-readable but shreds the page -- six
    # independent timelines is what made MuseScore lay this arrangement out
    # over 11 pages where the .gp5 fits in 4. Real guitar engraving sits in
    # between; fingerstyle lands at 2-4 voices.
    groups: List[List] = []              # per voice: [[start, dur, [notes]]]
    for (s, length, p) in items:
        for voice in groups:
            last = voice[-1]
            if last[0] == s and last[1] == length:
                last[2].append(p)                 # same span -> same chord
                break
            if last[0] + last[1] <= s:
                voice.append([s, length, [p]])    # this voice is free
                break
        else:
            groups.append([[s, length, [p]]])

    # Split each into writable note values. A note crossing the barline
    # continues as a tie rather than being cut -- cutting re-articulates
    # something that is supposed to sustain.
    voices: List[List] = []              # per voice: [[start, dur, notes, ties]]
    for voice in groups:
        segments = []
        for start, dur, notes in voice:
            pieces = list(_segments(start, dur))
            # A chord group that exactly fills a bar would be written as a
            # single <type>whole</type> chord, and MuseScore's tablature
            # importer drops it outright when a previous measure used several
            # voices -- no error, no warning, the measure simply comes out
            # blank. Two tied halves are the same sustain to a player (the tie
            # is what carries it) and are read by every importer, so that is
            # what gets written. Single notes keep their whole type; it is
            # only the chord group that trips this.
            if (len(pieces) == 1 and pieces[0][1] == SLOTS_PER_MEASURE
                    and len(notes) > 1):
                half = SLOTS_PER_MEASURE // 2
                pieces = [(start, half), (start + half, half)]
            for i, (g, d) in enumerate(pieces):
                ties = (["stop"] if i else []) + \
                       (["start"] if i < len(pieces) - 1 else [])
                segments.append([g, d, notes, ties])
        voices.append(segments)

    # created up front so the measures stay in order while voices are written
    # into them afterwards
    measures = [m1] + [SubElement(part, "measure", number=str(i + 1))
                       for i in range(1, n_measures)]

    # Chord names above the staff. One per bar -- the segment covering the
    # midpoint -- which is how published charts are read; a per-beat forest
    # of labels would fight the TAB numbers for the same vertical space.
    # Written before the notes so the engraver places it at the bar start.
    if chords:
        bar_sec = SLOTS_PER_MEASURE / slots_per_sec
        for mi, m in enumerate(measures):
            mid = anchor + (mi + 0.5) * bar_sec
            seg = next((c for c in chords
                        if getattr(c, "start", 0.0) - 1e-6 <= mid
                        < getattr(c, "end", 0.0)
                        and str(getattr(c, "label", "N")) != "N"), None)
            if seg is not None:
                _harmony_el(m, seg, staff=(1 if staves == 2 else 0))

    # A voice that is silent for a whole measure contributes nothing, so it is
    # not written at all -- and the <backup> that would have to precede it is
    # not written either. That backup is not cosmetic: MuseScore silently
    # produced no output whatsoever for an imported tab whose final measure
    # held a six-note chord in voice 1 and whole rests in voices 2-6, while
    # accepting the same file with those silent voices removed. Silence is
    # silence in MusicXML; there is nothing for a reader to guess.
    def backup(m):
        bk = SubElement(m, "backup")
        SubElement(bk, "duration").text = str(SLOTS_PER_MEASURE)

    def emit_staff(m, mi: int, staff_no: int) -> bool:
        """One complete pass over the measure, for one staff.

        With two staves the same music is written twice -- once as pitches on
        the five-line staff, once as fret/string pairs on the TAB -- and the
        second pass starts with a <backup> back to the barline. Voice ids are
        offset on staff 2 so an importer cannot merge the two passes.
        """
        bar_start = mi * SLOTS_PER_MEASURE
        bar_end = bar_start + SLOTS_PER_MEASURE
        written = False
        for vi, segments in enumerate(voices):
            if not any(bar_start <= g < bar_end
                       for g, _d, _n, _t in segments):
                continue
            # MusicXML voices are simultaneous, not sequential: without a
            # <backup> the second voice starts where the first one ended.
            if written:
                backup(m)
            v = str(vi + 1 + (100 if staff_no == 2 else 0))
            staff_id = staff_no if staves == 2 else 0
            on_tab = staves == 1 or staff_no == 2
            cursor = 0
            for g, dur, notes, ties in segments:
                if not bar_start <= g < bar_end:
                    continue
                if g - bar_start > cursor:
                    _rest_run(m, bar_start + cursor, g - bar_start - cursor,
                              v, staves, hidden=True, staff=staff_id)
                for j, p in enumerate(notes):
                    fresh = "stop" not in ties  # a tie continuation is not plucked
                    marks = tech_marks.get(id(p)) if fresh else None
                    if marks and not on_tab:
                        # The five-line staff shows the drawn curves, while
                        # H/P/S live with the fret numbers on the TAB.
                        marks = {
                            "starts": [x for x in marks["starts"]
                                       if x[0] in _NOTATION_LEVEL],
                            "stops": [x for x in marks["stops"]
                                      if x[0] in _NOTATION_LEVEL],
                        }
                    _note_el(m, p.pitch, dur, p.string, p.fret, voice=v,
                             ties=ties, chord=bool(j), staves=staves,
                             technique=getattr(p, "technique", None),
                             finger=(getattr(p, "finger", 0)
                                     if print_fingering and fresh
                                     and id(p) in finger_marks else 0),
                             # p/i/m/a only on the TAB: on the five-line staff
                             # they would sit among the noteheads for nothing.
                             pluck=(getattr(p, "pluck", "")
                                    if on_tab and fresh
                                    and id(p) in finger_marks else ""),
                             marks=marks, staff=staff_id, tab=on_tab,
                             stem_up=(vi == 0))
                cursor = g - bar_start + dur
            # gaps inside a voice still need rests, so the voice stays a
            # complete timeline; a wholly silent voice is simply absent
            if cursor < SLOTS_PER_MEASURE:
                _rest_run(m, bar_start + cursor, SLOTS_PER_MEASURE - cursor,
                          v, staves, hidden=True, staff=staff_id)
            written = True
        return written

    for mi, m in enumerate(measures):
        first_written = emit_staff(m, mi, 1)
        if staves == 2:
            if first_written:
                backup(m)              # rewind to the barline for the TAB pass
            emit_staff(m, mi, 2)

    rough = tostring(score, encoding="unicode")
    pretty = minidom.parseString(rough).toprettyxml(indent="  ")
    lines = [ln for ln in pretty.splitlines() if ln.strip()]
    if lines[0].startswith("<?xml"):       # minidom adds its own declaration
        lines = lines[1:]
    return ('<?xml version="1.0" encoding="UTF-8"?>\n'
            + "\n".join(lines) + "\n")


def write_musicxml(placed, out_path, tempo: float = 120.0,
                   title: str = "Resonote",
                   tuning: Optional[Sequence[int]] = None,
                   staves: int = 1,
                   anchor: Optional[float] = None,
                   key: str = "",
                   chords: Optional[Sequence] = None,
                   print_fingering: bool = False) -> str:
    xml = build_musicxml(placed, tempo=tempo, title=title, tuning=tuning,
                         staves=staves, anchor=anchor, key=key, chords=chords,
                         print_fingering=print_fingering)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(xml)
    return out_path
