"""Export arranged notes to a Guitar Pro 5 (.gp5) file via pyguitarpro.

Key facts learned from the library source:
  * Note.string is 1-indexed, 1 = high E (thinnest). Note.value = fret (0 = open).
  * A GP5 beat holds a list of notes -- several strings can sound together
    (a chord / strum). A note that rings across several beats is expressed with
    ``NoteType.tie`` continuation beats, NOT by giving one beat a long duration
    (that would eat the slots of every note that should sound in between).
  * The GP5 writer lays out beats inside each Measure purely by their
    durations -- it does NOT read beat.start. So every measure's beats must
    sum to the measure length (4/4 -> 3840 ticks == 8 eighth-note slots).

Why the old exporter was wrong (fixed here)
-------------------------------------------
The previous ``_build_timeline`` collapsed every grid slot to a SINGLE note
(``occ[start] = (lng, p)``). For a fingerstyle arrangement -- where a whole-bar
bass note and the moving melody share the same time span -- this (a) dropped
chord notes that start on the same slot, and (b) let one long note swallow the
slots of every shorter note underneath it. Net result: a 31-note arrangement
exported as 4 notes.

The rewrite builds the timeline from the *sounding set* at each grid slot, emits
one beat per maximal run of identical sounding sets, and uses ties for notes
that continue past a beat boundary. Nothing is dropped; every measure tiles to
exactly 8 eighth-note slots.
"""

import guitarpro as gp
from typing import List, Optional, Sequence

from models import Note, PlacedNote, STANDARD_TUNING

QUARTER = gp.Duration.quarterTime            # 960 ticks
GRID = QUARTER // 2                          # 480 ticks == one eighth note
SLOTS_PER_MEASURE = 8                        # 8 eighths == 4/4
MEASURE_TICKS = SLOTS_PER_MEASURE * GRID     # 3840

# slot length (in eighths) -> GP Duration.value
_VALUE_FOR_LEN = {1: 8, 2: 4, 4: 2, 8: 1}

_FINGER = {
    0: gp.Fingering.open,
    1: gp.Fingering.index,
    2: gp.Fingering.middle,
    3: gp.Fingering.annular,
    4: gp.Fingering.little,
}

# Right hand, from the pluck letter the fingering layer assigned. This is the
# marking that makes a tab a *fingerstyle* tab: p/i/m/a is how a classical or
# acoustic player is told which finger takes which string, and it is derived
# from the string (thumb on 6/5/4, then i/m/a across the thin ones) rather than
# guessed -- see ``fingering.PLUCK``.
_PLUCK_FINGER = {
    "p": gp.Fingering.thumb,
    "i": gp.Fingering.index,
    "m": gp.Fingering.middle,
    "a": gp.Fingering.annular,
    "c": gp.Fingering.little,
}


def _split_powers(n: int) -> List[int]:
    """Decompose a slot count into powers of two (for clean GP durations)."""
    out: List[int] = []
    while n > 0:
        step = 1
        while step * 2 <= n:
            step *= 2
        out.append(step)
        n -= step
    return out


def _to_grid(placed, ticks_per_sec: float, anchor: float):
    """Map placed notes to (start_slot, len_slot, PlacedNote) on the eighth grid."""
    items = []
    for p in placed:
        start = (p.onset - anchor) * ticks_per_sec / GRID
        length = p.duration * ticks_per_sec / GRID
        s = max(0, int(round(start)))
        l = max(1, int(round(length)))
        items.append((s, l, p))
    return items


def _same_set(a, b) -> bool:
    return {id(x) for x in a} == {id(x) for x in b}


def _build_beats(items, total: int):
    """Walk grid slots; emit one beat per maximal run of an identical sounding
    set. A beat carries ``sounding`` (all notes ringing) and ``attacks`` (the
    notes that actually start on this beat; the rest are tie continuations)."""
    slot: list = [[] for _ in range(total)]
    for (s, l, p) in items:
        for g in range(s, min(s + l, total)):
            slot[g].append(p)

    # Never emit a beat with no notes at all.
    #
    # pyguitarpro cannot round-trip one: `gp3.readBeat` returns 0 for
    # BeatStatus.empty, so the reader's running `start` never advances and the
    # next beat reuses (and overwrites) the same slot. Consecutive rests then
    # collapse and every following beat shifts earlier, which silently
    # corrupts any verification done by reading the file back.
    #
    # It is also what a guitarist does anyway: a chord keeps ringing until the
    # next event. So carry the previous sounding set across silent slots -- the
    # exporter marks those as tie continuations, not new plucks.
    carry: list = []
    for g in range(total):
        if slot[g]:
            carry = slot[g]
        elif carry:
            slot[g] = carry
    # leading silence: borrow the first sounding set backwards
    first = next((s for s in slot if s), [])
    for g in range(total):
        if slot[g]:
            break
        slot[g] = first

    beats = []
    started: set = set()        # notes already plucked once
    s = 0
    while s < total:
        cur = slot[s]
        e = s + 1
        # extend while the sounding set is unchanged AND we stay in this measure
        while (e < total and _same_set(slot[e], cur)
               and (e % SLOTS_PER_MEASURE != 0)):
            e += 1
        seg_len = e - s
        # A note is plucked once; every later beat it appears in is a tie.
        # Anything not yet started is an attack -- including a note that only
        # got carried into leading silence. Keying this off "does its own start
        # slot equal this beat's slot" was wrong: a carried note starts later
        # than the beat, so it was written as a tie with nothing before it, and
        # the reader threw it away (silently dropping the first note).
        attacks = {id(p) for p in cur if id(p) not in started}
        started |= attacks
        for plen in _split_powers(seg_len):
            beats.append((s, plen, cur, attacks))
            attacks = set()          # only the first sub-beat attacks
            s += plen
    return beats


def _apply_technique(note, p) -> None:
    """Write a placed note's technique onto pyguitarpro's NoteEffect.

    pyguitarpro models every guitar technique already -- bend, slide, hammer,
    harmonic, palm mute, let ring, vibrato, staccato, tremolo, trill, grace and
    both hands' fingerings -- so this is a mapping, not an invention. It writes
    no pitch and no timing, which is what keeps it from ever breaking the
    ``pitch == OPEN_MIDI[string] + fret`` invariant the rest of the pipeline
    depends on.

    Hammer-on is the one technique that lands on the *second* note of the pair
    (the note the left hand produces), while a slide lands on the first (the
    note the finger leaves). ``technique.py`` sets them that way.
    """
    t = getattr(p, "technique", None)
    if t is None or t.is_empty():
        return

    eff = note.effect
    if t.hammer or t.pull_off:
        # GP5 stores one flag for both directions; which way the hand moved is
        # carried in the MusicXML writer, where the format can say it.
        eff.hammer = True
    if t.slide:
        # A slide into the next note on the same string. shiftSlideTo is the
        # "finger moves, note keeps sounding" flavour, which is what a legato
        # slide between two placed notes is.
        eff.slides = [gp.SlideType.shiftSlideTo]
    if t.bend:
        semis = max(1, min(12, int(t.bend)))
        eff.bend = gp.BendEffect(
            type=gp.BendType.bend,
            value=semis,
            points=[gp.BendPoint(position=0, value=0),
                    gp.BendPoint(position=12, value=semis)])
    if t.harmonic:
        eff.harmonic = gp.NaturalHarmonic()
    if t.palm_mute:
        eff.palmMute = True
    if t.let_ring:
        eff.letRing = True
    if t.vibrato:
        eff.vibrato = True
    if t.staccato:
        eff.staccato = True
    if t.ghost:
        eff.ghostNote = True


def _emit_beat(voice, sounding, attacks, plen: int) -> None:
    beat = gp.Beat(voice)
    if not sounding:
        beat.status = gp.BeatStatus.empty
        beat.duration = gp.Duration(value=_VALUE_FOR_LEN.get(plen, 8))
        voice.beats.append(beat)
        return

    beat.status = gp.BeatStatus.normal
    beat.duration = gp.Duration(value=_VALUE_FOR_LEN.get(plen, 8))
    # A GP5 beat cannot hold two notes on the same string (physically
    # impossible and it corrupts the file -- Guitar Pro then refuses to open
    # it). Keep one note per string, preferring freshly attacked notes over
    # tie continuations.
    ordered = sorted(sounding, key=lambda p: id(p) not in attacks)
    used: set = set()
    for p in ordered:
        if p.string in used:
            continue
        used.add(p.string)
        note = gp.Note(beat)
        note.string = p.string
        note.value = p.fret
        note.velocity = gp.Velocities.default
        is_attack = id(p) in attacks
        note.type = gp.NoteType.normal if is_attack else gp.NoteType.tie
        # Fingerings are printed once, on the attack. A tie continuation is the
        # same finger still holding the same fret -- repeating the number on
        # every beat it rings would bury the page in digits that say nothing.
        if is_attack:
            note.effect.leftHandFinger = _FINGER.get(p.finger, gp.Fingering.open)
            note.effect.rightHandFinger = _PLUCK_FINGER.get(
                getattr(p, "pluck", ""), gp.Fingering.open)
        # Only the attack carries the technique. A tie continuation is the
        # same physical pluck still ringing, so marking it again would print
        # two "H" symbols for one hammer-on -- and, because _build_beats
        # carries a sounding set across silent slots to tile the measure, the
        # duplication would appear several times per note.
        if is_attack:
            _apply_technique(note, p)
        beat.notes.append(note)
    voice.beats.append(beat)


def _transliterate_cjk(text: str) -> "str | None":
    """Render CJK characters as pinyin so a title stays human-readable inside
    the cp1252-only GP5 format; Latin letters and punctuation pass through
    unchanged. Returns None when pypinyin is unavailable, so the caller can fall
    back to simply dropping the unencodable characters.

    Per-character handling keeps a word like "Melody" intact while turning
    "陶喆" into "Tao Zhe"; the trailing space after each syllable is collapsed
    and any space that landed in front of punctuation is removed afterwards.
    """
    try:
        from pypinyin import pinyin, Style
    except Exception:
        return None
    import re
    out = []
    for ch in text:
        if "\u4e00" <= ch <= "\u9fff":
            syl = pinyin(ch, style=Style.NORMAL, heteronym=False)
            s = syl[0][0] if syl and syl[0] and syl[0][0] else ch
            out.append(s.capitalize())
            out.append(" ")
        else:
            out.append(ch)
    raw = "".join(out)
    raw = re.sub(r"\s+", " ", raw)
    raw = re.sub(r"\s([,.;:!?)\]])", r"\1", raw)
    return raw.strip()


def _gp5_text(text: str) -> str:
    """GP5 stores strings in code page 1252 (Windows Latin-1), so a title with
    anything outside it -- Chinese song names being the obvious case -- cannot
    be written at all: pyguitarpro raises UnicodeEncodeError from deep inside
    the write.

    Rather than drop the unencodable characters (which leaves "Melody ()" where
    the artist's name used to be and looks like a bug), CJK is transliterated to
    pinyin: "Melody (陶喆)" becomes "Melody (Tao Zhe)", still meaningful in
    Guitar Pro. MusicXML/PDF carry the real UTF-8 title regardless.
    """
    if not text:
        return "Resonote"
    try:
        text.encode("cp1252")
        return text
    except UnicodeEncodeError:
        pass
    tl = _transliterate_cjk(text)
    if tl is not None and tl != text:
        # The transliterated title may already be fully cp1252, or may still
        # carry non-CJK unencodables (e.g. an em dash) that we then trim.
        try:
            tl.encode("cp1252")
            return tl
        except UnicodeEncodeError:
            text = tl  # fall through to the cp1252-safe trim pass below
    # Final cp1252-safe pass: keep only holdable characters and trim the
    # dangling punctuation a dropped lead-in leaves behind.
    kept = "".join(c for c in text if _cp1252_ok(c))
    kept = kept.strip().strip(" \t-–—:,/&(").strip()
    return kept or "Resonote"


def _cp1252_ok(ch: str) -> bool:
    try:
        ch.encode("cp1252")
        return True
    except UnicodeEncodeError:
        return False


def to_gp5(placed, out_path, tempo: float = 120, title: str = "Resonote",
           anchor: Optional[float] = None, tuning: Optional[Sequence[int]] = None):
    """Write placed notes to a .gp5 file. Returns out_path.

    ``anchor`` is the timeline position of grid slot 0, in seconds. Leave it
    ``None`` (the usual case) to start the grid at the first note -- that keeps
    an imported tab from gaining a bar of silence in front. Pass a beat time
    when you want the grid to line up with a detected beat grid instead; the
    anchor is still clamped so it never lands *after* the first note.

    ``tuning`` is six MIDI pitches for string 1..6 (highest first). Pass the
    source tuning when re-exporting an imported tab, or the file will claim
    standard tuning and every pitch will come out wrong.
    """
    song = gp.Song()
    stored_title = _gp5_text(title)
    if stored_title != title:
        # Say so out loud: a caller should know the .gp5 heading is a
        # transliteration, while MusicXML/PDF still carry the real UTF-8 title.
        print(f"  [note] .gp5 title {title!r} was transliterated to "
              f"{stored_title!r} (GP5 text is cp1252; Chinese -> pinyin). "
              f"MusicXML and PDF keep the real title.")
    song.title = stored_title
    song.tempo = tempo

    strings = list(tuning) if tuning else list(STANDARD_TUNING)
    if len(strings) != 6:
        raise ValueError(f"tuning must list 6 pitches, got {len(strings)}")

    track = song.tracks[0]
    track.name = "Resonote Guitar"
    # an imported tab has to keep its own tuning: writing a DADGAD tab with
    # standard tuning would shift every pitch
    track.strings = [gp.GuitarString(n, v) for n, v in
                     zip(range(1, 7), strings)]

    ticks_per_sec = QUARTER * tempo / 60.0
    # Start the grid at the first sounding note so the tab has no leading
    # silence (an empty leading beat cannot be read back, see _build_beats).
    if placed:
        first = min(p.onset for p in placed)
        anchor = first if anchor is None else min(anchor, first)
    items = _to_grid(placed, ticks_per_sec, anchor)

    total = max((s + l for s, l, _ in items), default=0)
    total = max(total, SLOTS_PER_MEASURE)
    total = ((total + SLOTS_PER_MEASURE - 1) // SLOTS_PER_MEASURE) * SLOTS_PER_MEASURE

    beats = _build_beats(items, total)
    n_measures = total // SLOTS_PER_MEASURE

    while len(track.measures) < n_measures:
        song.newMeasure()

    for mi in range(n_measures):
        g0 = mi * SLOTS_PER_MEASURE
        voice = track.measures[mi].voices[0]
        for (s, plen, sounding, attacks) in beats:
            if g0 <= s < g0 + SLOTS_PER_MEASURE:
                _emit_beat(voice, sounding, attacks, plen)

    gp.write(song, out_path)
    return out_path


def notes_to_gp5(notes, out_path, tempo: float = 120, title: str = "Resonote"):
    """Convenience: arrange Note list then export."""
    from arrange import arrange
    placed = arrange(notes)
    return to_gp5(placed, out_path, tempo=tempo, title=title)
