"""L5 — Fingerstyle arrangement engine.

This is the product's differentiator. A fingerstyle guitar solo is NOT "a
melody mapped onto the neck" — it is *bass + harmony + melody* woven onto one
instrument. This module consumes the L4 ``AnalysisResult`` and the transcribed
``Note`` list and decides:

  1. ROLE       — which notes are melody / bass / harmony
  2. VOICING    — how chords are laid out on the neck (inversions, voice leading)
  3. JUDGMENT   — the "判断层": a rules skeleton produces a candidate arrangement,
                  then an LLM (or a deterministic rules fallback) reviews it for
                  playability, section density and style. LLM is a first-class
                  interface from M3 onward, not a bolt-on.

Design (per the approved PLAN.md):
  * Rules skeleton always runs and is fully testable with no external deps.
  * The LLM judgment layer is a thin, lazy adapter around an injected callable.
    With no provider configured it raises a clear error instead of pretending.
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from collections import Counter
from dataclasses import dataclass, field
from enum import Enum
from typing import Callable, List, Optional, Sequence, Tuple

from models import Note, Technique
from analysis import AnalysisResult, Chord


# --------------------------------------------------------------------------- #
# Roles & arrangement data model
# --------------------------------------------------------------------------- #
class Role(Enum):
    MELODY = "melody"
    BASS = "bass"
    HARMONY = "harmony"


@dataclass
class RoleNote:
    """A note tagged with its arrangement role."""
    pitch: int
    onset: float
    duration: float
    velocity: int = 100
    role: Role = Role.MELODY
    source: str = ""      # original stem/instrument, or "derived:<chord>"
    label: str = ""       # chord label if derived from a chord
    chord_root: int = -1  # pitch class of the parent chord (for voicing)


@dataclass
class Arrangement:
    melody: List[RoleNote] = field(default_factory=list)
    bass: List[RoleNote] = field(default_factory=list)
    harmony: List[RoleNote] = field(default_factory=list)
    analysis: Optional[AnalysisResult] = None
    key: str = ""
    tempo: float = 120.0
    style: str = "fingerstyle"
    density: str = "full"            # "full" | "light"
    judgment_log: List[str] = field(default_factory=list)


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _pc(midi: int) -> int:
    return midi % 12


def _chord_triad(root_pc: int, quality: str = "") -> List[int]:
    """Return the triad pitch classes for a root, honouring minor/extended hints."""
    if quality and quality[0] == "m" and not quality.startswith("maj"):
        intervals = [0, 3, 7]
    else:
        intervals = [0, 4, 7]
    # if the chord label carries a 7th, include it (for jazz density)
    if quality and ("7" in quality or "6" in quality):
        intervals = intervals + ([10] if quality[0] == "m" else [11])
    return [(root_pc + i) % 12 for i in intervals]


def _nearest_low_pitch(pc: int, lo: int = 40, hi: int = 55) -> int:
    """Lowest playable pitch with this pitch class in [lo, hi] (bass register)."""
    for octv in range(lo // 12, hi // 12 + 1):
        p = octv * 12 + pc
        if lo <= p <= hi:
            return p
    # fallback: clamp into range
    return min(max(lo, pc + 12 * (lo // 12)), hi)


def _nearest_mid_pitch(pc: int, lo: int = 55, hi: int = 72) -> int:
    """Nearest playable pitch with this pitch class in a mid register (harmony)."""
    for octv in range(lo // 12, hi // 12 + 1):
        p = octv * 12 + pc
        if lo <= p <= hi:
            return p
    return min(max(lo, pc + 12 * (lo // 12)), hi)


# --------------------------------------------------------------------------- #
# 1. ROLE assignment
# --------------------------------------------------------------------------- #
def _role_for_instrument(inst: str) -> Optional[Role]:
    """Which arranging role an instrument label implies, or None if the note
    is unlabeled.

    Matching is by word family, not exact string, because the label depends on
    who produced it: demucs says "vocals", MuScriptor says "voice", and the GM
    table would have called the same track "Choir Aahs". An exact match on one
    of those silently drops the others into the melody pile, which is how the
    arrangement ended up doubling the whole mix as a tune and then layering
    derived bass and harmony on top of it.
    """
    s = (inst or "").lower()
    if not s or s == "midi":
        return None
    if any(w in s for w in ("bass",)):
        return Role.BASS
    if any(w in s for w in ("voice", "vocal", "sing", "lead", "melody", "rap")):
        return Role.MELODY
    if any(w in s for w in ("guitar", "piano", "keys", "keyboard", "organ",
                            "synth", "pad", "harp", "celeste", "other",
                            "accompaniment", "harmony", "strings", "brass",
                            "wood", "flute", "violin")):
        return Role.HARMONY
    return None


def assign_roles(notes: Sequence[Note], analysis: Optional[AnalysisResult]) -> Arrangement:
    """Split input notes into melody/bass/harmony, deriving bass+harmony from
    the L4 chord timeline when the input is essentially a single melody line
    (the common case: drag in a song -> we hear the lead, build the rest)."""
    notes = list(notes)
    melody: List[RoleNote] = []
    bass_in: List[RoleNote] = []
    harmony_in: List[RoleNote] = []

    for n in notes:
        rn = RoleNote(pitch=n.pitch, onset=n.onset, duration=n.duration,
                      velocity=n.velocity, source=n.instrument)
        role = _role_for_instrument(n.instrument)
        if role is None:
            role = Role.MELODY       # unlabeled input: assume a bare tune line
        rn.role = role
        {Role.MELODY: melody, Role.BASS: bass_in, Role.HARMONY: harmony_in}[role].append(rn)

    # A real accompaniment track carries its own bass line: the low end of the
    # guitar/piano part IS the bass voice, and filing it under "harmony" left
    # the arrangement with bass=0 -- the product brief asks for melody plus
    # bass support plus sparse harmony. 55 is the same register boundary
    # _nearest_low_pitch() and _nearest_mid_pitch() already share, so there is
    # one definition of "bass register" in this module, not two.
    if not bass_in:
        low = [h for h in harmony_in if h.pitch < 55]
        if low:
            for rn in low:
                rn.role = Role.BASS
            harmony_in = [h for h in harmony_in if h.pitch >= 55]
            bass_in = low

    # A label that names an instrument is not a role. A solo guitar recording
    # labels every note "acoustic_guitar", which files them all under harmony
    # and leaves the arrangement with no melody at all -- and no melody means
    # no tune, which is the one thing the product exists to produce. So when
    # nothing was heard that reads as a tune (voice/vocal/lead), the input is
    # treated as a bare melody line and the accompaniment is derived from the
    # chord timeline below -- exactly what unlabeled input already does. The
    # label still earns its keep on real songs, where voice vs guitar vs bass
    # is the difference between arranging and transcribing.
    if not melody and (bass_in or harmony_in):
        for rn in bass_in + harmony_in:
            rn.role = Role.MELODY
        melody = bass_in + harmony_in
        bass_in, harmony_in = [], []

    # Derive accompaniment only when nothing real was heard to stand in for it.
    has_bass_stem = bool(bass_in)
    has_other_stem = bool(harmony_in)

    derived_bass: List[RoleNote] = []
    derived_harmony: List[RoleNote] = []
    if analysis is not None and analysis.chords and not (has_bass_stem or has_other_stem):
        chords = analysis.chords
        for c in chords:
            if c.label == "N" or c.root < 0:
                continue
            seg_len = max(c.end - c.start, 0.25)
            # BASS: root in low register, one hit per chord segment
            bpc = _nearest_low_pitch(c.root)
            derived_bass.append(RoleNote(
                pitch=bpc, onset=c.start, duration=seg_len,
                velocity=100, role=Role.BASS,
                source=f"derived:{c.label}", label=c.label, chord_root=c.root))
            # HARMONY: triad (or 7th) voiced per chord segment
            for pc in _chord_triad(c.root, c.quality):
                hpc = _nearest_mid_pitch(pc)
                derived_harmony.append(RoleNote(
                    pitch=hpc, onset=c.start, duration=seg_len,
                    velocity=85, role=Role.HARMONY,
                    source=f"derived:{c.label}", label=c.label, chord_root=c.root))

    arrangement = Arrangement(
        melody=melody,
        bass=bass_in + derived_bass,
        harmony=harmony_in + derived_harmony,
        analysis=analysis,
        key=analysis.key if analysis else "",
        tempo=analysis.tempo if analysis else 120.0,
    )
    if derived_bass or derived_harmony:
        arrangement.judgment_log.append(
            f"derived {len(derived_bass)} bass + {len(derived_harmony)} harmony notes "
            f"from {len(analysis.chords)} chords (melody-only input)")
    return arrangement


def fill_bass_gaps(arr: Arrangement, analysis: Optional[AnalysisResult]) -> Arrangement:
    """Give every chord segment a low note even when the AMT only heard the
    bass in part of the song.

    ``assign_roles`` derives accompaniment only for a *bare melody* -- as soon
    as a real bass stem appears anywhere, it trusts it completely and derives
    nothing. On a real recording that is too absolute: MuScriptor heard no
    bass at all in the first 41 seconds of our test song, so 15 chord segments
    in a row had no harmonic floor while the rest of the song had 47 bass
    notes. A one-note-per-segment rule is not the fix either; this bridges the
    gap by adding a short root (and, on long segments, a fifth for the
    alternating-bass figure fingerstyle players actually use) on the beat
    grid, without touching segments the transcription already covers.

    Only runs when real (non-derived) bass notes exist. A bare melody already
    has a fully derived bass from ``assign_roles``, and doubling that up would
    just manufacture same-string collisions.
    """
    chords = getattr(analysis, "chords", None)
    beats = getattr(analysis, "beats", None)
    if not chords or not beats:
        return arr
    real_bass = [b for b in arr.bass
                 if not str(b.source).startswith("derived:")]
    if not real_bass:
        return arr

    tempo = float(getattr(analysis, "tempo", 0) or 0) or 120.0
    beat_len = 60.0 / tempo
    max_pluck = MAX_PLUCK_BY_STYLE.get((arr.style or "").strip().lower(),
                                       DEFAULT_MAX_PLUCK)
    all_notes_now = arr.melody + arr.bass + arr.harmony

    def plucks_near(t: float) -> int:
        return sum(1 for x in all_notes_now
                   if abs(x.onset - t) <= PLUCK_CLUSTER_TOL)

    added: List[RoleNote] = []
    for c in chords:
        if c.label == "N" or c.root < 0:
            continue
        # A real bass note anywhere in this segment means the line is already
        # there; do not double it.
        if any(c.start - 0.15 <= b.onset < c.end for b in real_bass):
            continue
        seg_beats = [t for t in beats if c.start - 1e-6 <= t < c.end - 1e-6]
        if not seg_beats:
            continue
        # One root on the first beat; on a long (two-bar) segment add a fifth
        # halfway through so the low line alternates instead of sitting still.
        long_seg = (c.end - c.start) >= 1.75 * 2 * beat_len
        slots = [seg_beats[0]]
        if long_seg and len(seg_beats) >= 4:
            slots.append(seg_beats[len(seg_beats) // 2])
        for i, t in enumerate(slots):
            if plucks_near(t) >= max_pluck:
                continue                      # do not overfill the picking hand
            pc = c.root if i == 0 else (c.root + 7) % 12
            dur = min(beat_len * 1.5, max(0.05, c.end - t))
            added.append(RoleNote(
                pitch=_nearest_low_pitch(pc), onset=t, duration=dur,
                velocity=90, role=Role.BASS,
                source=f"derived:{c.label}", label=c.label,
                chord_root=c.root))
            all_notes_now.append(added[-1])

    if added:
        arr.bass = sorted(arr.bass + added, key=lambda b: b.onset)
        arr.judgment_log.append(
            f"filled {len(added)} missing bass notes in chord segments "
            f"the transcription left empty (alternating root/fifth)")
    return arr


# --------------------------------------------------------------------------- #
# 2b. TEXTURE — weave the parts in TIME instead of stacking them
# --------------------------------------------------------------------------- #
_MIN_SECTION_BARS = 8


def _section_intensity(melody: Sequence[RoleNote], beat: float) -> dict:
    """Local melodic density per bar, smoothed, as a ratio to the song mean.

    ``analysis.sections`` cannot be used here: under the audio-chord backend
    every bar carries a different chord label, so no run of bars ever repeats
    and the repetition detector collapses the whole song into one giant "A"
    (measured on Melody: 1 section / 118 bars). A published arrangement still
    differentiates a verse from a chorus, so use the thing a listener actually
    hears -- how busy the melody is around this bar. Chorus melody lines carry
    more attacks than verses.

    Songs shorter than ``_MIN_SECTION_BARS`` have no meaningful sections at
    all; an empty map keeps the plain weave for short clips and unit fixtures.
    """
    if not melody or beat <= 0:
        return {}
    bar = 4.0 * beat
    counts = Counter(int(n.onset // bar) for n in melody)
    last = max(counts)
    if last < _MIN_SECTION_BARS:
        return {}
    raw = {b: sum(counts.get(b + d, 0) for d in (-2, -1, 0, 1, 2)) / 5.0
           for b in range(last + 1)}
    mean = sum(raw.values()) / len(raw)
    if mean <= 0:
        return {}
    return {b: v / mean for b, v in raw.items()}


def weave_texture(arr: Arrangement, analysis: Optional[AnalysisResult],
                  harmony_per_beat: int = 1,
                  max_per_slot: int = 1,
                  roll: bool = True,
                  dense_threshold: float = 1.05,
                  dense_extra: int = 1,
                  roll_extra: int = 2,
                  roll_every: int = 1,
                  roll_min_occupied: int = 2,
                  max_notes_per_slot: int = 4) -> Arrangement:
    """Spread a block-chord arrangement into a fingerstyle texture.

    Why this exists
    ---------------
    AMT transcribes a *mix*: at a chord attack it reports every sounding note
    with (almost) the same onset. L5 used to keep those onsets, so 78% of all
    struck events were 2-4 notes stacked on the beat and the off-beats were
    empty. A human fingerstyle arrangement does the opposite. The classic
    Travis picking figure (Merle Travis / Chet Atkins, see e.g. Guitar Wiz's
    "Travis Picking", Guitar Alliance's pattern lesson, Guitar World's
    "fingerstyle blues with alternating bass and melody") is:

        thumb  - alternating root/fifth on the BEATS (steady quarter pulse)
        fingers - chord tones and melody on the OFF-BEATS in between

    and published arrangements state it plainly: "bring out the melody (upward
    stems) and have the accompaniment provide a flowing harmony of arpeggiated
    chords underneath" (Marv Pontkalleg arrangement notes, HubPages).

    So the rule here is: leave the melody line and the bass exactly where the
    transcription put them, keep ONE chord tone per beat on the off-beat, and
    leave the rest out. This is arrangement, not transcription -- a solo
    guitar cannot voice a full mix, and published arrangements routinely
    reduce the harmony this way. No note is added and no pitch is changed;
    only harmony notes are dropped or re-timed, so the melody (the part with
    a ground truth) survives untouched.

    Durations are shortened to one eighth as well. A chord tone that keeps its
    original two-beat sustain would (a) seal the string against the next note
    in L6's collision pass and (b) cross barlines, which is what makes
    MuseScore draw the parallel tie arcs over sustained block chords.

    Two things keep the result from being TOO thin. Human GuitarSet takes
    average 2.90 notes/beat and 1.72 notes per struck event: they mostly play
    single lines, but roughly a third of their attacks are 3-note rolled
    chords. So:

      * Section curve -- busy bars (local melody density above the song mean)
        keep one extra chord tone per beat. This is the verse/chorus density
        difference, derived from the notes rather than from section letters.
      * Roll chords -- on the downbeat of a busy bar, one more chord tone is
        kept AT ITS ORIGINAL ONSET, together with the bass. That prints as a
        single <chord> (a rolled chord) instead of a column of separate
        attacks. Keeping the original onset also matters for accuracy: the
        end-to-end eval matches (pitch, onset) against a ~135 ms window, so a
        roll voice must never be re-timed.

    Every voice still comes from the transcription: no pitch is invented, no
    melody or bass note is touched, and ``max_notes_per_slot`` keeps a roll
    within the four fingers a player actually has.
    """
    if analysis is None or not arr.harmony:
        return arr
    tempo = float(getattr(analysis, "tempo", 0) or 0) or 120.0
    eighth = 30.0 / tempo                 # one eighth grid slot, seconds
    beat = 60.0 / tempo
    if eighth <= 0:
        return arr

    def slot_of(t: float) -> int:
        return max(0, int(round(t / eighth)))

    # Fixed voices: the tune and the bass stay exactly where the transcription
    # heard them. A transcription of a full mix reports 4-6 chord tones at each
    # attack; one guitar cannot play all of them in a solo arrangement, and a
    # published arrangement keeps only the ones that carry the harmony.
    occupied: dict[int, int] = {}
    for role in ("melody", "bass"):
        for rn in getattr(arr, role):
            s = slot_of(rn.onset)
            occupied[s] = occupied.get(s, 0) + 1

    chords = list(getattr(analysis, "chords", None) or [])

    def chord_tones(t: float) -> set:
        for c in chords:
            if c.start - 1e-6 <= t < c.end and getattr(c, "label", "N") != "N":
                return set(_chord_triad(c.root, c.quality))
        return set()

    # One chord tone per beat, on the off-beat. That is the "band in one
    # guitar" reduction: bass on the beat, a chord tone between beats, melody
    # on top. Everything else is deliberately left out -- not moved to another
    # slot, because moving it just turns one 4-note stack into two 2-note
    # stacks and the texture is still blocky (measured: chord_ratio got WORSE,
    # 0.778 -> 0.890, on the first attempt at this function).
    by_beat: dict[int, List[RoleNote]] = {}
    for h in arr.harmony:
        by_beat.setdefault(int(h.onset / beat), []).append(h)

    intensity = _section_intensity(arr.melody, beat)
    kept: List[RoleNote] = []
    dropped = 0
    moved = 0
    rolls = 0
    dense_beats = 0
    for bi, grp in sorted(by_beat.items()):
        tones = chord_tones(bi * beat + 0.001)

        def rank(h: RoleNote):
            # A chord tone first, then the louder note, then one near the
            # middle of the fretboard (avoids the high-position clutter).
            return (0 if h.pitch % 12 in tones else 1,
                    -h.velocity, abs(h.pitch - 64))

        bar_idx = bi // 4                     # 4/4 grid, same as _build_bars
        dense = bool(intensity) and intensity.get(bar_idx, 0.0) >= dense_threshold
        if dense:
            dense_beats += 1
        # A rolled chord goes on the downbeat together with the bass, but only
        # where there is still a finger free for it.
        downbeat_slot = slot_of(bi * beat)
        # Prefer thickening a chord that is ALREADY there. Human takes have a
        # third of their attacks stacked, averaging ~3 notes per stack; adding
        # a voice to an existing 2-note attack raises mean_simultaneous without
        # raising chord_ratio, whereas rolling onto a lone bass note creates a
        # NEW stacked attack and pushes the chord ratio above the human value.
        is_roll = (roll and dense and bi % max(1, roll_every) == 0 and
                   occupied.get(downbeat_slot, 0) >= roll_min_occupied and
                   occupied.get(downbeat_slot, 0) + roll_extra
                   <= max_notes_per_slot)
        # On a roll beat the extra voices belong IN the chord, not scattered
        # over the off-beats. Sending dense_extra off-beat as well would split
        # one 3-note rolled chord into a 2-note chord plus a stray single --
        # human takes average ~3 notes per stacked event, not ~2.
        plain = harmony_per_beat + (dense_extra if dense and not is_roll else 0)
        budget = plain + (roll_extra if is_roll else 0)
        selected = sorted(grp, key=rank)[:budget]
        dropped += len(grp) - len(selected)
        for j, h in enumerate(selected):
            # Only a note already ON the downbeat can join the roll. Moving an
            # off-beat note onto it would change its onset by a full eighth
            # (270 ms here), well outside the eval's ~135 ms tolerance.
            if (is_roll and j >= plain
                    and slot_of(h.onset) == downbeat_slot):
                # A roll voice keeps its original onset, so the end-to-end
                # eval sees the same (pitch, onset) pair the transcription
                # reported; it also prints as one <chord> with the bass.
                s = downbeat_slot
                if occupied.get(s, 0) >= max_notes_per_slot:
                    dropped += 1
                    continue
                occupied[s] = occupied.get(s, 0) + 1
                h.duration = min(h.duration, eighth * 0.9)
                kept.append(h)
                rolls += 1
                continue
            offbeat = 2 * bi + 1
            candidates = [offbeat + d for d in
                          (0, -1, 1, 2, -2, 3, -3, 4, -4)]
            candidates.append(slot_of(h.onset))
            candidates = sorted({s for s in candidates if s >= 0},
                                key=lambda s: (0 if s % 2 else 1,
                                               abs(s - offbeat)))
            # A genuinely EMPTY slot is worth more than a merely legal one:
            # putting a chord tone on a slot that already has the melody
            # creates another stacked attack. Only when no empty slot is
            # nearby do we accept a shared slot (up to max_per_slot), and
            # only when even that fails do we leave the beat silent.
            chosen = next((s for s in candidates
                           if occupied.get(s, 0) == 0), None)
            if chosen is None:
                chosen = next((s for s in candidates
                               if occupied.get(s, 0) < max_per_slot), None)
            if chosen is None:            # no room: silence, not a stack
                dropped += 1
                continue
            occupied[chosen] = occupied.get(chosen, 0) + 1
            if chosen != slot_of(h.onset):
                moved += 1
                h.onset = chosen * eighth
            h.duration = min(h.duration, eighth * 0.9)
            kept.append(h)

    arr.harmony = sorted(kept, key=lambda x: x.onset)
    arr.judgment_log.append(
        f"wove texture: kept {len(kept)}/{len(kept) + dropped} harmony notes "
        f"({moved} moved to off-beats, {dropped} left out for breathing room); "
        f"section curve: {dense_beats} busy beats; {rolls} rolled-chord voices "
        f"on downbeats; melody and bass unchanged")
    return arr


# --------------------------------------------------------------------------- #
# 2c. LEGATO DESIGN — decide the ornaments instead of hoping for them
# --------------------------------------------------------------------------- #
def design_legato(placed, analysis, per_bar: int = 1) -> int:
    """Choose which note pairs are played as ONE left-hand motion.

    ``technique.infer_techniques`` only inspects what the arrangement happened
    to leave behind. Weaving shortened every chord tone to 0.9 of an eighth so
    no two notes ever touched, which killed 473 of the 1227 same-string pairs
    on Melody and dropped the printed techniques from 107 to 47. That is an
    arrangement decision, not an inference problem: a published arrangement
    *places* a hammer-on where it wants one.

    This runs after L6 (a legato is a property of one string's timeline, so the
    string/fret must already be known) and decides a small, deliberate number
    of pairs per bar. The chosen first note is lengthened so it rings exactly
    until the second begins -- the string never stops sounding. The SYMBOL is
    still written by ``technique.infer_techniques``, which is the single place
    that knows whether a touching pair is a hammer, a pull or a slide; L5
    decides WHERE, not WHAT. No note is added, no pitch or onset moves, so the
    end-to-end accuracy score is untouched.

    Returns the number of designed pairs.
    """
    if not placed or per_bar <= 0:
        return 0
    tempo = float(getattr(analysis, "tempo", 0) or 0) or 120.0
    beat = 60.0 / tempo
    eighth = beat / 2.0
    bar = 4.0 * beat

    by_string = {}
    for p in sorted(placed, key=lambda n: (n.onset, n.pitch)):
        by_string.setdefault(p.string, []).append(p)

    candidates = []
    for seq in by_string.values():
        for a, b in zip(seq, seq[1:]):
            dt = b.onset - a.onset
            if dt <= 1e-6 or dt > beat + 1e-6:
                continue                       # two separate plucks
            gap = b.onset - (a.onset + a.duration)
            # Skip pairs that ALREADY touch: infer_techniques marks those on
            # its own, and spending a bar's budget on them would leave the
            # genuinely gapped pairs (the ones weaving created with its 0.9
            # duration) untouched -- measured: 37 "designed" pairs, only 10
            # durations changed, technique count did not move at all.
            if gap < 0.01 or gap > beat + 1e-6:
                continue                       # touching, overlapping, or too far
            step = b.fret - a.fret
            # L5 is allowed to DESIGN a 2-fret hammer/pull (5h7 is one of the
            # most common ornaments in published fingerstyle charts), which
            # the conservative post-hoc inference deliberately refuses -- it
            # cannot tell a designed ornament from an ordinary fingering move.
            # Here the per-bar budget is what keeps such symbols rare.
            if 1 <= abs(step) <= 2:
                kind = "hammer" if step > 0 else "pull"
            elif (3 <= abs(step) <= 5 and a.fret > 0 and b.fret > 0
                  and a.duration <= eighth + 1e-6):
                kind = "slide"
            else:
                continue                       # a fingering change, not a legato
            # Prefer the accompaniment -> melody handoff the weave created;
            # that is where a real player uses a hammer/pull/slide.
            weave_bonus = 0 if "harmony" in (a.role, b.role) else 1
            candidates.append((int(a.onset // bar), weave_bonus,
                               gap, dt, a, b, kind))

    used = Counter()
    marked = 0
    for bar_idx, _bonus, _gap, _dt, a, b, kind in sorted(
            candidates, key=lambda c: (c[0], c[1], c[2], c[3])):
        if used[bar_idx] >= per_bar:
            continue
        a.duration = b.onset - a.onset          # make the pair TOUCH
        # L5 writes the symbol itself: it DECIDED this pair is an ornament,
        # including the 2-fret steps that infer_techniques refuses to guess.
        # infer_techniques still runs afterwards for the naturally touching
        # pairs, and skips anything already marked (see below).
        if kind == "slide":
            if a.technique is None:
                a.technique = Technique()
            a.technique.slide = b.fret
        else:
            if b.technique is None:
                b.technique = Technique()
            if kind == "hammer":
                b.technique.hammer = True
            else:
                b.technique.pull_off = True
        used[bar_idx] += 1
        marked += 1
    design_legato.last_count = marked
    return marked


design_legato.last_count = 0


# --------------------------------------------------------------------------- #
# 2. VOICING (voice leading for harmony)
# --------------------------------------------------------------------------- #
def voice(arr: Arrangement) -> Arrangement:
    """Smooth the harmony voice leading: for consecutive chord stabs pick the
    inversion whose voicing is closest (in pitch) to the previous one."""
    if not arr.harmony:
        return arr

    # group harmony notes by onset (chord events)
    events: List[Tuple[float, List[RoleNote]]] = []
    by_onset: dict[float, List[RoleNote]] = {}
    for h in sorted(arr.harmony, key=lambda x: x.onset):
        key = round(h.onset, 4)
        by_onset.setdefault(key, []).append(h)
    events = [(t, by_onset[t]) for t in sorted(by_onset)]

    prev_voicing: Optional[List[int]] = None
    new_harmony: List[RoleNote] = []
    for _, grp in events:
        # collect the pitch classes present
        pcs = sorted({(n.pitch % 12) for n in grp})
        if not pcs:
            continue
        # try inversions: rotate the pitch-class set, re-voice into mid register
        best: Optional[List[int]] = None
        best_cost = float("inf")
        for shift in range(len(pcs)):
            rotated = pcs[shift:] + pcs[:shift]
            voicing = [_nearest_mid_pitch(pc) for pc in rotated]
            cost = 0.0 if prev_voicing is None else sum(
                abs(a - b) for a, b in zip(voicing, prev_voicing[:len(voicing)]))
            if cost < best_cost:
                best_cost = cost
                best = voicing
        if best is not None:
            prev_voicing = best
            for n, p in zip(sorted(grp, key=lambda x: x.pitch), best):
                n.pitch = p
                new_harmony.append(n)
    arr.harmony = new_harmony
    arr.judgment_log.append("applied harmony voice leading (min movement between chords)")
    return arr


# --------------------------------------------------------------------------- #
# 3. JUDGMENT layer (rules skeleton + LLM adapter)
# --------------------------------------------------------------------------- #
@dataclass
class Edit:
    """A judgment edit. Both the rule layer and the LLM layer emit these so they
    are interchangeable."""
    op: str            # "drop" | "keep" | "set_density" | "set_style"
    target: str = ""   # role name, "all", or "section:<label>"
    value: object = None
    reason: str = ""


def _thin_harmony(arr: Arrangement, reason: str) -> List[Edit]:
    """Halve the harmony: drop every other harmony onset.

    One definition, used by both the rules layer and the density edit applied
    in _apply_edits(), so a reviewer asking for "light" gets exactly what the
    rules consider light rather than a second, drifting interpretation of it.
    """
    onsets = sorted({round(h.onset, 4) for h in arr.harmony})
    return [Edit("drop", "harmony", o, reason)
            for idx, o in enumerate(onsets) if idx % 2 == 1]


def _rule_judge(arr: Arrangement, instructions: str = "") -> List[Edit]:
    """Deterministic rules skeleton. Produces edits for playability/density/style."""
    edits: List[Edit] = []
    instr = (instructions or "").lower()

    # --- density from instructions ---
    density = "full"
    if any(w in instr for w in ("easy", "simpler", "simple", "light", "初学者", "简单")):
        density = "light"
    if any(w in instr for w in ("full", "dense", "fuller", "饱满", "完整")):
        density = "full"
    edits.append(Edit("set_density", "all", density,
                      f"density from instructions -> {density}"))

    # --- style from instructions ---
    style = "fingerstyle"
    if "jazz" in instr:
        style = "jazz"
    elif "folk" in instr or "民谣" in instr:
        style = "folk"
    elif "classical" in instr or "古典" in instr:
        style = "classical"
    edits.append(Edit("set_style", "all", style, f"style -> {style}"))

    # --- playability: light density is *applied* by _apply_edits, so the rules
    # only state the intent. Emitting the drops here as well would halve the
    # harmony twice. ---

    # --- drop very low-velocity harmony notes (noise) ---
    for h in arr.harmony:
        if h.velocity < 50:
            edits.append(Edit("drop", "harmony", round(h.onset, 4),
                              "rules: dropped low-velocity harmony note"))
    return edits


def _apply_edits(arr: Arrangement, edits: List[Edit]) -> Arrangement:
    for e in edits:
        if e.op == "set_density":
            arr.density = e.value
            if e.value == "light":
                # Applying it, not just recording it. Until now a reviewer or
                # an LLM saying "light" set a flag nothing read -- only the
                # rules layer thinned anything, by emitting explicit drops.
                # So the judgment layer's headline lever was cosmetic.
                arr = _apply_edits(arr, _thin_harmony(
                    arr, "light density: thin harmony to every other chord"))
        elif e.op == "set_style":
            arr.style = e.value
        elif e.op == "drop" and e.target == "harmony":
            o = e.value
            before = len(arr.harmony)
            arr.harmony = [h for h in arr.harmony if round(h.onset, 4) != o]
            if len(arr.harmony) < before:
                arr.judgment_log.append(f"judgment: dropped harmony @ {o}s ({e.reason})")
    return arr


class LLMJudgmentLayer:
    """Lazy adapter: an LLM acts as the review/judgment layer.

    The LLM is given the candidate arrangement + analysis + the user's natural
    language instructions, and returns a list of :class:`Edit` ops. This is the
    exact contract the rules layer satisfies, so the two are drop-in replaceable.

    No provider is configured in this environment, so ``review`` raises a clear
    error rather than silently faking an LLM decision.
    """

    def __init__(self, llm_fn: Optional[Callable[[str], List[Edit]]] = None):
        self._llm_fn = llm_fn

    def review(self, arr: Arrangement, instructions: str = "") -> List[Edit]:
        if self._llm_fn is None:
            raise RuntimeError(
                "LLM judgment layer requested but no LLM client is configured.\n"
                "Inject an `llm_fn(prompt: str) -> List[Edit]` via LLMJudgmentLayer(llm_fn=...),\n"
                "or use backend='rules' / 'auto'. The rules layer is the deterministic fallback.")
        prompt = self._build_prompt(arr, instructions)
        return self._llm_fn(prompt)

    @staticmethod
    def _build_prompt(arr: Arrangement, instructions: str) -> str:
        def sample(notes, k: int = 10) -> str:
            out = [f"{n.role.value}@{round(n.onset, 2)}s p{n.pitch}" for n in notes[:k]]
            return ", ".join(out) if out else "(none)"

        lines = [
            "You are the musical judgment layer of a fingerstyle guitar arranger.",
            "Given the candidate arrangement below and the user's instruction, return edits.",
            f"Key: {arr.key or 'unknown'}  Tempo: {arr.tempo} BPM  Style: {arr.style}",
            f"Melody notes: {len(arr.melody)}  Bass: {len(arr.bass)}  Harmony: {len(arr.harmony)}",
            f"Melody sample: {sample(arr.melody)}",
            f"Bass sample: {sample(arr.bass)}",
            f"Harmony sample: {sample(arr.harmony)}",
            f"User instruction: {instructions!r}",
            "",
            "Supported edit ops (return a JSON object {\"edits\":[...]}):",
            '  {"op":"set_density","target":"all","value":"full"|"light","reason":"..."}',
            '  {"op":"set_style","target":"all","value":"fingerstyle"|"folk"|"jazz"|"classical","reason":"..."}',
            '  {"op":"drop","target":"harmony","value":<onset_seconds_float>,"reason":"..."}',
            '  {"op":"keep","target":"all","reason":"..."}',
            "Only output the JSON. Interpret the instruction musically "
            "(e.g. '副歌低音再饱满点' -> fuller density; '简单一点' -> light density).",
            "IMPORTANT: 'fuller / denser / 饱满 / richer' means KEEP or ADD harmony — "
            "never emit drop for those. Use drop only for 'simpler / lighter / sparser / 简单'.",
            "If you set density to full, do not drop any harmony.",
        ]
        return "\n".join(lines)


# --------------------------------------------------------------------------- #
# LLM client adapter (OpenAI-compatible, env-configured, zero extra deps)
# --------------------------------------------------------------------------- #
def load_env_file(path: Optional[str] = None) -> dict:
    """Populate os.environ from a ``.env`` file (KEY=VALUE lines).

    Without this the LLM layer could never engage: is_llm_configured() reads
    the process environment, and a .env sitting next to the code is not part
    of it until something loads it. Variables already set in the environment
    win, so a shell export still overrides the file.

    Returns the variables that were actually set (empty if the file is
    missing).
    """
    if path is None:
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env")
    loaded: dict = {}
    if not os.path.exists(path):
        return loaded
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, _, value = line.partition("=")
            key = key.strip()
            value = value.strip().strip('"').strip("'")
            if not key or key in os.environ:
                continue
            os.environ[key] = value
            loaded[key] = value
    return loaded


def is_llm_configured() -> bool:
    """True if a provider API key is present in the environment."""
    return bool(os.environ.get("RESONOTE_LLM_API_KEY"))


def _call_llm(prompt: str) -> str:
    """Call an OpenAI-compatible /chat/completions endpoint via stdlib urllib.

    Raises a clear RuntimeError on any failure rather than returning a fake
    judgment. Requires RESONOTE_LLM_API_KEY; optionally RESONOTE_LLM_BASE_URL
    (default https://api.openai.com/v1) and RESONOTE_LLM_MODEL (default gpt-4o-mini).
    """
    api_key = os.environ.get("RESONOTE_LLM_API_KEY")
    if not api_key:
        raise RuntimeError(
            "LLM judgment requested but RESONOTE_LLM_API_KEY is not set.\n"
            "Set RESONOTE_LLM_BASE_URL (default https://api.openai.com/v1), "
            "RESONOTE_LLM_API_KEY and RESONOTE_LLM_MODEL, then retry.")
    base = os.environ.get("RESONOTE_LLM_BASE_URL", "https://api.openai.com/v1").rstrip("/")
    model = os.environ.get("RESONOTE_LLM_MODEL", "gpt-4o-mini")
    url = f"{base}/chat/completions"
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.2,
    }
    # `response_format` is NOT universally supported: OpenAI accepts it,
    # MiniMax rejects it with 400 ("unknown response_format type 'json_object'").
    # Opt in explicitly (RESONOTE_LLM_JSON_MODE=1) — otherwise we ask for JSON
    # in the prompt and _parse_edits strips code fences / prose.
    if os.environ.get("RESONOTE_LLM_JSON_MODE", "").lower() in ("1", "true", "yes"):
        payload["response_format"] = {"type": "json_object"}
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, method="POST")
    req.add_header("Content-Type", "application/json")
    req.add_header("Authorization", f"Bearer {api_key}")
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            body = json.loads(resp.read().decode("utf-8"))
    except urllib.error.URLError as e:
        raise RuntimeError(f"LLM request failed: {e}") from e
    try:
        return body["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError) as e:
        raise RuntimeError(f"Unexpected LLM response shape: {e} ({body})") from e


def _strip_json_fences(text: str) -> str:
    """Remove markdown code fences (```json ... ```) that many models add."""
    t = (text or "").strip()
    if not t.startswith("```"):
        return t
    lines = t.splitlines()
    if lines and lines[0].lstrip().startswith("```"):
        lines = lines[1:]
    if lines and lines[-1].rstrip().startswith("```"):
        lines = lines[:-1]
    return "\n".join(lines).strip()


def _parse_edits(text: str) -> List[Edit]:
    """Parse the LLM's JSON response into Edit objects.

    Tolerates markdown code fences and surrounding prose (providers such as
    MiniMax wrap JSON in ```json fences and cannot be asked for json_object
    mode). Raises a clear RuntimeError when nothing parseable is found.
    """
    raw = text or ""
    candidates = [raw, _strip_json_fences(raw)]
    # last resort: slice out the outermost JSON object / array
    for opener, closer in (("{", "}"), ("[", "]")):
        i, j = raw.find(opener), raw.rfind(closer)
        if i != -1 and j != -1 and j > i:
            candidates.append(raw[i:j + 1])

    last_err: Optional[Exception] = None
    for cand in candidates:
        try:
            data = json.loads(cand)
        except json.JSONDecodeError as e:
            last_err = e
            continue
        return _edits_from_json(data, cand)

    raise RuntimeError(
        f"LLM did not return valid JSON ({last_err}).\nraw: {raw[:500]}")


def _edits_from_json(data, raw: str) -> List[Edit]:
    if isinstance(data, dict) and "edits" in data:
        items = data["edits"]
    elif isinstance(data, list):
        items = data
    else:
        raise RuntimeError(
            f"LLM JSON must be a list of edits or {{\"edits\":[...]}}; got: {raw[:200]}")
    edits: List[Edit] = []
    for it in items:
        if not isinstance(it, dict):
            continue
        op = it.get("op")
        if op not in ("drop", "set_density", "set_style", "keep"):
            edits.append(Edit("keep", "all", None, f"llm-unknown-op:{op}"))
            continue
        edits.append(Edit(op=op, target=it.get("target", "all"),
                          value=it.get("value"), reason=it.get("reason", "")))
    return edits


def make_llm_fn() -> Callable[[str], List[Edit]]:
    """Build a prompt -> Edits callable for LLMJudgmentLayer from env config."""
    def fn(prompt: str) -> List[Edit]:
        return _parse_edits(_call_llm(prompt))
    return fn


def _sanitize_edits(edits: List[Edit], arr: Arrangement) -> List[Edit]:
    """Deterministic guard against self-contradicting LLM output.

    LLMs (especially smaller ones) happily emit `set_density: full` and then
    `drop harmony`, which thins the arrangement — the exact opposite of what
    the user asked. Resolve the final density from the edits themselves and
    suppress destructive harmony drops when it comes out as "full".
    """
    density = arr.density
    for e in edits:
        if e.op == "set_density" and e.value in ("full", "light"):
            density = e.value
    if density != "full":
        return edits
    kept = [e for e in edits if not (e.op == "drop" and e.target == "harmony")]
    if len(kept) != len(edits):
        kept.append(Edit("keep", "all", None,
                         "sanitizer: suppressed harmony drops (density=full)"))
    return kept


# How many strings two hands can start at the same instant, per style.
MAX_PLUCK_BY_STYLE = {"fingerstyle": 4, "sparse": 3, "strum": 6}
DEFAULT_MAX_PLUCK = 4
# Per-onset budget. A guitar melody is one line and there is one bass; whatever
# is left over goes to the chord voices. Budgeting per role (instead of a flat
# global cap) stops a dense AMT melody from starving the accompaniment.
PLUCK_ROLE_BUDGET = {"melody": 1, "bass": 1}
# Onsets closer than this are perceptually (and after quantisation) one event.
PLUCK_CLUSTER_TOL = 0.05
# Which role wins when a cluster has to be thinned (lower = keep first).
_PLUCK_ROLE_RANK = {"melody": 0, "bass": 1, "harmony": 2}


def cap_concurrent_plucks(arr: Arrangement,
                          max_pluck: Optional[int] = None) -> Arrangement:
    """Limit how many notes are freshly plucked at the same instant.

    A guitarist has two hands: you can *hold* six strings (that is just a
    chord ringing), but you can only *start* a few of them at once. Dense AMT
    output violates this constantly — 5-6 plucks on every eighth note — which
    yields a tab that is structurally valid yet unplayable.

    Notes are clustered by onset, ranked by role (melody > bass > harmony) and
    then by velocity, and everything past ``max_pluck`` is dropped.
    """
    if max_pluck is None:
        max_pluck = MAX_PLUCK_BY_STYLE.get((arr.style or "").strip().lower(),
                                           DEFAULT_MAX_PLUCK)
    if max_pluck <= 0:
        return arr

    grouped = [(rn, role) for role in ("melody", "bass", "harmony")
               for rn in getattr(arr, role)]
    if not grouped:
        return arr

    # cluster by onset (tolerance-based, so near-simultaneous notes group too)
    clusters: List[List] = []
    for rn, role in sorted(grouped, key=lambda x: (x[0].onset, x[1])):
        if clusters and rn.onset - clusters[-1][0][0].onset <= PLUCK_CLUSTER_TOL:
            clusters[-1].append((rn, role))
        else:
            clusters.append([(rn, role)])

    keep_ids = set()
    dropped = 0
    for cl in clusters:
        if len(cl) <= max_pluck:
            for rn, _ in cl:
                keep_ids.add(id(rn))
            continue
        by_role: dict = {}
        for rn, role in cl:
            by_role.setdefault(role, []).append(rn)

        kept: List = []
        for role, budget in PLUCK_ROLE_BUDGET.items():
            lst = sorted(by_role.get(role, []), key=lambda x: (-x.velocity, -x.pitch))
            kept += lst[:budget]
            by_role[role] = lst[budget:]

        # leftover budget goes to the chord voices (loudest / highest first)
        left = max(0, max_pluck - len(kept))
        harm = sorted(by_role.get("harmony", []), key=lambda x: (-x.velocity, -x.pitch))
        kept += harm[:left]

        for rn in kept:
            keep_ids.add(id(rn))
        dropped += len(cl) - len(kept)

    for role in ("melody", "bass", "harmony"):
        setattr(arr, role, [rn for rn in getattr(arr, role)
                            if id(rn) in keep_ids])
    if dropped:
        arr.judgment_log.append(
            f"capped simultaneous plucks at {max_pluck} "
            f"({arr.style}) -> dropped {dropped} notes for playability")
    return arr


def _log_edits(arr: Arrangement, edits: List[Edit], prefix: str) -> None:
    """Every judgment must be inspectable, whoever made it: the rules layer, a
    provider's LLM and an external reviewer all report through here."""
    for e in edits:
        line = f"{prefix}: {e.op}"
        if e.target:
            line += f" {e.target}"
        if e.value is not None:
            line += f" = {e.value}"
        if e.reason:
            line += f" ({e.reason})"
        arr.judgment_log.append(line)


def make_file_fn(path: str) -> Callable[[str], List[Edit]]:
    """An 'LLM' that is really a reviewed file of edits.

    Same contract as make_llm_fn() and the same tolerant parser, so the prompt
    it answers, the guardrails in _sanitize_edits() and the logging are shared
    rather than reimplemented. Lets a judgment be produced by a human, by this
    agent, or by any model without an API key in the loop -- and keeps the
    decision as a reviewable artifact next to the score.
    """
    def fn(prompt: str) -> List[Edit]:
        if not os.path.exists(path):
            raise RuntimeError(f"judgment file not found: {path}")
        with open(path, encoding="utf-8") as f:
            return _parse_edits(f.read())
    return fn


def judge(arr: Arrangement, instructions: str = "", backend: str = "auto",
          edits_file: str = "") -> Arrangement:
    """Run the judgment layer. backend: 'auto' | 'rules' | 'llm' | 'file'.

    'llm' and 'file' are LAYERED on top of the rules, not a replacement for
    them. The rules encode physical pruning (drop low-velocity harmony, respect
    the pluck cap); a reviewer expresses intent. Measured before this was
    arranged: asking a reviewer for a *lighter* arrangement produced 199 notes
    against the rules' 189, because choosing the reviewer had skipped the rules
    layer and its 11 harmony drops with it. Intent on top of a playable
    baseline; never instead of it.
    """
    if backend == "auto":
        backend = "rules"   # rules is the always-available fallback
    if backend == "rules":
        edits = _rule_judge(arr, instructions)
        arr.judgment_log.append("judged by RULES layer")
        return _apply_edits(arr, edits)
    if backend in ("file", "llm"):
        base = _rule_judge(arr, instructions)
        arr.judgment_log.append("judged by RULES layer (baseline)")
        _log_edits(arr, base, "rules edit")
        arr = _apply_edits(arr, base)
        if backend == "file":
            fn = make_file_fn(edits_file)
            src = os.path.basename(edits_file)
        else:
            fn = make_llm_fn()
            src = "LLM"
        try:
            edits = _sanitize_edits(
                LLMJudgmentLayer(llm_fn=fn).review(arr, instructions), arr)
        except Exception as e:      # provider down / bad JSON / bad file
            # graceful degradation: the user still gets a tab, but must SEE
            # that the reviewer did not participate this run
            arr.judgment_log.append(
                f"{src} reviewer FAILED ({type(e).__name__}: {e}) -> shipped "
                f"the RULES baseline only")
            return arr
        arr.judgment_log.append(f"judged by {src} reviewer, on top of rules")
        _log_edits(arr, edits, f"{src} edit")
        return _apply_edits(arr, edits)
    raise ValueError(f"unknown judgment backend: {backend!r}")


# --------------------------------------------------------------------------- #
# Public orchestration
# --------------------------------------------------------------------------- #
def build_arrangement(notes: Sequence[Note],
                      analysis: Optional[AnalysisResult] = None,
                      instructions: str = "",
                      judge_backend: str = "auto",
                      style: str = "fingerstyle",
                      edits_file: str = "") -> Arrangement:
    """assign_roles -> voice -> judge. Produces the final Arrangement."""
    arr = assign_roles(notes, analysis)
    arr.style = style
    arr = voice(arr)
    arr = judge(arr, instructions, judge_backend, edits_file=edits_file)
    arr = cap_concurrent_plucks(arr)
    return arr


def all_notes(arr: Arrangement) -> List[RoleNote]:
    """Flatten the arrangement into a single note list (for fingering)."""
    return arr.melody + arr.bass + arr.harmony
