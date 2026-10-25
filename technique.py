"""Which placed notes are played with a technique, rather than picked plain.

This is the *inference* half of the technique feature; the other half is
rendering, in ``gp_export`` (pyguitarpro ``NoteEffect``) and
``musicxml_export`` (``<notations><technical>``). Splitting them matters: the
renderers are exact and complete already, so nothing here can be "fixed" by
making the writer smarter -- the uncertainty is entirely in the judgement.

What can be inferred, and what cannot
-------------------------------------
Reliably inferable from timing + string + pitch alone:

* **hammer-on / pull-off** -- two notes on the *same string*, the second
  starting within one eighth of the first ending, exactly one semitone apart,
  both fretted. That is the physical signature of a left-hand-only transition:
  the string never re-sounds, so the second note needs no right-hand pluck.

* **slide** -- same shape but a wider step (2-5 semitones) with the first note
  short, i.e. the finger travels along the neck instead of hopping.

Everything else is *not* inferable from a note list and is deliberately absent:
bends (need the pitch contour, which the AMT backend destroys), palm muting
(needs the picking hand), vibrato, harmonics, and grace notes. Faking those
would put a wrong instruction on the page, which is worse than no instruction.

Accuracy, honestly
-------------------
The strict conditions keep the false-positive rate low but not zero. A
genuinely picked 1-semitone step on the same string, a sixteenth apart, will be
marked as a hammer. So this is on by default (a missed technique loses
information the tab could have carried) but switchable with
``--no-techniques``, and the count of marked notes is printed with every run so
the number is visible rather than assumed.
"""

from __future__ import annotations

from typing import List, Sequence

from models import PlacedNote, Technique


def _eighth_at(tempo: float) -> float:
    """One eighth note in seconds. Falls back to 120 BPM's eighth if the tempo
    is unusable -- a caller passing 0 must not crash the run."""
    if not tempo or tempo <= 0:
        tempo = 120.0
    return 30.0 / float(tempo)


def _group_by_string(placed: Sequence[PlacedNote]) -> dict:
    """string -> notes on it, time-ordered. A technique is a property of one
    string's timeline, so this is the natural grouping (and the only correct
    one: comparing across strings would compare different physical strings)."""
    out: dict = {}
    for p in sorted(placed, key=lambda n: (n.onset, n.pitch)):
        out.setdefault(p.string, []).append(p)
    return out


def infer_techniques(placed: Sequence[PlacedNote],
                     tempo: float = 120.0) -> List[PlacedNote]:
    """Attach :class:`Technique` to the notes that read as legato transitions.

    Returns a new list (the notes are shared, and mutated in place on their
    ``technique`` field). Purely additive: no note is moved, dropped, or has
    its pitch touched, so the invariant ``pitch == OPEN_MIDI[string] + fret``
    survives untouched.
    """
    placed = list(placed)
    if not placed:
        return placed

    eighth = _eighth_at(tempo)
    # How close the two onsets must be for the second to be a left-hand-only
    # continuation of the first. One eighth is the widest window that still
    # excludes a separate pluck in most passages; a sixteenth is tighter but
    # misses hammers inside fast runs.
    window = eighth
    marked = 0

    for string, notes in _group_by_string(placed).items():
        for a, b in zip(notes, notes[1:]):
            gap = b.onset - (a.onset + a.duration)
            if gap > window or gap < -window:
                continue                      # a separate pluck, or overlapping
            if a.fret <= 0 or b.fret <= 0:
                continue                      # open strings: no finger to slide
            step = b.fret - a.fret
            if step == 0:
                continue                      # same fret twice = re-pick, not legato
            if abs(step) == 1:
                if b.technique is None:
                    b.technique = Technique()
                b.technique.hammer = True
                marked += 1
            elif 2 <= abs(step) <= 5 and a.duration <= eighth:
                # A quick step across several frets, the second note short
                # enough that the finger kept travelling.
                if a.technique is None:
                    a.technique = Technique()
                a.technique.slide = b.fret     # absolute target fret
                marked += 1

    if marked:
        infer_techniques.last_count = marked
    return placed


# Number of notes marked by the most recent call. Printed by the CLI so the
# figure is visible rather than assumed; a sudden jump to most of the score
# means the conditions are too loose for that input.
infer_techniques.last_count = 0
