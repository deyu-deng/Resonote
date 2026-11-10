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
  starting within one eighth of the first ending, exactly one semitone apart.
  That is the physical signature of a left-hand-only transition: the string
  never re-sounds, so the second note needs no right-hand pluck. The direction
  says which one it is (ascending = hammer-on, descending = pull-off), and it
  is recorded as such -- the two are different instructions on the page even
  though GP5 stores them as one flag.

  An **open string counts**: open G -> A on the third string is a hammer-on,
  and open E -> F on the first is the most common legato figure there is. The
  string is already ringing from the open note, so only the left hand moves.
  Requiring both notes to be fretted (as this did) threw those away.

* **slide** -- same shape but a wider step (3-5 semitones) with the first note
  short, i.e. the finger travels along the neck instead of hopping. Both ends
  must be fretted: you cannot slide *to* an open string.

Two semitones is deliberately *not* a slide. On a transcribed melody, a
two-fret step on one string is an ordinary change of finger, and marking those
turned 162 of 1992 notes into slides -- a symbol on every twelfth note, which
a player learns to ignore. Three frets is where the hand has to travel.

The gap has to be *closed* (``LEGATO_GAP``), not merely small: the second note
starts when the first ends, because the string never stops sounding. Allowing
an eighth of silence between them (as this did) marked a plainly separate pluck
as a slide, since a legato that starts a beat later is not a legato at all.

Everything else is *not* inferable from a note list and is deliberately absent:
bends (need the pitch contour, which the AMT backend destroys), palm muting
(needs the picking hand), vibrato, harmonics, and grace notes. Faking those
would put a wrong instruction on the page, which is worse than no instruction.
Right- and left-hand fingerings are *not* inferred here either -- they are
decided upstream (the right hand by which string the note landed on, the left
by the decode's hand position) and rendered by the exporters.

Accuracy, honestly
-------------------
The strict conditions keep the false-positive rate low but not zero. A
genuinely picked 1-semitone step on the same string, a sixteenth apart, will be
marked as a hammer. So this is on by default (a missed technique loses
information the tab could have carried) but switchable with
``--no-techniques``, and the count of marked notes is printed with every run so
the number is visible rather than assumed.

Measured on 《Melody》(1992 notes, MuScriptor, 111 BPM): **124 marks, 6.2%** --
39 hammer-ons, 34 pull-offs, 51 slides, roughly one technique per sixteen
notes. The first version of these rules produced 239 (12%) with 162 slides,
because two conditions were too loose and both were caught by looking at the
output rather than at the tests: a two-fret step is a change of finger, and a
"legato" that starts an eighth after the previous note ended is a separate
pluck. If a future change pushes the density far above this, the conditions
have drifted, not the music.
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


# How much silence between the two notes still reads as one hand movement.
# Effectively zero: the second note begins as the first ends, because the
# string never stopped sounding. The slack is only float noise, and it is far
# below a sixteenth at any tempo a tab is written at.
LEGATO_GAP = 0.005

# A technique is ONE hand movement, so the two onsets have to be close in
# time as well as continuous in sound. Checking only the gap after the first
# note ends was not enough: a bass that rings for two beats and is followed by
# a note on the same string has gap == 0, so it was marked as a hammer/slide
# and the engraver drew a slur across half a bar. On 《Melody》(111 BPM) that
# produced 17 pairs spanning >0.6 s, 8 of them >1.5 s, longest 2.43 s -- the
# "long weird curves" on the printed page. One beat is the widest span a
# legato figure can plausibly cover (an eighth is the normal case).
LEGATO_MAX_SPAN_BEATS = 1.0

# Shared with musicxml_export so the writer applies the same guard to
# techniques that arrived by any other route (hand-edited, imported, ...).
def legato_max_span(tempo: float) -> float:
    if not tempo or tempo <= 0:
        tempo = 120.0
    return LEGATO_MAX_SPAN_BEATS * 60.0 / float(tempo)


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
    # How close the second onset must be for it to be a left-hand-only
    # continuation of the first: they have to meet, not merely be near.
    window = LEGATO_GAP
    max_span = legato_max_span(tempo)
    marked = 0

    for string, notes in _group_by_string(placed).items():
        for a, b in zip(notes, notes[1:]):
            gap = b.onset - (a.onset + a.duration)
            if gap > window or gap < -eighth:
                continue                      # a separate pluck, or far apart
            # Two notes a whole bar apart can still have gap == 0 when the
            # first one simply rang until the second began. That is two
            # plucks, not one left-hand motion -- and it draws a slur right
            # across the score. Bound the onset-to-onset distance as well.
            if b.onset - a.onset > max_span + 1e-6:
                continue
            step = b.fret - a.fret
            if step == 0:
                continue                      # same fret twice = re-pick, not legato
            if abs(step) == 1:
                # L5.8 may already have DESIGNED this pair (including a two-
                # fret ornament, which this conservative scan will not guess).
                # Do not restate it or count it twice.
                if b.technique is not None and (b.technique.hammer
                                               or b.technique.pull_off):
                    continue
                # One semitone, the string never re-sounded: the left hand made
                # the second note. Direction decides which instruction it is,
                # and this is the only place that knows it.
                if b.technique is None:
                    b.technique = Technique()
                if step > 0:
                    b.technique.hammer = True
                else:
                    b.technique.pull_off = True
                marked += 1
            elif 3 <= abs(step) <= 5 and a.duration <= eighth \
                    and a.fret > 0 and b.fret > 0:
                if a.technique is not None and a.technique.slide:
                    continue                  # already designed by L5.8
                # A quick jump across several frets, the second note short
                # enough that the finger kept travelling. Both ends fretted:
                # a slide needs a finger at each end, and you cannot arrive at
                # an open string by sliding. Two frets is a change of finger,
                # not a slide.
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
