"""Guitar arrangement + fingering layer.

L5 (arrangement engine in ``arrangement.py``) decides ROLES + VOICING + the
judgment layer. L6 turns that decision into concrete (string, fret, finger)
positions -- ``fingering.py`` since M21, one Viterbi decode over every role at
once, with weights fitted on GuitarSet rather than argued about.

This module is what runs *after* that decode, and it is not bookkeeping:

  * ``enforce_playability`` -- narrow a hand span that no hand can make, by
    re-voicing or subtracting decoration (melody and bass are never dropped)
  * ``_resolve_string_collisions`` -- one string, one fret at a time, over the
    whole time a note sounds, with melody > bass > harmony deciding who yields

``finger_melody`` / ``place_bass`` / ``place_harmony`` are the pre-M21 code.
``arrange()`` no longer calls them; ``finger_melody`` survives as the baseline
that ``experiments/eval_fingering.py`` and ``tests/test_m21_fingering.py``
measure the new model against, so a regression has to beat it on a player's
real fingers rather than on a synthetic line.
"""

from typing import List, Optional

from models import PlacedNote
from arrangement import (build_arrangement, fill_bass_gaps, weave_texture,
                         design_legato)
from fingering import finger as _finger_notes

# Standard tuning. string 1 = high E (thinnest), string 6 = low E (thickest).
OPEN_MIDI = {1: 64, 2: 59, 3: 55, 4: 50, 5: 45, 6: 40}
MAX_FRET = 19

# Right-hand pluck suggestion by string (informational, not required for GP).
PLUCK = {6: "p", 5: "p", 4: "i", 3: "i", 2: "m", 1: "a"}


def candidate_positions(pitch: int):
    """All (string, fret) ways to sound `pitch` within the neck."""
    out = []
    for s in range(1, 7):
        fret = pitch - OPEN_MIDI[s]
        if 0 <= fret <= MAX_FRET:
            out.append((s, fret))
    return out


def _transition_cost(a, b, gap_beats):
    """Cost of moving from position a to position b between two notes.

    gap_beats: time (in beats) between the previous note's end and this note's
    start. A large gap means a new phrase -> no movement penalty.
    """
    if gap_beats > 1.0:
        return 0.0
    s1, f1 = a
    s2, f2 = b
    cost = 3.0 * abs(s1 - s2) + 1.0 * abs(f1 - f2)
    if f2 >= 12:
        cost += 2.0 * (f2 - 11)  # discourage camping up the neck
    return cost


def _assign_fingers(placed, window=2):
    """Assign left-hand fingers using a local hand-position window."""
    n = len(placed)
    for i, p in enumerate(placed):
        if p.fret == 0:
            p.finger = 0
            continue
        lo = max(0, i - window)
        hi = min(n, i + window + 1)
        fretted = [pl.fret for pl in placed[lo:hi] if pl.fret > 0]
        base = min(fretted) if fretted else p.fret
        finger = (p.fret - base) + 1
        p.finger = max(1, min(4, finger))


def finger_melody(notes, forbidden=None) -> List[PlacedNote]:
    """Smooth single-line DP fingering for the melody (original core).

    ``forbidden`` is an optional list (parallel to the time-sorted ``notes``)
    of string sets to avoid for each note -- used so the melody never lands on
    a string the accompaniment is already holding at that instant (a GP5
    forbids two notes on the same string in one beat).
    """
    notes = sorted(notes, key=lambda n: n.onset)
    if not notes:
        return []

    cand = []
    pitches = []                       # folded into the guitar's range
    for i, n in enumerate(notes):
        fb = forbidden[i] if forbidden else set()
        pitch = _in_guitar_range(n.pitch)
        pitches.append(pitch)
        c = [(s, f) for (s, f) in candidate_positions(pitch) if s not in fb]
        if not c:
            c = candidate_positions(pitch)   # fall back if every option forbidden
            best = min(range(1, 7),
                       key=lambda s: abs((pitch - OPEN_MIDI[s]) - 5))
            fret = pitch - OPEN_MIDI[best]
            fret = max(0, min(MAX_FRET, fret))
            c = [(best, fret)]
        cand.append(c)

    N = len(cand)
    INF = float("inf")
    dp = [[INF] * len(c) for c in cand]
    back = [[None] * len(c) for c in cand]
    for j in range(len(cand[0])):
        dp[0][j] = 0.0

    for i in range(1, N):
        prev = notes[i - 1]
        gap = notes[i].onset - (prev.onset + prev.duration)
        for j, c in enumerate(cand[i]):
            for k, pc in enumerate(cand[i - 1]):
                cost = dp[i - 1][k] + _transition_cost(pc, c, gap)
                if cost < dp[i][j]:
                    dp[i][j] = cost
                    back[i][j] = k

    last = min(range(len(cand[-1])), key=lambda j: dp[-1][j])
    path = [None] * N
    path[-1] = last
    for i in range(N - 1, 0, -1):
        path[i - 1] = back[i][path[i]]

    placed = []
    for i, n in enumerate(notes):
        s, f = cand[i][path[i]]
        placed.append(PlacedNote(
            pitch=pitches[i], onset=n.onset, duration=n.duration,
            string=s, fret=f, finger=0, pluck=PLUCK.get(s, ""), role="melody"))
    _assign_fingers(placed)
    return placed


def _in_guitar_range(pitch: int) -> int:
    """Fold a MIDI pitch into what a standard-tuned guitar can sound.

    A separated bass stem goes below the low E (MIDI 40) and vocals go above
    fret 19 on the high E; a guitarist transposes by octaves rather than
    skipping the note. Every pitch in [40, 83] is reachable, and the string
    ranges overlap enough that `candidate_positions` is never empty here.
    """
    lo, hi = OPEN_MIDI[6], OPEN_MIDI[1] + MAX_FRET
    while pitch < lo:
        pitch += 12
    while pitch > hi:
        pitch -= 12
    return pitch


def place_bass(notes) -> List[PlacedNote]:
    """Place bass roots low on the neck (strings 5/6, low on the fretboard)."""
    placed = []
    for n in sorted(notes, key=lambda x: x.onset):
        pitch = _in_guitar_range(n.pitch)
        cands = [(s, f) for (s, f) in candidate_positions(pitch) if f <= 12]
        if not cands:
            cands = candidate_positions(pitch)
        # lowest string (thickest) for that root
        s, f = max(cands, key=lambda c: c[0])
        placed.append(PlacedNote(
            pitch=pitch, onset=n.onset, duration=n.duration,
            string=s, fret=f, finger=0, pluck=PLUCK.get(s, ""), role="bass"))
    _assign_fingers(placed)
    return placed


def place_harmony(notes) -> List[PlacedNote]:
    """Voice a blocked chord across middle strings (triad -> 4/3/2, 7th -> +1)."""
    by_onset: dict[float, list] = {}
    for n in notes:
        by_onset.setdefault(round(n.onset, 4), []).append(n)

    placed = []
    for o in sorted(by_onset):
        grp = sorted(by_onset[o], key=lambda x: x.pitch)
        k = len(grp)
        if k >= 4:
            strings = [5, 4, 3, 2]
        elif k == 3:
            strings = [4, 3, 2]
        else:
            strings = [4, 3, 2][:k]
        for i, n in enumerate(grp):
            s = strings[i] if i < len(strings) else strings[-1]
            pitch = _in_guitar_range(n.pitch)
            fret = pitch - OPEN_MIDI[s]
            while fret < 0 and s > 1:
                s -= 1
                fret = pitch - OPEN_MIDI[s]
            while fret > MAX_FRET and s < 6:
                s += 1
                fret = pitch - OPEN_MIDI[s]
            fret = max(0, min(MAX_FRET, fret))
            placed.append(PlacedNote(
                pitch=pitch, onset=n.onset, duration=n.duration,
                string=s, fret=fret, finger=0,
                pluck=PLUCK.get(s, ""), role="harmony"))
    _assign_fingers(placed)
    return placed


def enforce_playability(placed: List[PlacedNote], tempo: float,
                        max_span: int = 5) -> List[PlacedNote]:
    """A left hand spans 4-5 frets. Anything wider is unplayable, no matter
    how the notes are spread in time -- a bass held for two beats while the
    melody jumps to fret 15 still asks for fingers on fret 2 and fret 15 at
    the same moment.

    So this is evaluated over *sounding* notes on a sixteenth-note grid, not
    just simultaneous onsets, and the fix is the subtraction a good tab
    already is: harmony is decoration, so when a position is out of reach the
    harmony notes furthest from the hand are dropped. Melody and bass are
    never dropped.
    """
    if not placed or not tempo:
        return placed
    step = 60.0 / float(tempo) / 4.0          # one sixteenth note
    if step <= 0:
        return placed

    buckets: dict = {}
    for p in placed:
        end = p.onset + max(p.duration, 1e-6)
        # A note occupies [onset, end), so the bucket that contains `end` is
        # NOT one it sounds in. Counting it made two notes that merely touch --
        # one ending exactly where the next begins, which is most of a melody --
        # look like a chord, and then measured a "hand span" between notes that
        # are never held together. On 《Melody》 that alone accounted for most of
        # the 31 bars flagged unplayable, and it sent the re-voicing pass
        # chasing stretches that did not exist.
        #
        # Rounding (not truncating) because the pipeline quantises onsets to
        # this same grid: a float error of 1e-9 either side of a boundary must
        # not change which bucket a note lands in.
        k0 = int(round(p.onset / step))
        k1 = max(k0, int(round(end / step)) - 1)
        for k in range(k0, k1 + 1):
            buckets.setdefault(k, []).append(p)

    drop = set()
    for grp in buckets.values():

        def _fretted(g):
            # open strings cost no finger, so they do not constrain where the
            # hand sits: an open bass under a fret-12 melody is a normal
            # fingerstyle figure, not a stretch
            return [p.fret for p in g if p.fret > 0]

        fretted = _fretted(grp)
        # bounded: every move strictly narrows the span and every drop removes
        # a note, so this terminates -- the cap is a guard against a future
        # edit wedging the whole pipeline in an endless loop
        for _guard in range(256):
            if len(fretted) <= 1 or max(fretted) - min(fretted) <= max_span:
                break
            lo, hi = min(fretted), max(fretted)

            # 1) re-voice: the same pitch is usually reachable in several
            #    places, so try moving a note to a position that narrows the
            #    span. Keeping the note beats dropping it, and a root on string
            #    5 fret 3 sounds identical to one on string 6 fret 8.
            #
            #    This used to be limited to bass and harmony, on the theory
            #    that the melody is sacred. It is -- but *where* a melody note
            #    is played is not: the pitch is unchanged, only the string,
            #    which costs a little brightness on a thicker string and buys
            #    a bar the hand can actually reach. Measured on 《Melody》, all
            #    twelve unplayable groups left after this pass were melody-only,
            #    and most of them had a legal re-voicing one string away.
            best = None                     # (key, span, note, string, fret)
            for v in grp:
                rest = [q.fret for q in grp if q is not v and q.fret > 0]
                if not rest:
                    continue
                rlo, rhi = min(rest), max(rest)
                tlo, thi = max(0, rhi - max_span), rlo + max_span
                used = {q.string for q in grp if q is not v}
                for s, f in candidate_positions(v.pitch):
                    if s in used or not (tlo <= f <= thi):
                        continue
                    ns = max(rhi, f) - min(rlo, f)
                    # Rank by "does it solve the problem", then by how far the
                    # hand has to travel, and only then by how narrow the span
                    # ends up. Narrowest-span-first moved the note at fret 1 to
                    # fret 11 because that left a 2-fret span -- technically
                    # the best span, and a ten-fret jump up the neck. Moving the
                    # *other* note down five frets solved it with a span of 3.
                    key = (ns > max_span, abs(f - v.fret), ns, f)
                    if best is None or key < best[0]:
                        best = (key, ns, v, s, f)
            if best is not None and best[1] < hi - lo:
                _key, _ns, v, s, f = best
                v.string, v.fret = s, f
                fretted = _fretted(grp)      # the move changed the hand span
                continue

            # 2) otherwise subtract: drop whichever harmony note leaves the
            #    narrowest span behind, high positions first on ties. Melody
            #    and bass are never dropped.
            harm = [p for p in grp if p.role == "harmony" and p.fret > 0]
            if not harm:
                break                          # melody/bass only: keep as is

            def _span_without(v):
                rest = [q.fret for q in grp if q is not v and q.fret > 0]
                return (max(rest) - min(rest)) if len(rest) > 1 else 0

            victim = min(harm, key=lambda p: (_span_without(p), -p.fret))
            if _span_without(victim) >= hi - lo:
                break          # the stretch is melody-vs-bass: dropping the
                               # embellishment cannot fix it, so keep it
            grp.remove(victim)
            drop.add(id(victim))
            fretted = _fretted(grp)

    if not drop:
        return placed
    return [p for p in placed if id(p) not in drop]


# Who keeps the string when two notes want it. Melody first: it is the line
# the product promises to get right. Bass second: it is the harmonic floor and
# has the fewest places to live anyway. Harmony is decoration and always the
# one that steps aside -- the same subtraction ``enforce_playability`` makes
# when a hand cannot reach, made here for a string that is already taken.
_ROLE_PRIORITY = {"melody": 0, "bass": 1}


def _priority(role: str) -> int:
    return _ROLE_PRIORITY.get(role, 2)


def _string_free(note: PlacedNote, string: int,
                 placed: List[PlacedNote], keep: tuple) -> bool:
    """Is ``string`` free for the *whole* of ``note``'s sounding window?

    Whole window, not just its onset: a note placed on a string a longer note
    still holds is exactly the defect this module exists to prevent.
    """
    a0 = note.onset
    a1 = note.onset + max(note.duration, 1e-6)
    for q in placed:
        if q is note or any(q is k for k in keep) or q.string != string:
            continue
        b0 = q.onset
        b1 = q.onset + max(q.duration, 1e-6)
        if a0 < b1 - 1e-9 and b0 < a1 - 1e-9:
            return False
    return True


def _neighbour_frets(note: PlacedNote, placed: List[PlacedNote],
                     keep: tuple):
    """Frets of the notes that sound at the same time as ``note``."""
    a0 = note.onset
    a1 = note.onset + max(note.duration, 1e-6)
    frets = []
    for q in placed:
        if q is note or any(q is k for k in keep) or q.fret <= 0:
            continue
        b0 = q.onset
        b1 = q.onset + max(q.duration, 1e-6)
        if a0 < b1 - 1e-9 and b0 < a1 - 1e-9:
            frets.append(q.fret)
    return (min(frets), max(frets)) if frets else (None, None)


def _step_aside(note: PlacedNote, placed: List[PlacedNote],
                keep: tuple, max_span: int = 5):
    """Another string for a note that has to give way, or ``None``.

    Two conditions, and the second is the one that matters. The string must be
    free for the whole sounding window (a note placed where a longer note still
    rings is the defect this module exists to prevent), and the new fret must
    stay within one hand of everything else that sounds with it. Without that
    second test the search happily "solves" a collision by throwing a chord
    tone to the 15th fret -- legal in the file, unplayable at the guitar.
    A decoration with nowhere to go is subtracted, not exiled.
    """
    lo, hi = _neighbour_frets(note, placed, keep=())
    best = None
    for s, f in candidate_positions(note.pitch):
        if s == note.string or not _string_free(note, s, placed, keep):
            continue
        if f and lo is not None and max(hi, f) - min(lo, f) > max_span:
            continue
        key = (abs(f - note.fret), abs(s - note.string))
        if best is None or key < best[0]:
            best = (key, (s, f))
    return best[1] if best else None


def _clear_string(p: PlacedNote, active: List[PlacedNote],
                  placed: List[PlacedNote], dropped: list) -> bool:
    """Make ``p.string`` free by moving the notes that should yield to it.

    Returns True when the string is p's. A decoration that cannot step aside
    is subtracted rather than left to displace the melody -- the alternative
    is what the exporters used to do to each other, quietly disagreeing.
    """
    for _guard in range(8):
        blockers = [a for a in active if a.string == p.string]
        if not blockers:
            return True
        a = max(blockers, key=lambda x: _priority(x.role))
        if _priority(a.role) <= _priority(p.role):
            return False                    # the melody does not yield to bass
        alt = _step_aside(a, placed, keep=(p,))
        if alt is not None:
            a.string, a.fret = alt
        elif _priority(a.role) >= 2:        # decoration: subtract it
            active.remove(a)
            dropped.append(a)
        else:
            return False
    return not any(a.string == p.string for a in active)


def _resolve_string_collisions(placed: List[PlacedNote]) -> List[PlacedNote]:
    """No two notes may share a string while either of them is sounding.

    One string can only be fretted in one place at a time, so a collision is
    both unplayable and illegal in GP5 (it corrupts the file). This used to
    look only at notes starting at the same instant, which let a note land on
    a string a longer note two steps back was still holding -- a tab that
    looks fine beat by beat and cannot be played. It now walks the notes in
    time order carrying the strings that are still ringing.

    Who moves is decided by role, not by who happens to be processed last. A
    three-second chord tone on string 3 must not push the melody onto the 12th
    fret of string 4 just because it started earlier: the decoration yields,
    and if it cannot, it is dropped. Melody and bass are only ever moved by
    each other.

    Some pitches cannot be moved: below the 5th string's open pitch there is
    exactly one string that can sound them, so a collision down there is
    unplayable, full stop. It used to be left in place with a comment trusting
    "the exporter will de-dupe" -- and the two exporters de-duped differently
    (gp_export keeps the first note of a beat, musicxml_export's per-string
    dict keeps the last), so the same arrangement produced a .gp5 and a
    .musicxml that disagreed by a semitone and looked self-consistent in each.
    Unplayable notes are dropped here, once, so every writer sees one list.
    """
    order = sorted(range(len(placed)),
                   key=lambda i: (round(placed[i].onset, 4),
                                  placed[i].role != "melody",
                                  placed[i].pitch))
    active: List[PlacedNote] = []
    dropped = []
    for i in order:
        p = placed[i]
        t = p.onset
        active = [a for a in active
                  if a.onset + max(a.duration, 1e-6) > t + 1e-9]
        if any(a.string == p.string for a in active):
            if not _clear_string(p, active, placed, dropped):
                used = {a.string for a in active}
                free = [(s, f) for (s, f) in candidate_positions(p.pitch)
                        if s not in used]
                if free:
                    s, f = min(free, key=lambda c: (abs(c[1] - p.fret),
                                                    abs(c[0] - p.string)))
                    p.string, p.fret = s, f
                else:
                    dropped.append(p)   # only one string can play it, and it
                    continue            # is already taken
        active.append(p)

    # identity, not equality: PlacedNote is a dataclass, so two genuinely
    # different notes with the same fields must not be dropped together
    drop_ids = {id(p) for p in dropped}
    return [p for p in placed if id(p) not in drop_ids]


class _Tagged:
    """A note reduced to what the fingering model reads, plus its L5 role."""

    __slots__ = ("pitch", "onset", "duration", "role")

    def __init__(self, rn, role: str):
        self.pitch, self.onset, self.duration = rn.pitch, rn.onset, rn.duration
        self.role = role


def _tagged(arr) -> List[_Tagged]:
    return [_Tagged(rn, role)
            for group, role in ((arr.melody, "melody"),
                                (arr.bass, "bass"),
                                (arr.harmony, "harmony"))
            for rn in group]


def arrange(notes,
            analysis=None,
            instructions: str = "",
            judge_backend: str = "auto",
            style: str = "fingerstyle",
            llm: bool = False,
            edits_file: str = "",
            weave: bool = True,
            texture_kwargs: Optional[dict] = None,
            legato: bool = True,
            legato_per_bar: int = 1) -> List[PlacedNote]:
    """Build the L5 arrangement, then finger every role.

    With ``analysis=None`` (or a bare melody), only the melody is fingered —
    identical to the old behaviour. With an ``AnalysisResult``, monophonic input
    gets derived bass + harmony and a full fingerstyle arrangement.

    ``llm=True`` routes the judgment layer through a real LLM (requires an
    OpenAI-compatible provider configured via env). Falls back to ``judge_backend``
    otherwise. ``edits_file`` takes precedence and routes judgment through an
    externally reviewed file of edits (see arrangement.make_file_fn).

    ``weave=True`` (default) applies the L5.7 texture pass: bass on the beats,
    one chord tone on the off-beat, melody unchanged. Set it False to get the
    old flat layout back for an A/B measurement.

    ``legato=True`` applies L5.8: a small, deliberate number of hammer-on /
    pull-off / slide pairs per bar, designed at arrangement time rather than
    left to a post-hoc scan. ``legato_per_bar`` caps them so the printed page
    stays tasteful.
    """
    notes = list(notes)
    if not notes:
        return []

    backend = "file" if edits_file else ("llm" if llm else judge_backend)
    arr = build_arrangement(notes, analysis, instructions, backend, style,
                            edits_file=edits_file)

    # L5.5: a real recording may only be heard playing bass in some sections.
    # assign_roles trusts any real bass stem wholesale, so the earlier chord
    # segments are left with no low note at all. Bridge those gaps on the beat
    # grid before the fingering model sees the arrangement.
    arr = fill_bass_gaps(arr, analysis)

    # L5.7: weave the block chords into a fingerstyle texture. Opt-out exists
    # so a change in the arrangement can be A/B'd against the flat layout
    # without touching the rest of the chain.
    if weave:
        arr = weave_texture(arr, analysis, **(texture_kwargs or {}))

    # L6: one fingering model over every note. The roles L5 decided are tags,
    # not instructions about where to play -- the model was fitted on how
    # guitarists actually move a left hand, and a low bass note has no choice
    # of string anyway, so it lands low without being told to.
    #
    # NOTE on the learned ONNX emission (cstr/tab-labeler-onnx): it is fully
    # integrated behind ``emission="model"`` in fingering.py and is a correct,
    # tested, graceful-fallback alternative to the fitted heuristic. On the
    # GuitarSet GT fingering eval it scores ~0.80 string-agreement vs the
    # fitted heuristic's 0.819 -- the card's "82.7% vs 57%" was measured
    # against cstr's *weak* baseline, and our heuristic is already that strong.
    # Enabling it as the shipped default would therefore *regress* the L6 metric
    # against the zero-regression contract, so the product path stays on the
    # heuristic. Flip the string below to "model" to opt in (no code change
    # elsewhere is needed).
    placed: List[PlacedNote] = _finger_notes(_tagged(arr), emission="heuristic")

    placed.sort(key=lambda p: (round(p.onset, 4), p.pitch))

    # span first (it may re-voice notes across strings), then de-dupe strings
    tempo = float(getattr(analysis, "tempo", 0) or 0)
    placed = enforce_playability(placed, tempo)
    placed = _resolve_string_collisions(placed)

    # Re-derive both hands' marks from the positions that *survived*. Every
    # pass above can move a note to another string or fret, and a fingering
    # that still names the string the note used to be on is a wrong
    # instruction printed on the page -- the one kind of error a tab reader
    # cannot detect for themselves.
    for p in placed:
        p.pluck = PLUCK.get(p.string, "")
    _assign_fingers(placed)

    # L5.8: decide the ornaments here, where the string/fret layout is final,
    # instead of hoping the timing happened to leave two touching notes.
    if legato:
        design_legato(placed, analysis, per_bar=legato_per_bar)
    return placed
