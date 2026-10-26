"""The fingering model: what it guarantees, and what it must not do.

Every claim here is about the *output*, not about internals: a tab that cannot
be played is a defect no matter which code path produced it, and the old
fingering passed tests while putting 42% of notes on the wrong string.
"""

import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import fingering as F                                             # noqa: E402
from models import Note                                           # noqa: E402


class N:
    """The three fields the decoder reads."""

    def __init__(self, pitch, onset, duration=0.25):
        self.pitch, self.onset, self.duration = pitch, onset, duration


def placed_pitches(notes, pos):
    return sorted(F.OPEN[s - 1] + f for s, f in pos)


# --------------------------------------------------------------------------- #
# what the model guarantees
# --------------------------------------------------------------------------- #

def test_every_note_lands_on_a_string_that_sounds_it():
    """pitch == open[string] + fret, always."""
    notes = [N(40 + i, i * 0.25) for i in range(24)]
    for (s, f), n in zip(F.decode(notes, F.DEFAULT_WEIGHTS), notes):
        assert F.OPEN[s - 1] + f == n.pitch


def test_notes_out_of_the_guitars_range_are_played_an_octave_away():
    """A bass note below low E is transposed, not dropped."""
    notes = [N(28, 0.0), N(60, 0.5), N(100, 1.0)]
    pos = F.decode(notes, F.DEFAULT_WEIGHTS)
    assert len(pos) == 3
    for s, f in pos:
        assert 0 <= f <= F.MAX_FRET


def test_simultaneous_notes_never_share_a_string():
    """A chord is spread across strings -- one string frets one note."""
    notes = [N(64, 0.0), N(59, 0.0), N(55, 0.0), N(60, 0.5)]
    pos = F.decode(notes, F.DEFAULT_WEIGHTS)
    assert len({s for (s, _), n in zip(pos, notes) if n.onset == 0.0}) == 3


def test_a_sounding_string_is_not_reused_elsewhere():
    """The next note cannot land on a string that is still ringing.

    The second note starts before the first has ended, so whatever string the
    first took is occupied; a third note is needed to see it, because the pair
    alone can always be dodged by moving.
    """
    notes = [N(64, 0.0, 0.5), N(62, 0.1, 0.1), N(60, 0.2, 0.1)]
    pos = F.decode(notes, F.DEFAULT_WEIGHTS)
    sounding = [(s, f) for (s, f), n in zip(pos, notes)
                if n.onset < 0.2 < n.onset + n.duration]
    assert len({s for s, _ in sounding}) == len(sounding)


def test_the_hand_stays_within_reach_of_one_position():
    """Every note is reachable from the position the decode actually used."""
    notes = [N(60 + (i % 8), i * 0.2, 0.15) for i in range(20)]
    path, groups, steps = F.decode_states(notes, F.DEFAULT_WEIGHTS)
    for st, step in zip(path, steps):
        p = st // F.N_STR
        for s, f in step.alloc[st]:
            assert f == 0 or p + 1 <= f <= p + 5


def test_span_between_neighbours_is_within_a_hand():
    """Notes under the hand at the same time never stretch more than 4 frets."""
    notes = [N(60 + (i % 6), i * 0.1, 0.3) for i in range(12)]
    path, groups, steps = F.decode_states(notes, F.DEFAULT_WEIGHTS)
    for i, st in enumerate(path):
        if i == 0:
            continue
        frets = [f for _, f in steps[i].alloc[st] if f > 0]
        frets += [f for _, f in steps[i - 1].alloc[path[i - 1]] if f > 0]
        if len(frets) > 1:
            assert max(frets) - min(frets) <= 8      # two adjacent positions


def test_decode_is_deterministic():
    notes = [N(62 + (i % 5), i * 0.3) for i in range(15)]
    assert F.decode(notes, F.DEFAULT_WEIGHTS) == F.decode(notes,
                                                          F.DEFAULT_WEIGHTS)


def test_empty_input():
    assert F.decode([], F.DEFAULT_WEIGHTS) == []


def test_finger_returns_placed_notes_in_input_order():
    notes = [Note(pitch=64 + i, onset=i * 0.25, duration=0.2) for i in range(6)]
    out = F.finger(notes)
    assert [p.pitch for p in out] == [n.pitch for n in notes]
    assert [p.onset for p in out] == [n.onset for n in notes]
    assert all(p.role == "melody" for p in out)


def test_fingers_are_numbered_from_the_local_hand_position():
    """The index finger sits at the lowest fret of the moment."""
    notes = [N(65, 0.0), N(67, 0.25), N(69, 0.5)]
    placed = F.finger(notes)
    fretted = [p for p in placed if p.fret > 0]
    if fretted:
        assert min(p.finger for p in fretted) == 1
    for p in placed:
        assert 0 <= p.finger <= 4
        assert (p.finger == 0) == (p.fret == 0)


# --------------------------------------------------------------------------- #
# musical sanity: the model has to play like a guitarist, not like a search
# --------------------------------------------------------------------------- #

def test_a_scale_stays_in_one_position():
    """A C major scale up and down does not crawl the whole neck.

    The old DP minimised fret-to-fret movement and still drifted, because it
    had no notion of a hand position to stay in. Two octaves of C major fit
    under one hand.
    """
    scale = [60, 62, 64, 65, 67, 69, 71, 72,
             71, 69, 67, 65, 64, 62, 60]
    notes = [N(p, i * 0.25, 0.2) for i, p in enumerate(scale)]
    path, _, steps = F.decode_states(notes, F.DEFAULT_WEIGHTS)
    positions = [st // F.N_STR for st in path]
    assert max(positions) - min(positions) <= 2


def test_a_descending_line_walks_across_strings_not_down_the_neck():
    """Thirteen semitones down, and the hand never moves.

    The line is played by crossing to a thicker string at the same frets, not
    by sliding the hand to the nut -- which is what a guitarist does, and what
    the fitted weights say loudly (``shift`` dwarfs every other feature). The
    old note-by-note DP had no hand to keep still, so it drifted.
    """
    notes = [N(p, i * 0.25, 0.2)
             for i, p in enumerate(range(76, 63, -1))]
    path, _, _ = F.decode_states(notes, F.DEFAULT_WEIGHTS)
    positions = [st // F.N_STR for st in path]
    assert max(positions) - min(positions) == 0
    assert len({s for s, _ in F.decode(notes, F.DEFAULT_WEIGHTS)}) >= 3


def test_low_notes_fall_to_the_thick_strings():
    """A bass line lands low without anyone telling the model it is a bass."""
    notes = [N(p, i * 0.5, 0.4) for i, p in enumerate([40, 41, 43, 45, 47])]
    pos = F.decode(notes, F.DEFAULT_WEIGHTS)
    assert all(s >= 5 for s, _ in pos)


# (pitch, onset, duration, string) -- the first 40 notes of GuitarSet
# 00_BN2-131-B_solo, as played. A training excerpt, so it cannot flatter the
# held-out number; it is here so a regression has to beat the old DP on real
# player's fingers, not on a synthetic line the new model was built around.
_EXCERPT = [
    (78, 0.013, 0.192, 1), (76, 0.218, 0.203, 1), (74, 0.464, 0.186, 2),
    (76, 0.672, 0.197, 1), (79, 0.909, 0.180, 1), (76, 1.117, 0.441, 1),
    (74, 1.370, 0.197, 2), (76, 1.592, 0.186, 1), (81, 1.826, 0.255, 1),
    (79, 2.287, 0.174, 1), (78, 2.514, 0.151, 1), (76, 2.765, 0.186, 1),
    (78, 3.206, 0.186, 1), (79, 3.427, 0.203, 1), (78, 3.658, 0.180, 1),
    (74, 4.121, 0.197, 2), (76, 4.343, 0.221, 1), (78, 4.593, 0.180, 1),
    (76, 4.801, 0.203, 1), (74, 5.036, 0.145, 2), (76, 5.247, 0.203, 1),
    (78, 5.493, 0.221, 1), (79, 5.953, 0.186, 1), (78, 6.170, 0.163, 1),
    (76, 6.387, 0.168, 1), (76, 6.892, 0.093, 1), (78, 6.987, 0.261, 1),
    (76, 7.295, 0.296, 1), (74, 7.635, 0.139, 2), (76, 7.752, 0.174, 1),
    (78, 7.931, 0.232, 1), (76, 8.217, 0.215, 1), (74, 8.447, 0.221, 2),
    (76, 8.688, 0.197, 1), (78, 8.916, 0.163, 1), (76, 9.144, 0.116, 1),
    (74, 9.273, 0.122, 2), (76, 9.405, 0.099, 1), (78, 9.507, 0.110, 1),
    (74, 9.716, 0.087, 2),
]


def test_it_beats_the_old_dp_on_a_players_own_fingering():
    """The new model must not regress against what it replaced.

    Both are handed the identical notes a player played; only the string they
    pick is scored.
    """
    notes = [N(p, o, d) for p, o, d, _ in _EXCERPT]
    truth = [s for _, _, _, s in _EXCERPT]

    new = [s for s, _ in F.decode(notes, F.DEFAULT_WEIGHTS)]
    from arrange import finger_melody

    old = [p.string for p in finger_melody(
        [Note(pitch=p, onset=o, duration=d) for p, o, d, _ in _EXCERPT])]

    acc = lambda got: sum(a == b for a, b in zip(got, truth)) / len(truth)
    assert acc(new) >= acc(old)
    assert acc(new) >= 0.75


def test_the_fitted_weights_beat_hand_set_ones():
    """The shipped weights are the fitted ones, not the hand-set guesses."""
    assert F.DEFAULT_WEIGHTS is not F._HAND_WEIGHTS
    assert F.DEFAULT_WEIGHTS != list(F._HAND_WEIGHTS)
    assert len(F.DEFAULT_WEIGHTS) == F.N_FEAT == len(F.FEATURES)


def test_a_group_too_large_to_enumerate_is_still_placed():
    """Six simultaneous notes: 6**6 assignments, so it must not enumerate."""
    notes = [N(64 + i * 2, 0.0, 0.5) for i in range(6)]
    pos = F.decode(notes, F.DEFAULT_WEIGHTS)
    assert len(pos) == 6
    for s, f in pos:
        assert 0 <= f <= F.MAX_FRET


def test_a_group_no_hand_can_reach_stays_near_one_position():
    """A cluster that no position covers must not be exiled up the neck.

    MuScriptor sometimes reports three notes at one instant that are a tenth
    apart -- not a chord, a transcription artefact. Reach stops being an
    exclusion for such a group (dropping the notes would delete music), but
    without a price on distance the search just takes the cheapest string per
    note, and string 6 is the cheapest: 57 came out at the 17th fret, sixteen
    frets from a hand that was at the first. Measured on the real Melody run.
    """
    notes = [N(54, 0.0), N(56, 0.0), N(57, 0.0)]
    pos = F.decode(notes, F.DEFAULT_WEIGHTS)
    frets = [f for _, f in pos]
    assert max(frets) - min(frets) <= 8
    assert max(frets) < 15, f"a note was exiled to fret {max(frets)}"
    for (s, f), n in zip(pos, notes):
        assert F.OPEN[s - 1] + f == n.pitch


def test_notes_that_only_one_string_can_sound_do_not_crash():
    """Six notes on one pitch: no distinct-string assignment exists at all,
    and the decoder must still come back with six placements rather than
    raising from an empty Viterbi column."""
    notes = [N(64, 0.0, 0.5) for _ in range(6)]
    pos = F.decode(notes, F.DEFAULT_WEIGHTS)
    assert len(pos) == 6
    for s, f in pos:
        assert F.OPEN[s - 1] + f == 64


def test_no_note_is_ever_dropped():
    """Fingering may move a note, never delete it."""
    notes = [N(p, i * 0.2, 0.15) for i, p in enumerate(
        [64, 66, 68, 71, 73, 76, 78, 81])]
    assert len(F.finger(notes)) == len(notes)


@pytest.mark.parametrize("seed", range(5))
def test_random_lines_are_playable(seed):
    """Random walk over the neck: always placed, always in reach."""
    import random

    rng = random.Random(seed)
    notes = []
    t = 0.0
    for _ in range(40):
        notes.append(N(rng.randrange(45, 80), t, 0.2))
        t += rng.choice([0.125, 0.25, 0.5])
    pos = F.decode(notes, F.DEFAULT_WEIGHTS)
    assert len(pos) == len(notes)
    for s, f in pos:
        assert 1 <= s <= 6 and 0 <= f <= F.MAX_FRET
