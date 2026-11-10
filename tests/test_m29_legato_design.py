"""M29 — L5.8: ornaments are DESIGNED at arrangement time, not guessed later.

The contract is deliberately conservative: designing a legato may only
LENGTHEN a note so two attacks touch, and attach a notational Technique. It
must never add a note, move an onset, or change a pitch -- those are the parts
the end-to-end accuracy score measures.
"""

import os
import sys
from types import SimpleNamespace

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models import PlacedNote, Technique
from arrange import OPEN_MIDI
from arrangement import design_legato
from quantize import quantize_placed
from technique import infer_techniques


def _p(onset, fret, string=1, duration=0.25, role="melody", technique=None):
    return PlacedNote(pitch=OPEN_MIDI[string] + fret, onset=onset,
                      duration=duration, string=string, fret=fret,
                      finger=0, pluck="", role=role, technique=technique)


def _an(tempo=120.0):
    return SimpleNamespace(tempo=tempo, chords=[], beats=[], key="C major",
                           sections=[], downbeats=[])


def _tech(p):
    return p.technique is not None and not p.technique.is_empty()


# --------------------------------------------------------------------------- #
# 1. the core contract
# --------------------------------------------------------------------------- #

def test_design_makes_a_gapped_pair_touch_and_marks_it():
    a = _p(0.0, 5, duration=0.25)      # ends at 0.25
    b = _p(0.5, 6, duration=0.25)      # begins at 0.5 -> a 0.25 gap
    marked = design_legato([a, b], _an(), per_bar=1)
    assert marked == 1
    assert abs(a.duration - 0.5) < 1e-9, "the string must not stop sounding"
    assert b.technique is not None and b.technique.hammer


def test_design_never_adds_notes_or_changes_pitch_and_onset():
    notes = [_p(0.0, 5, duration=0.25), _p(0.5, 4, duration=0.25)]
    before = [(n.pitch, n.onset, n.string, n.fret) for n in notes]
    design_legato(notes, _an(), per_bar=1)
    assert [(n.pitch, n.onset, n.string, n.fret) for n in notes] == before
    assert notes[1].technique is not None and notes[1].technique.pull_off


def test_a_two_fret_ornament_is_designed_by_l5():
    """5h7 is ubiquitous in published fingerstyle charts. The post-hoc scan
    refuses to guess it (it cannot tell an ornament from a fingering move);
    L5 can, because it DECIDES, and the per-bar budget keeps it rare."""
    a, b = _p(0.0, 5, duration=0.25), _p(0.5, 7, duration=0.25)
    assert design_legato([a, b], _an(), per_bar=1) == 1
    assert b.technique is not None and b.technique.hammer


def test_inference_still_refuses_to_guess_a_two_fret_step():
    """The conservative M18 contract is intact: only L5 designs 2-fret
    ornaments, a bare post-hoc scan must still leave them alone."""
    a, b = _p(0.0, 7, duration=0.25), _p(0.25, 9, duration=0.25)
    out = infer_techniques([a, b], tempo=120.0)
    assert not _tech(out[0]) and not _tech(out[1])


def test_pairs_that_already_touch_are_left_to_the_inference_layer():
    a, b = _p(0.0, 5, duration=0.25), _p(0.25, 6, duration=0.25)
    assert design_legato([a, b], _an(), per_bar=1) == 0
    assert abs(a.duration - 0.25) < 1e-9
    assert not _tech(b)


def test_legato_is_a_property_of_one_string():
    a = _p(0.0, 5, string=1, duration=0.25)
    b = _p(0.5, 6, string=2, duration=0.25)
    assert design_legato([a, b], _an(), per_bar=1) == 0


# --------------------------------------------------------------------------- #
# 2. the budget keeps printed symbols tasteful
# --------------------------------------------------------------------------- #

def test_per_bar_budget_is_respected():
    # Four eligible pairs inside ONE 4/4 bar (2 s at 120 BPM). Separate
    # strings keep each pair an independent same-string neighbour chain.
    notes = []
    for st in (1, 2, 3, 4):
        notes += [_p(0.0, 5, string=st, duration=0.25),
                  _p(0.5, 6, string=st, duration=0.25)]
    assert design_legato(notes, _an(), per_bar=1) == 1
    assert design_legato.last_count == 1


def test_per_bar_zero_disables_design():
    a, b = _p(0.0, 5, duration=0.25), _p(0.5, 6, duration=0.25)
    assert design_legato([a, b], _an(), per_bar=0) == 0
    assert not _tech(b)


# --------------------------------------------------------------------------- #
# 3. the marks must survive the export chain
# --------------------------------------------------------------------------- #

def test_quantize_placed_keeps_the_technique():
    """quantize_placed rebuilds every PlacedNote; it used to drop `technique`
    and silently erase everything L5.8 had designed."""
    a, b = _p(0.0, 5, duration=0.25), _p(0.5, 6, duration=0.25)
    design_legato([a, b], _an(), per_bar=1)
    out = quantize_placed([a, b], _an(), subdivision=2)
    assert out[1].technique is not None and out[1].technique.hammer


def test_inference_does_not_restate_a_designed_pair():
    a, b = _p(0.0, 5, duration=0.25), _p(0.5, 6, duration=0.25)
    design_legato([a, b], _an(), per_bar=1)
    out = infer_techniques([a, b], tempo=120.0)
    assert out[1].technique is not None and out[1].technique.hammer
    assert infer_techniques.last_count == 0, "designed pair counted twice"


if __name__ == "__main__":
    import pytest
    raise SystemExit(pytest.main([__file__, "-q"]))
