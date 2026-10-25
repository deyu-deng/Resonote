"""M20 -- repairing a damaged beat grid.

beat_this is good at the beat level and occasionally bad at the grid: on one
GuitarSet excerpt it returned 34 beats over 32.3 s where the music has 64, with
intervals from 0.26 s to 2.34 s. At 75 BPM an eighth note is 0.40 s long
instead of 0.25 s, so every rhythmic value in the printed score comes out wrong
and the notes quantize onto the wrong slots.

The repair is deliberately conservative: it only fires when the grid is
irregular enough that it cannot be a quantization target anyway, it recovers
the period from the intervals' own integer structure, and it says so out loud.
These tests pin the arithmetic and the two ways it can go wrong -- picking a
subdivision, or firing on a grid that was fine.
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import beats
from beats import _base_period, _rebuild_grid, _regularity


# --------------------------------------------------------------------------- #
# regularity
# --------------------------------------------------------------------------- #

def test_a_metronome_grid_reads_as_regular():
    assert _regularity(np.full(20, 0.5)) == 0.0


def test_a_slightly_loose_grid_stays_below_the_threshold():
    # expressive timing, not a broken tracker
    rng = np.random.default_rng(0)
    ibis = 0.5 + rng.normal(0, 0.012, 40)
    assert _regularity(ibis) < beats.REGULARITY_TOL


def test_a_grid_with_dropped_beats_exceeds_the_threshold():
    # the real file's shape: some beats, some doubles, some triples
    ibis = np.array([0.5, 0.5, 0.52, 1.0, 1.5, 0.48, 2.0, 0.5, 1.0, 0.26])
    assert _regularity(ibis) > beats.REGULARITY_TOL


# --------------------------------------------------------------------------- #
# period recovery
# --------------------------------------------------------------------------- #

def test_recovers_the_period_when_beats_were_dropped():
    # true period 0.5, but half the beats are missing so the median is 1.0
    ibis = np.array([0.5, 0.5, 1.0, 1.0, 0.5, 1.5, 1.0, 0.5, 2.0, 1.0])
    p = _base_period(ibis)
    assert abs(p - 0.5) < 0.02, p


def test_does_not_pick_a_subdivision_of_the_true_period():
    """The failure this exists to avoid, and one I actually hit. A divisor of
    the true period explains every interval just as well at higher multiples,
    so an unweighted fit chose the eighth note (244 BPM) over the beat (119).
    Fitting at 1x must count more than fitting at 4x."""
    ibis = np.array([0.26, 0.48, 0.5, 0.52, 0.54, 0.76, 0.78, 1.0, 1.02,
                     1.5, 2.3, 0.5, 1.0, 0.74, 1.3])
    p = _base_period(ibis)
    assert abs(p - 0.5) < 0.05, f"picked {p} ({60 / p:.0f} BPM), not the beat"


def test_ignores_garbage_too_short_to_conclude_anything():
    assert _base_period(np.array([0.5])) == 0.0
    assert _base_period(np.array([])) == 0.0


def test_a_clean_period_is_returned_unchanged():
    ibis = np.full(16, 0.6)
    p = _base_period(ibis)
    assert abs(p - 0.6) < 0.02, p


# --------------------------------------------------------------------------- #
# grid rebuild
# --------------------------------------------------------------------------- #

def test_rebuild_spans_the_detected_beats_at_a_constant_period():
    beats_in = np.array([0.0, 0.5, 1.5, 2.0, 3.5])
    out = _rebuild_grid(beats_in, 0.5)
    d = np.diff(out)
    assert np.allclose(d, 0.5), d
    assert out[0] == 0.0
    assert abs(out[-1] - 3.5) <= 0.5 + 1e-9


def test_rebuild_fills_the_gaps_the_tracker_left():
    # three beats where seven belong
    beats_in = np.array([0.0, 0.5, 3.0])
    out = _rebuild_grid(beats_in, 0.5)
    assert len(out) == 7


def test_rebuild_is_a_no_op_for_degenerate_input():
    assert np.array_equal(_rebuild_grid(np.array([1.0]), 0.5), np.array([1.0]))
    assert np.array_equal(_rebuild_grid(np.array([1.0, 2.0]), 0.0),
                          np.array([1.0, 2.0]))
    assert np.array_equal(_rebuild_grid(np.array([2.0, 2.0]), 0.5),
                          np.array([2.0, 2.0]))


# --------------------------------------------------------------------------- #
# detect(): the repair must not fire on a healthy grid
# --------------------------------------------------------------------------- #

def test_detect_leaves_a_clean_grid_alone(monkeypatch):
    """A model that returns a tidy grid must come back untouched -- repairing
    a good grid would silently replace real timing with a metronome."""
    grid = np.arange(0, 20, 0.5)

    class FakeModel:
        def __call__(self, audio, sr):
            return grid.copy(), np.array([0.0, 2.0, 4.0])

    monkeypatch.setattr(beats, "available", lambda: True)
    monkeypatch.setattr(beats, "_MODEL", FakeModel())
    out = beats.detect(np.zeros(16000, dtype=np.float32), 16000)
    assert np.allclose(out["beats"], grid)
    assert abs(out["tempo"] - 120.0) < 0.5
    assert out["irregularity"] < beats.REGULARITY_TOL


def test_detect_repairs_a_broken_grid_and_says_so(monkeypatch, capsys):
    broken = np.array([0.0, 0.5, 1.0, 2.0, 2.5, 4.0, 4.5, 5.0, 6.5, 7.0])

    class FakeModel:
        def __call__(self, audio, sr):
            return broken.copy(), np.array([0.0, 2.0])

    monkeypatch.setattr(beats, "available", lambda: True)
    monkeypatch.setattr(beats, "_MODEL", FakeModel())
    out = beats.detect(np.zeros(16000, dtype=np.float32), 16000)

    assert np.allclose(np.diff(out["beats"]), 0.5)
    assert len(out["beats"]) > len(broken)
    assert abs(60.0 / 0.5 - out["tempo"]) < 2.0
    # the report is part of the contract: a silent repair is a lie about
    # what the pipeline actually did
    assert "irregular" in capsys.readouterr().out
