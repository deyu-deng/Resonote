"""M22 — the per-score checklist (``--report``).

What it must get right is *which* moments are worth a human's attention, and
the failure mode that matters is silence: a checklist that says "all fine"
when the bar is unplayable is worse than no checklist, because it is trusted.
"""

import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models import PlacedNote, Technique
from arrange import OPEN_MIDI
from report import analyse, build_report


def pn(fret, onset, dur=0.5, string=3, role="melody"):
    return PlacedNote(pitch=OPEN_MIDI[string] + fret, onset=onset, duration=dur,
                      string=string, fret=fret, finger=1, role=role)


def test_an_empty_score_says_so():
    assert "没有音符" in build_report([], tempo=120.0, title="x")


def test_a_clean_score_reports_nothing_to_fix():
    placed = [pn(1, 0.0), pn(3, 0.5), pn(5, 1.0)]
    text = build_report(placed, tempo=120.0)
    assert "没有。全部在 5 品以内。" in text


def test_an_impossible_stretch_is_listed_with_its_measure():
    # fret 1 and fret 12 at the same instant: no hand covers that
    placed = [pn(1, 0.0, 1.0, 6), pn(12, 0.0, 1.0, 1)]
    d = analyse(placed, tempo=120.0)
    assert len(d["stuck"]) == 1
    assert d["stuck"][0]["span"] == 11
    assert d["stuck"][0]["measure"] == 1
    assert "11" in build_report(placed, tempo=120.0)


def test_an_open_string_is_not_a_stretch():
    """fret 0 costs no finger, so it does not constrain the hand.

    The verifier used to include it, which reported 44 unplayable moments on
    《Melody》 where there were 12 -- the open low E under a fret-7 melody is a
    normal fingerstyle figure, not an eight-fret reach.
    """
    placed = [pn(0, 0.0, 1.0, 6), pn(7, 0.0, 1.0, 1)]
    d = analyse(placed, tempo=120.0)
    assert d["stuck"] == []


def test_more_than_four_attacks_at_once_is_listed():
    placed = [pn(f, 0.0, 0.5, s) for f, s in
              ((1, 1), (1, 2), (1, 3), (1, 4), (1, 5))]
    d = analyse(placed, tempo=120.0)
    assert len(d["crowded"]) == 1
    assert d["crowded"][0]["count"] == 5


def test_high_positions_are_listed():
    placed = [pn(14, 0.0, 0.5, 1)]
    d = analyse(placed, tempo=120.0)
    assert len(d["high"]) == 1


def test_techniques_are_listed_with_their_direction():
    a = pn(5, 0.0)
    b = pn(6, 0.5)
    b.technique = Technique(hammer=True)
    c = pn(6, 1.0)
    d = pn(5, 1.5)
    d.technique = Technique(pull_off=True)
    e = pn(5, 2.0)
    f = pn(9, 2.5)
    e.technique = Technique(slide=9)
    d2 = analyse([a, b, c, d, e, f], tempo=120.0)
    kinds = [t["kind"] for t in d2["techniques"]]
    assert any("击弦" in k for k in kinds)
    assert any("勾弦" in k for k in kinds)
    assert any("滑音" in k for k in kinds)


def test_the_report_counts_only_real_findings():
    """A wall of false positives is the same failure as silence: the reader
    stops looking. Three ordinary notes must produce an empty checklist."""
    placed = [pn(5, 0.0), pn(6, 0.5), pn(7, 1.0)]
    d = analyse(placed, tempo=120.0)
    assert d["stuck"] == [] and d["crowded"] == [] and d["high"] == []
    assert d["techniques"] == []
