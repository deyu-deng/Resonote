"""M25 -- the bar lines finally read the downbeat track.

beat_this reports downbeats, and ``AnalysisResult`` has carried them since the
audio-grid work -- but nothing consumed them. ``_build_bars`` chunked the beat
grid from its first beat, which silently assumes beat 1 of the grid is a
downbeat; when it is not (a song whose transcription starts mid-bar), every
chord boundary, section and printed measure line is shifted by the same
offset, and the exporters anchored measure 1 at the first *note*, so the
printed bars disagreed with the analysed ones by construction.

This milestone wires the downbeat track through: bars run between real
downbeats (with a pickup bar in front when the grid starts mid-bar), the
exporters start their measure grid at the downbeat, and a pickup before that
downbeat backs the grid off whole measures instead of being clamped onto
beat 1. The fallbacks are deliberate: a downbeat track that lost a downbeat
would weld two bars into one, which is worse than the old phase error, so
anything implausible falls back to plain chunking.
"""

import os
import sys
import xml.etree.ElementTree as ET

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import analysis as analysis_module
from analysis import _build_bars, analyze
from models import Note, PlacedNote
from pipeline import measure_anchor
from musicxml_export import build_musicxml
from tab_pdf import _grid

import numpy as np


def _grid_beats(n=16, period=0.5, start=0.0):
    return [round(start + i * period, 4) for i in range(n)]


# --------------------------------------------------------------------------- #
# _build_bars: the downbeat path
# --------------------------------------------------------------------------- #

def test_downbeats_on_the_grid_match_plain_chunking():
    beats = _grid_beats()
    downbeats = [beats[i] for i in range(0, len(beats) - 1, 4)]
    assert _build_bars(beats, 8.0, downbeats=downbeats) == \
        _build_bars(beats, 8.0)


def test_a_grid_that_starts_mid_bar_gets_a_pickup_bar():
    # the tracker locks on at 0.0 but the music's first downbeat is at 0.5:
    # chunking would put every bar line two beats late
    beats = _grid_beats()
    downbeats = [beats[i] for i in range(1, len(beats) - 1, 4)]
    bars = _build_bars(beats, 8.0, downbeats=downbeats)
    assert bars[0] == (0.0, 0.5)               # one-beat pickup in front
    assert bars[1][0] == 0.5                   # then bars that start on the
    assert abs((bars[2][0] - bars[1][0]) - 2.0) < 1e-9   # real downbeats


def test_a_lost_downbeat_falls_back_to_chunking():
    # a 7-beat gap between downbeats means the tracker dropped one; honouring
    # it would weld two bars into one, which reads worse than the old phase
    beats = _grid_beats()
    chunked = _build_bars(beats, 8.0)
    bad = [0.0, 2.0, 5.5, 7.5]                 # 3.5 s = 7 beats between 2 and 5.5
    assert _build_bars(beats, 8.0, downbeats=bad) == chunked


def test_a_single_downbeat_cannot_build_bars():
    beats = _grid_beats()
    chunked = _build_bars(beats, 8.0)
    assert _build_bars(beats, 8.0, downbeats=[2.0]) == chunked
    assert _build_bars(beats, 8.0, downbeats=[]) == chunked


def test_a_huge_pickup_is_a_lost_downbeat_not_an_intro():
    # first downbeat 7 beats in: the tracker missed the earlier ones, and a
    # 7-beat "pickup bar" would be nonsense on a printed score
    beats = _grid_beats()
    chunked = _build_bars(beats, 8.0)
    late = [3.5, 5.5, 7.5]                     # 3.5 s = 7 beats after beats[0]
    assert _build_bars(beats, 8.0, downbeats=late) == chunked


def test_a_note_before_the_first_beat_joins_the_first_bar():
    # AMT pickups earlier than the grid: they used to sit outside every bar
    # and were invisible to the chord timeline
    beats = _grid_beats(start=0.5)
    assert _build_bars(beats, 8.0, notes_start=0.2)[0][0] == 0.2
    assert _build_bars(beats, 8.0, notes_start=0.2,
                       downbeats=[2.5, 4.5, 6.5])[0][0] == 0.2


def test_trailing_notes_extend_the_last_downbeat_bar():
    beats = _grid_beats()
    bars = _build_bars(beats, 9.1, downbeats=[0.0, 2.0, 4.0, 6.0])
    assert abs(bars[-1][1] - 9.1) < 1e-9


# --------------------------------------------------------------------------- #
# the wiring inside analyze()
# --------------------------------------------------------------------------- #

def test_analyze_hands_its_downbeats_to_the_bar_builder(monkeypatch):
    real = analysis_module._build_bars
    captured = {}

    def spy(beats_, notes_end, beats_per_bar=4, downbeats=None, notes_start=0.0):
        captured["downbeats"] = downbeats
        captured["notes_start"] = notes_start
        return real(beats_, notes_end, beats_per_bar, downbeats, notes_start)

    monkeypatch.setattr(analysis_module, "_build_bars", spy)

    def fake_detect(audio, sr):
        return {"beats": _grid_beats(),
                "downbeats": [0.5, 2.5, 4.5, 6.5],
                "tempo": 120.0,
                "irregularity": 0.0}

    monkeypatch.setattr("beats.detect", fake_detect)
    notes = [Note(pitch=60, onset=0.0, duration=0.5),
             Note(pitch=62, onset=0.5, duration=2.0),
             Note(pitch=64, onset=2.5, duration=2.0)]
    res = analyze(notes, audio=np.zeros(100), sr=44100, backend="note-based")
    assert captured["downbeats"] == [0.5, 2.5, 4.5, 6.5]
    assert captured["notes_start"] == 0.0
    assert res.downbeats == [0.5, 2.5, 4.5, 6.5]


# --------------------------------------------------------------------------- #
# measure_anchor
# --------------------------------------------------------------------------- #

class _Stub:
    def __init__(self, downbeats):
        self.downbeats = downbeats


def test_measure_anchor_is_the_first_downbeat():
    assert measure_anchor(_Stub([2.5, 6.5])) == 2.5


def test_measure_anchor_is_none_without_downbeats():
    assert measure_anchor(_Stub([])) is None
    assert measure_anchor(None) is None
    assert measure_anchor(object()) is None     # no attribute at all


# --------------------------------------------------------------------------- #
# exporters: measure 1 starts at the anchor
# --------------------------------------------------------------------------- #

def _placed(pitch, onset, string, fret):
    return PlacedNote(pitch=pitch, onset=onset, duration=0.5,
                      string=string, fret=fret, finger=1)


def _frets_by_measure(xml):
    root = ET.fromstring(xml)
    out = []
    for m in root.findall("./part/measure"):
        out.append([n.find(".//fret").text
                    for n in m.findall("note") if n.find(".//fret") is not None])
    return out


def test_without_an_anchor_the_grid_starts_at_the_first_note():
    placed = [_placed(60, 1.0, 2, 1), _placed(64, 2.0, 3, 2)]
    assert _frets_by_measure(build_musicxml(placed, tempo=120.0)) == \
        [["1", "2"]]


def test_the_downbeat_anchor_puts_the_first_note_after_the_bar_line():
    # first note ON the downbeat: measure 1, slot 0 -- same visible result as
    # first-note anchoring, but reached through the downbeat, so later bars
    # stay aligned with the music's
    placed = [_placed(64, 2.0, 3, 2), _placed(60, 2.5, 2, 1)]
    assert _frets_by_measure(
        build_musicxml(placed, tempo=120.0, anchor=2.0)) == [["2", "1"]]


def test_a_pickup_gets_its_own_leading_measure():
    # pickup at 1.0 s, downbeat at 2.0 s (one bar of 2.0 s at 120 BPM):
    # the grid backs off one measure, the pickup opens measure 1 in its
    # second half, and the downbeat note starts measure 2. Before, the pickup
    # was clamped onto beat 1 of measure 1 -- on the printed page, an upbeat
    # that reads as a downbeat.
    placed = [_placed(60, 1.0, 2, 1), _placed(64, 2.0, 3, 2)]
    frets = _frets_by_measure(build_musicxml(placed, tempo=120.0, anchor=2.0))
    assert frets[0] == ["1"]                   # pickup alone in measure 1
    assert frets[1][0] == "2"                  # downbeat note opens measure 2


def test_a_pickup_longer_than_one_bar_still_lands_in_measure_1():
    placed = [_placed(60, 0.4, 2, 1), _placed(64, 4.0, 3, 2)]
    frets = _frets_by_measure(build_musicxml(placed, tempo=120.0, anchor=4.0))
    assert frets[0] == ["1"]


def test_tab_pdf_grid_follows_the_same_anchor():
    placed = [_placed(60, 1.0, 2, 1), _placed(64, 2.0, 3, 2)]
    items, total = _grid(placed, 120.0, 8, anchor=2.0)
    slots = {p.fret: s for s, _l, p in items}
    assert slots[1] == 4                       # pickup: measure 1, second half
    assert slots[2] == 8                       # downbeat: measure 2, slot 0
    assert total == 16                         # two measures exactly
