"""M27 — printed-tab engraving conventions (research-driven fixes).

These pin the four defects found by inspecting the full-song 《Melody》 PDF
against MusicXML / MuseScore conventions:

1. slurs drawn across half a bar because only the *gap* between notes was
   checked, not the onset-to-onset span;
2. a printed rest for every accompanying voice (2-5 per bar) and stems
   flipping direction inside a beat;
3. right-hand p/i/m/a written as the non-existent <right-hand> element, and
   a left-hand digit over nearly every note;
4. a hardcoded C key signature and no chord names at all.

They are deliberately about what the FILE says, not about taste: each one is
a spec violation with a determinate right answer.
"""

import os
import sys
import xml.etree.ElementTree as ET
from types import SimpleNamespace

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models import PlacedNote, Technique
from arrange import OPEN_MIDI
from musicxml_export import (build_musicxml, _xml_technique_marks,
                             _finger_marks, _key_signature)
from technique import infer_techniques, legato_max_span


def _p(onset, fret, duration=0.25, string=1, finger=0, pluck=""):
    return PlacedNote(pitch=OPEN_MIDI[string] + fret, onset=onset,
                      duration=duration, string=string, fret=fret,
                      finger=finger, pluck=pluck, role="melody")


def _root(placed, **kw):
    return ET.fromstring(build_musicxml(placed, **kw))


# --------------------------------------------------------------------------- #
# 1. long curves
# --------------------------------------------------------------------------- #

def test_a_note_that_rings_for_a_bar_is_not_a_hammer_on():
    """gap == 0 is NOT enough: the first note simply sustained until the second
    began. Marking it drew slurs up to 2.43 s long on the printed page."""
    a = _p(0.0, 5, duration=2.0)
    b = _p(2.0, 6, duration=0.25)
    out = infer_techniques([a, b], tempo=120.0)
    assert out[1].technique is None


def test_a_short_legato_pair_is_still_marked():
    a = _p(0.0, 5, duration=0.25)
    b = _p(0.25, 6, duration=0.25)
    out = infer_techniques([a, b], tempo=120.0)
    assert out[1].technique is not None and out[1].technique.hammer


def test_the_writer_refuses_a_long_slur_even_with_a_preloaded_technique():
    """The guard also lives at the export layer: imported / hand-edited notes
    never went through infer_techniques, and must not paint a long curve."""
    a = _p(0.0, 5, duration=2.0)
    b = _p(2.0, 6, duration=0.25)
    b.technique = Technique(hammer=True)
    marks = _xml_technique_marks([a, b], tempo=120.0)
    started = [el for v in marks.values() for el, _ in v["starts"]]
    assert "slur" not in started and "hammer-on" not in started


def test_the_writer_still_draws_a_short_slur():
    a = _p(0.0, 5, duration=0.25)
    b = _p(0.25, 6, duration=0.25)
    b.technique = Technique(hammer=True)
    marks = _xml_technique_marks([a, b], tempo=120.0)
    started = [el for v in marks.values() for el, _ in v["starts"]]
    assert "slur" in started and "hammer-on" in started


def test_max_span_scales_with_tempo():
    assert abs(legato_max_span(120.0) - 0.5) < 1e-9
    assert abs(legato_max_span(60.0) - 1.0) < 1e-9
    assert legato_max_span(0) > 0           # unusable tempo must not crash


# --------------------------------------------------------------------------- #
# 2. rests and stems
# --------------------------------------------------------------------------- #

def _two_voice_root():
    # bass rings the whole bar; melody enters halfway -> voice 2 needs rests
    placed = [_p(0.0, 0, duration=2.0, string=6),
              _p(1.0, 0, duration=0.5, string=1)]
    return _root(placed, tempo=120.0)


def test_accompanying_voice_rests_are_hidden_not_deleted():
    """print-object=no keeps the timeline complete (each voice must still sum
    to a whole bar) while removing the wall of rest glyphs."""
    root = _two_voice_root()
    rests = [n for n in root.findall(".//note") if n.find("rest") is not None]
    assert rests, "the second voice still needs its timeline"
    lower = [n for n in rests if n.findtext("voice") == "2"]
    assert lower and all(n.get("print-object") == "no" for n in lower)
    # they are still counted by duration checks
    total = sum(int(n.findtext("duration")) for n in lower)
    assert total > 0


def test_no_rests_are_printed_on_a_tab_staff():
    """After L5 weaving, voice 1 also gets short rests on nearly every
    off-beat. On a TAB staff rhythm is read from stems/beams, so printing
    those squiggles turns every bar into clutter. ALL rests are hidden; their
    durations still fill each voice's timeline."""
    placed = [_p(0.0, 0, duration=0.5, string=1)]
    root = _root(placed, tempo=120.0)
    rests = [n for n in root.findall(".//note") if n.find("rest") is not None]
    assert rests and all(n.get("print-object") == "no" for n in rests)


def test_stem_direction_is_fixed_per_voice():
    root = _two_voice_root()
    notes = [n for n in root.findall(".//note") if n.find("rest") is None]
    by_voice = {}
    for n in notes:
        by_voice.setdefault(n.findtext("voice"), set()).add(n.findtext("stem"))
    assert by_voice == {"1": {"up"}, "2": {"down"}}


# --------------------------------------------------------------------------- #
# 3. pluck + fingering density
# --------------------------------------------------------------------------- #

def test_right_hand_fingering_uses_the_standard_pluck_element():
    placed = [_p(0.0, 3, string=6, finger=3, pluck="p")]
    root = _root(placed, tempo=120.0)
    assert root.find(".//technical/pluck").text == "p"
    assert root.find(".//technical/right-hand") is None


def test_printed_tabs_do_not_show_left_hand_fingering():
    """Published fingerstyle charts leave 1-4 off the page: the fret numbers
    already say where the fretting hand goes. `print_fingering=True` keeps the
    ability available (GP5 always carries the full fingering)."""
    placed = [_p(i * 0.25, 5, finger=1) for i in range(16)]
    assert _root(placed, tempo=120.0).findall(".//fingering") == []
    root = _root(placed, tempo=120.0, print_fingering=True)
    digits = root.findall(".//fingering")
    assert 0 < len(digits) <= 4, f"{len(digits)} digits over 16 notes"


def test_right_hand_letters_do_not_stack_over_every_chord():
    """<pluck> is now a REAL element, which means 2033 p/i/m/a letters used
    to appear on the four-page score, three or four deep over each chord."""
    placed = [_p(i * 0.25, 5, finger=1, pluck="i") for i in range(16)]
    root = _root(placed, tempo=120.0)
    plucks = root.findall(".//pluck")
    assert 0 < len(plucks) <= 4, f"{len(plucks)} pluck letters over 16 notes"
    assert root.findall(".//fingering") == []


def test_a_note_with_no_pluck_prints_no_pluck():
    root = _root([_p(0.0, 3, finger=1)], tempo=120.0)
    assert root.findall(".//pluck") == []


def test_fret_changes_inside_one_block_do_not_add_digits():
    """A chord puts four different frets at the same onset. Treating each as
    a 'hand position change' made the printed score DENSER, not sparser
    (455 -> 654 fingering elements on the real song)."""
    placed = [_p(0.0, 3, finger=1), _p(0.25, 9, finger=1),
              _p(0.5, 12, finger=1), _p(0.75, 5, finger=1)]
    marked = _finger_marks(placed, 120.0)
    assert marked == {id(placed[0])}


# --------------------------------------------------------------------------- #
# 4. key signature and chord names
# --------------------------------------------------------------------------- #

def test_major_key_writes_its_real_signature():
    assert _key_signature("B major") == (5, "major")
    root = _root([_p(0.0, 0)], key="B major")
    assert root.find(".//key/fifths").text == "5"
    assert root.find(".//key/mode").text == "major"


def test_minor_key_uses_its_relative_major_signature():
    assert _key_signature("C# minor") == (4, "minor")
    root = _root([_p(0.0, 0)], key="C# minor")
    assert root.find(".//key/fifths").text == "4"
    assert root.find(".//key/mode").text == "minor"


def test_unknown_or_missing_key_falls_back_to_c_major():
    assert _key_signature("") == (0, None)
    assert _key_signature("nonsense") == (0, None)
    assert _root([_p(0.0, 0)]).find(".//key/fifths").text == "0"


def test_chord_segments_become_harmony_names_above_the_bars():
    chords = [SimpleNamespace(label="F#m7", root=6, quality="m7",
                              start=0.0, end=2.0, confidence=1.0),
              SimpleNamespace(label="B7", root=11, quality="7",
                              start=2.0, end=4.0, confidence=1.0)]
    placed = [_p(0.0, 0, duration=0.5, string=6),
              _p(2.5, 0, duration=0.5, string=6)]
    root = _root(placed, tempo=120.0, chords=chords)
    hs = root.findall(".//harmony")
    assert len(hs) == 2
    assert hs[0].find("root/root-step").text == "F"
    assert hs[0].find("root/root-alter").text == "1"
    assert hs[0].find("kind").text == "minor-seventh"
    assert hs[0].find("kind").get("text") == "m7"
    assert hs[1].find("kind").text == "dominant"


def test_no_analysis_means_no_chord_names():
    root = _root([_p(0.0, 0)], tempo=120.0)
    assert root.findall(".//harmony") == []


def test_a_no_chord_segment_is_skipped():
    chords = [SimpleNamespace(label="N", root=-1, quality="",
                              start=0.0, end=2.0, confidence=0.0)]
    root = _root([_p(0.0, 0)], tempo=120.0, chords=chords)
    assert root.findall(".//harmony") == []


# --------------------------------------------------------------------------- #
# 5. staff + tab: the published fingerstyle layout
# --------------------------------------------------------------------------- #

def _staffed():
    # A melody note, a bass note and a chord tone: three voices, so the
    # <backup> bookkeeping has real work to do.
    return [_p(0.0, 0, string=1, finger=1, pluck="i"),
            _p(0.0, 3, string=6, finger=3, pluck="p"),
            _p(0.5, 5, string=2, finger=1, pluck="m")]


def test_two_staves_are_two_full_passes_with_a_backup():
    root = _root(_staffed(), tempo=120.0, staves=2)
    real = [n for n in root.findall(".//note") if n.find("rest") is None]
    staves = [n.findtext("staff") for n in real]
    assert staves == sorted(staves), "staff 1 pass must come before staff 2"
    assert set(staves) == {"1", "2"}
    assert all(len(n.findall("staff")) == 1 for n in real)
    assert len(root.findall(".//backup")) >= 1


def test_only_the_tab_staff_carries_fret_string_and_pluck():
    root = _root(_staffed(), tempo=120.0, staves=2)
    for n in root.findall(".//note"):
        if n.find("rest") is not None:
            continue
        on_tab = n.findtext("staff") == "2"
        assert (n.find(".//technical/fret") is not None) == on_tab
        if n.find(".//technical/pluck") is not None:
            assert on_tab, "p/i/m/a belongs on the TAB, not the staff"
    assert root.findall(".//fingering") == []       # printed charts omit 1-4


def test_two_staves_keep_voice_ids_apart_and_one_stem_per_voice():
    root = _root(_staffed(), tempo=120.0, staves=2)
    voices = {n.findtext("voice") for n in root.findall(".//note")}
    assert "1" in voices and any(int(v) > 100 for v in voices if v.isdigit())
    stems = {(n.findtext("voice"), n.findtext("stem"))
             for n in root.findall(".//note") if n.find("stem") is not None}
    assert all(s in ("up", "down") for _, s in stems)


def test_chord_names_and_tempo_belong_to_the_five_line_staff():
    chords = [SimpleNamespace(label="Am", root=9, quality="m",
                              start=0.0, end=2.0, confidence=1.0)]
    root = _root(_staffed(), tempo=120.0, staves=2, chords=chords)
    assert root.find(".//harmony/staff").text == "1"
    assert root.find(".//direction/staff").text == "1"


def test_tab_only_layout_is_unchanged_by_the_two_staff_work():
    root = _root(_staffed(), tempo=120.0)
    assert root.find(".//attributes/staves") is None
    assert all(n.find("staff") is None for n in root.findall(".//note"))
    assert len(root.findall(".//fret")) == 3
    assert len(root.findall(".//backup")) <= 2      # one per extra voice


if __name__ == "__main__":
    import pytest
    raise SystemExit(pytest.main([__file__, "-q"]))
