"""L6.5 technique inference + rendering (M18).

The rendering half is exact and is tested by round-tripping through the real
exporters; the inference half is a heuristic and is tested for what it
guarantees (never touches pitch, never fires on a separate pluck) rather than
for musical taste.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import guitarpro as gp

from models import PlacedNote, Technique
from technique import infer_techniques, _eighth_at
from gp_export import to_gp5


def _p(string, fret, onset, duration=0.25, role="melody", pitch=None):
    from arrange import OPEN_MIDI
    return PlacedNote(
        pitch=pitch if pitch is not None else OPEN_MIDI[string] + fret,
        onset=onset, duration=duration, string=string, fret=fret,
        finger=1 if fret else 0, role=role)


def _has(placed, **kw):
    for p in placed:
        t = p.technique
        if t is not None and all(getattr(t, k) == v for k, v in kw.items()):
            return True
    return False


# --------------------------------------------------------------------------- #
# inference
# --------------------------------------------------------------------------- #

def test_hammer_on_same_string_one_semitone_legato():
    # A5 -> A#5 on the same string, the second starting right as the first
    # ends: the string never re-sounds, so the left hand made the second note.
    placed = [_p(1, 5, 0.0), _p(1, 6, 0.25)]
    out = infer_techniques(placed, tempo=120.0)
    assert out[1].technique is not None and out[1].technique.hammer


def test_pull_off_same_shape_descending():
    placed = [_p(1, 6, 0.0), _p(1, 5, 0.25)]
    out = infer_techniques(placed, tempo=120.0)
    assert out[1].technique is not None and out[1].technique.hammer


def test_slide_two_to_five_frets_records_target_fret():
    placed = [_p(1, 5, 0.0, duration=0.25), _p(1, 9, 0.25, duration=0.25)]
    out = infer_techniques(placed, tempo=120.0)
    assert out[0].technique is not None and out[0].technique.slide == 9


def test_no_slide_when_the_source_note_is_long():
    # A held note followed by a note several frets away is a re-pick with a
    # position jump, not a slide -- the finger had time to leave the string.
    placed = [_p(1, 5, 0.0, duration=2.0), _p(1, 9, 2.0, duration=0.25)]
    out = infer_techniques(placed, tempo=120.0)
    assert not _has(out, slide=9) and not _has(out, hammer=True)


def test_separate_pluck_in_time_is_not_legato():
    # Two notes a whole beat apart on the same string: two plucks.
    placed = [_p(1, 5, 0.0, duration=0.25), _p(1, 6, 2.0, duration=0.25)]
    out = infer_techniques(placed, tempo=120.0)
    assert not _has(out, hammer=True)


def test_different_strings_never_form_a_technique():
    # A 1-semitone step across strings is a different finger, not a hammer.
    placed = [_p(2, 5, 0.0), _p(1, 7, 0.25)]
    out = infer_techniques(placed, tempo=120.0)
    assert not _has(out, hammer=True)


def test_open_string_is_never_a_slide_or_hammer():
    # No finger on the string means nothing to slide or hammer with.
    placed = [_p(2, 0, 0.0), _p(2, 1, 0.25)]
    out = infer_techniques(placed, tempo=120.0)
    assert not _has(out, hammer=True) and not _has(out, slide=1)


def test_same_fret_twice_is_a_repick_not_a_technique():
    placed = [_p(1, 7, 0.0), _p(1, 7, 0.25)]
    out = infer_techniques(placed, tempo=120.0)
    assert out[0].technique is None and out[1].technique is None


def test_inference_never_changes_pitch_or_string():
    # The invariant the whole pipeline leans on. A technique is notation, not
    # sound, so nothing it marks may move a note.
    placed = [_p(1, 5, 0.0), _p(1, 6, 0.25), _p(1, 9, 0.5, duration=0.25),
              _p(3, 4, 0.0), _p(3, 5, 0.25)]
    before = [(p.pitch, p.string, p.fret, p.onset, p.duration)
              for p in placed]
    infer_techniques(placed, tempo=120.0)
    after = [(p.pitch, p.string, p.fret, p.onset, p.duration) for p in placed]
    assert before == after


def test_empty_and_singleton_lists_are_no_ops():
    assert infer_techniques([], tempo=120.0) == []
    solo = [_p(1, 5, 0.0)]
    assert infer_techniques(solo, tempo=120.0)[0].technique is None


def test_tempo_zero_does_not_crash():
    # A caller with no tempo must get the 120 BPM default, not an exception.
    placed = [_p(1, 5, 0.0), _p(1, 6, 0.25)]
    assert _eighth_at(0.0) > 0
    out = infer_techniques(placed, tempo=0.0)
    assert out[1].technique is not None


# --------------------------------------------------------------------------- #
# rendering: GP5
# --------------------------------------------------------------------------- #

def _read_back(path):
    """Read the .gp5 with pyguitarpro's own reader -- an independent check that
    what we wrote is a file the library (and so Guitar Pro) accepts.

    Returns only *attacks* (``NoteType.normal``): ``_build_beats`` tiles every
    measure to eight slots and carries a sounding set across silent slots, so a
    two-note arrangement reads back as two attacks plus several tie
    continuations of the same plucks.
    """
    song = gp.parse(path)
    notes = []
    for track in song.tracks:
        for measure in track.measures:
            for voice in measure.voices:
                for beat in voice.beats:
                    for n in beat.notes:
                        if n.type == gp.NoteType.normal:
                            notes.append(n)
    return notes


def test_gp5_round_trips_the_hammer_effect(tmp_path):
    placed = [_p(1, 5, 0.0), _p(1, 6, 0.25)]
    placed = infer_techniques(placed, tempo=120.0)
    out = str(tmp_path / "tech.gp5")
    to_gp5(placed, out, tempo=120.0)

    notes = _read_back(out)
    assert len(notes) == 2
    hammers = [n for n in notes if n.effect.hammer]
    assert len(hammers) == 1, "exactly the second note carries the hammer"
    assert hammers[0].value == 6


def test_gp5_round_trips_the_slide_effect(tmp_path):
    placed = [_p(1, 5, 0.0, duration=0.25), _p(1, 9, 0.25, duration=0.25)]
    placed = infer_techniques(placed, tempo=120.0)
    out = str(tmp_path / "slide.gp5")
    to_gp5(placed, out, tempo=120.0)

    notes = _read_back(out)
    slid = [n for n in notes if n.effect.slides]
    assert len(slid) == 1
    assert slid[0].value == 5          # the slide is marked on the source note
    assert gp.SlideType.shiftSlideTo in slid[0].effect.slides


def test_a_tie_continuation_does_not_repeat_the_technique(tmp_path):
    # The regression this pins: _build_beats carries a sounding set across
    # silent slots to tile the measure, so a hammer-on written on every
    # emission of the note printed one "H" per slot it rang through.
    placed = [_p(1, 5, 0.0), _p(1, 6, 0.25)]
    placed = infer_techniques(placed, tempo=120.0)
    out = str(tmp_path / "ties.gp5")
    to_gp5(placed, out, tempo=120.0)

    song = gp.parse(out)
    attacks = ties = 0
    for track in song.tracks:
        for measure in track.measures:
            for voice in measure.voices:
                for beat in voice.beats:
                    for n in beat.notes:
                        if n.type == gp.NoteType.normal:
                            attacks += bool(n.effect.hammer)
                        else:
                            ties += bool(n.effect.hammer)
    assert attacks == 1
    assert ties == 0


def test_gp5_without_techniques_has_no_effects(tmp_path):
    placed = [_p(1, 5, 0.0), _p(1, 6, 0.25)]
    out = str(tmp_path / "plain.gp5")
    to_gp5(placed, out, tempo=120.0)
    for n in _read_back(out):
        assert not n.effect.hammer
        assert not n.effect.slides


def test_gp5_bend_is_written_as_a_bend_effect(tmp_path):
    p = _p(1, 7, 0.0)
    p.technique = Technique(bend=2)
    out = str(tmp_path / "bend.gp5")
    to_gp5([p], out, tempo=120.0)
    notes = _read_back(out)
    assert notes[0].effect.isBend
    assert notes[0].effect.bend.value == 2


def test_gp5_harmonic_is_written_as_a_harmonic_effect(tmp_path):
    p = _p(1, 12, 0.0)
    p.technique = Technique(harmonic=True)
    out = str(tmp_path / "harm.gp5")
    to_gp5([p], out, tempo=120.0)
    assert _read_back(out)[0].effect.isHarmonic


def test_technique_is_additive_to_the_left_hand_finger(tmp_path):
    # The effect object is shared with the fingering, so a technique must not
    # wipe the finger assignment that was already there.
    placed = [_p(1, 5, 0.0), _p(1, 6, 0.25)]
    placed = infer_techniques(placed, tempo=120.0)
    out = str(tmp_path / "both.gp5")
    to_gp5(placed, out, tempo=120.0)
    for n in _read_back(out):
        assert n.effect.leftHandFinger != gp.Fingering.open


# --------------------------------------------------------------------------- #
# rendering: MusicXML
# --------------------------------------------------------------------------- #

def test_musicxml_carries_the_technique_elements():
    from musicxml_export import build_musicxml
    placed = [_p(1, 5, 0.0), _p(1, 6, 0.25)]
    placed = infer_techniques(placed, tempo=120.0)
    xml = build_musicxml(placed, tempo=120.0)
    assert "<hammer-on" in xml
    # fret/string still come first inside <technical>, in the order the
    # tablature tutorial specifies
    tech = xml.split("<technical>")[1].split("</technical>")[0]
    assert tech.index("<fret>") < tech.index("<string>")


def test_musicxml_slide_records_the_target_fret():
    from musicxml_export import build_musicxml
    placed = [_p(1, 5, 0.0, duration=0.25), _p(1, 9, 0.25, duration=0.25)]
    placed = infer_techniques(placed, tempo=120.0)
    xml = build_musicxml(placed, tempo=120.0)
    assert 'number="9"' in xml


def test_musicxml_is_unchanged_when_nothing_is_marked():
    from musicxml_export import build_musicxml
    placed = [_p(1, 5, 0.0)]
    plain = build_musicxml(placed, tempo=120.0)
    marked = build_musicxml(infer_techniques(placed, tempo=120.0),
                            tempo=120.0)
    assert plain == marked
