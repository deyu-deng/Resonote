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
    """Descending is a pull-off, and the page says so.

    GP5 stores one flag for both, but MusicXML has separate elements and the
    players read H and P differently, so the direction is recorded where it is
    known (here) instead of being flattened at the writer.
    """
    placed = [_p(1, 6, 0.0), _p(1, 5, 0.25)]
    out = infer_techniques(placed, tempo=120.0)
    assert out[1].technique is not None and out[1].technique.pull_off
    assert not out[1].technique.hammer


def test_slide_two_to_five_frets_records_target_fret():
    placed = [_p(1, 5, 0.0, duration=0.25), _p(1, 9, 0.25, duration=0.25)]
    out = infer_techniques(placed, tempo=120.0)
    assert out[0].technique is not None and out[0].technique.slide == 9


def test_a_two_fret_step_is_a_change_of_finger_not_a_slide():
    """On a transcribed melody a two-fret step on one string is ordinary
    fingering. Marking those turned 162 of 1992 notes in the real run into
    slides -- one symbol every twelfth note, which a player learns to ignore."""
    placed = [_p(1, 7, 0.0, duration=0.25), _p(1, 9, 0.25, duration=0.25)]
    out = infer_techniques(placed, tempo=120.0)
    assert out[0].technique is None and out[1].technique is None


def test_a_legato_that_starts_a_beat_later_is_a_separate_pluck():
    """The string has to keep sounding. An eighth of silence between the two
    notes is a second pluck with the hand already back in place."""
    placed = [_p(1, 5, 0.0, duration=0.25), _p(1, 9, 0.5, duration=0.25)]
    out = infer_techniques(placed, tempo=120.0)
    assert out[0].technique is None and out[1].technique is None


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


def test_open_string_to_a_fretted_note_is_a_hammer_on():
    """The string is already ringing from the open note; only the left hand
    moves. Open G -> A on the third string is a hammer-on, and open E -> F on
    the first is the most common legato figure in fingerstyle -- requiring both
    ends to be fretted (as this rule used to) threw them all away."""
    placed = [_p(2, 0, 0.0), _p(2, 1, 0.25)]
    out = infer_techniques(placed, tempo=120.0)
    assert out[1].technique is not None and out[1].technique.hammer


def test_a_slide_never_ends_on_an_open_string():
    """You cannot arrive at an open string by sliding: there is no finger to
    stop the string with at the far end. The wider step is a position jump."""
    placed = [_p(1, 5, 0.0, duration=0.25), _p(1, 0, 0.25, duration=0.25)]
    out = infer_techniques(placed, tempo=120.0)
    assert not _has(out, slide=0) and out[0].technique is None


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


def test_musicxml_pairs_a_legato_with_a_slur_for_the_engraver():
    """MuseScore has no hammer-on glyph; its manual says these *are* slurs.

    So the element that puts the curved line on the printed page is a
    ``<slur>`` pair, not ``<hammer-on>`` -- which is why the first version
    rendered a tab with no technique symbols at all while the .gp5 was right.
    Both are written: the specific one for readers that understand it, the
    slur for the engraver.
    """
    import re
    from musicxml_export import build_musicxml
    placed = [_p(1, 5, 0.0), _p(1, 6, 0.25)]
    xml = build_musicxml(infer_techniques(placed, tempo=120.0), tempo=120.0)
    notes = re.findall(r"<note>.*?</note>", xml, re.S)
    assert '<slur type="start"' in notes[0]
    assert '<slur type="stop"' in notes[1]
    # the semantic element is still there, inside <technical>
    assert '<hammer-on type="start"' in notes[0]


def test_musicxml_pairs_a_slide_with_a_glissando():
    """Same split: ``<slide>`` is the guitar-specific element, ``<glissando>``
    is what MuseScore actually draws."""
    import re
    from musicxml_export import build_musicxml
    placed = [_p(1, 5, 0.0, duration=0.25), _p(1, 9, 0.25, duration=0.25)]
    xml = build_musicxml(infer_techniques(placed, tempo=120.0), tempo=120.0)
    notes = re.findall(r"<note>.*?</note>", xml, re.S)
    assert '<glissando type="start"' in notes[0]
    assert '<glissando type="stop"' in notes[1]
    assert 'number="9"' in notes[0]


def test_overlapping_legato_pairs_get_different_slur_numbers():
    """Two slurs open at once must not share a number, or a reader closes the
    wrong one. Two strings hammering inside the same beat is rare but real."""
    import re
    from musicxml_export import build_musicxml
    placed = [
        _p(1, 5, 0.0, duration=0.5), _p(1, 6, 0.5),   # hammer on string 1
        _p(3, 4, 0.0, duration=0.5), _p(3, 5, 0.5),   # hammer on string 3
    ]
    xml = build_musicxml(infer_techniques(placed, tempo=120.0), tempo=120.0)
    starts = re.findall(r'<slur type="start" number="(\d+)"', xml)
    assert len(starts) == 2
    assert len(set(starts)) == 2, f"slurs share a number: {starts}"


def test_musicxml_brackets_a_legato_with_start_and_stop():
    """A lone ``type="start"`` is drawn by nothing.

    GP5 stores a hammer-on as one flag on the second note, and that is how
    ``technique.py`` records it -- but MusicXML brackets the *pair*: start on
    the note the finger leaves, stop on the one it arrives at. Written the GP5
    way, MuseScore produced a tab with no technique symbols at all, silently,
    while the .gp5 of the same arrangement was correct.
    """
    import re
    from musicxml_export import build_musicxml
    placed = [_p(1, 5, 0.0), _p(1, 6, 0.25)]
    xml = build_musicxml(infer_techniques(placed, tempo=120.0), tempo=120.0)
    notes = re.findall(r"<note>.*?</note>", xml, re.S)
    assert '<hammer-on type="start"' in notes[0]
    assert '<hammer-on type="stop"' in notes[1]


def test_musicxml_slide_lives_outside_technical():
    """The spec puts <slide> directly under <notations>, beside <slur> and
    <tied>. Inside <technical> it is invalid, and readers ignore it."""
    import re
    from musicxml_export import build_musicxml
    placed = [_p(1, 5, 0.0, duration=0.25), _p(1, 9, 0.25, duration=0.25)]
    xml = build_musicxml(infer_techniques(placed, tempo=120.0), tempo=120.0)
    assert "<slide" in xml and 'number="9"' in xml
    for block in re.findall(r"<technical>(.*?)</technical>", xml, re.S):
        assert "<slide" not in block


def test_musicxml_is_unchanged_when_nothing_is_marked():
    from musicxml_export import build_musicxml
    placed = [_p(1, 5, 0.0)]
    plain = build_musicxml(placed, tempo=120.0)
    marked = build_musicxml(infer_techniques(placed, tempo=120.0),
                            tempo=120.0)
    assert plain == marked


def test_musicxml_says_pull_off_when_the_hand_moves_down():
    """MusicXML has separate elements for the two directions, and a player
    reads H and P differently -- so the direction recorded at inference time
    must survive into the file instead of every legato becoming a hammer-on."""
    from musicxml_export import build_musicxml
    placed = [_p(1, 6, 0.0), _p(1, 5, 0.25)]
    xml = build_musicxml(infer_techniques(placed, tempo=120.0), tempo=120.0)
    assert "<pull-off" in xml
    assert "<hammer-on" not in xml


# --------------------------------------------------------------------------- #
# rendering: fingerings -- what makes the tab a *fingerstyle* tab
# --------------------------------------------------------------------------- #

def _fingered():
    """A thumbed bass note and an annular melody note, as L6 places them."""
    bass = _p(6, 3, 0.0, duration=0.5, role="bass")
    bass.pluck, bass.finger = "p", 3
    # one two-beat block apart: the printed score marks the picking hand at
    # each new block, so both fingers survive sparsification
    tune = _p(1, 5, 1.0, duration=0.5)
    tune.pluck, tune.finger = "a", 1
    return [bass, tune]


def test_gp5_writes_both_hands_fingering(tmp_path):
    """p/i/m/a on the right hand and 1-4 on the left.

    This is the difference between "here are the notes" and a fingerstyle tab:
    the player is told which finger takes which string. Both come from the
    decode (the string decides the right hand, the hand position the left), so
    nothing here is guessed -- it was simply never written to the file.
    """
    out = str(tmp_path / "fing.gp5")
    to_gp5(_fingered(), out, tempo=120.0)
    notes = _read_back(out)
    assert [n.effect.rightHandFinger for n in notes] == [
        gp.Fingering.thumb, gp.Fingering.annular]
    assert [n.effect.leftHandFinger for n in notes] == [
        gp.Fingering.annular, gp.Fingering.index]


def test_musicxml_writes_both_hands_fingering():
    """Right-hand p/i/m/a is MusicXML <pluck>. It used to be written as
    <right-hand>, which is not an element of <technical> at all: every reader
    ignored it, so the printed tab carried no right-hand fingering.

    Left-hand 1-4 is opt-in: printed fingerstyle charts leave it off (the fret
    numbers already say where the hand goes), while the GP5 keeps every note's
    fingering as a switchable display setting.
    """
    from musicxml_export import build_musicxml
    xml = build_musicxml(_fingered(), tempo=120.0)
    assert "<pluck>p</pluck>" in xml
    assert "<pluck>a</pluck>" in xml
    assert "<fingering>" not in xml            # off by default
    opted_in = build_musicxml(_fingered(), tempo=120.0, print_fingering=True)
    assert "<fingering>3</fingering>" in opted_in
    assert "<fingering>1</fingering>" in opted_in


def test_a_note_with_no_fingering_prints_no_fingering():
    """An unset finger must not become a "0" on the page."""
    from musicxml_export import build_musicxml
    bare = _p(2, 3, 0.0)
    bare.finger, bare.pluck = 0, ""
    xml = build_musicxml([bare], tempo=120.0)
    assert "<fingering>" not in xml and "<pluck>" not in xml
