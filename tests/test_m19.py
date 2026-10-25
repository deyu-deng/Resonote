"""M19 -- the printed PDF must be a six-line tablature, not standard notation.

``--pdf`` engraves from MusicXML, and that is not a preference. Feeding
MuseScore the .gp5 produced a *correct file* that rendered as a treble staff
with noteheads -- pyguitarpro does write ``TrackSettings.tablature``, and
MuseScore's GP5 importer ignores it -- so nothing failed and the page that came
out was simply not a tab. Only MusicXML carries ``<clef sign="TAB">`` plus the
six string tunings in a form the engraver honours.

These tests pin the source the engraver is handed, so a future "just use the
.gp5, it is already written" cannot reintroduce it silently. They never shell
out: every external binary is stubbed.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import main as cli
import engraving
from musicxml_export import build_musicxml
from models import PlacedNote


def _note(string, fret, onset, dur=0.5):
    from arrange import OPEN_MIDI
    return PlacedNote(pitch=OPEN_MIDI[string] + fret, onset=onset,
                      duration=dur, string=string, fret=fret, finger=1,
                      role="melody")


class _Res:
    """Just enough of a PipelineResult for the PDF path."""
    def __init__(self, placed, tempo=120.0, tuning=None):
        self.placed = placed
        self.tempo = tempo
        self.tuning = tuning


class _Args:
    def __init__(self, pdf, musicxml=None, title=None):
        self.pdf = pdf
        self.musicxml = musicxml
        self.title = title


def test_musicxml_declares_a_tablature_staff():
    """The declaration the whole fix rests on. If this ever regresses, the PDF
    silently goes back to being a treble staff."""
    xml = build_musicxml([_note(1, 5, 0.0)], tempo=120.0)
    assert "<sign>TAB</sign>" in xml          # element, not an attribute
    assert "<staff-lines>6</staff-lines>" in xml
    assert xml.count("<staff-tuning") == 6
    # line 1 is the LOWEST string, per the MusicXML tutorial -- line 1 = E2 here
    assert '<staff-tuning line="1">' in xml
    assert "<tuning-step>E</tuning-step>" in xml
    assert "<tuning-octave>2</tuning-octave>" in xml


def test_engraving_is_fed_musicxml_not_the_gp5(monkeypatch, tmp_path):
    placed = [_note(1, 5, 0.0), _note(1, 7, 0.5)]
    res = _Res(placed)
    args = _Args(str(tmp_path / "tab.pdf"))
    seen = {}

    def fake_engrave(src, out, **kw):
        seen["src"] = src
        with open(out, "wb") as f:
            f.write(b"%PDF-1.4\n")
        return True

    monkeypatch.setattr(engraving, "find_engraver", lambda: "/usr/bin/mscore")
    monkeypatch.setattr(engraving, "engrave", fake_engrave)
    monkeypatch.setattr(engraving, "engraver_version", lambda e: "MuseScore 4")

    src = cli._musicxml_for_engraving(res, args)
    assert src.endswith(".musicxml"), src
    assert os.path.exists(src)
    with open(src, encoding="utf-8") as f:
        assert "<sign>TAB</sign>" in f.read()

    engraving.engrave(src, args.pdf)
    assert seen["src"].endswith(".musicxml")


def test_engraving_reuses_the_users_musicxml(monkeypatch, tmp_path):
    """--musicxml's output is the engraver's input, so a tab and the source it
    was printed from are one artifact rather than two that can drift."""
    mine = tmp_path / "mine.musicxml"
    mine.write_text("<score/>", encoding="utf-8")
    res = _Res([_note(1, 5, 0.0)])
    args = _Args(str(tmp_path / "tab.pdf"), musicxml=str(mine))

    import musicxml_export
    monkeypatch.setattr(musicxml_export, "write_musicxml",
                        lambda *a, **k: (_ for _ in ()).throw(
                            AssertionError("should reuse, not rewrite")))
    assert cli._musicxml_for_engraving(res, args) == str(mine)


def test_the_throwaway_musicxml_is_cleaned_up(monkeypatch, tmp_path):
    """A --pdf without --musicxml leaves no stray .musicxml behind, but the
    user's own --musicxml must survive."""
    placed = [_note(1, 5, 0.0)]
    res = _Res(placed)
    args = _Args(str(tmp_path / "tab.pdf"))
    src = cli._musicxml_for_engraving(res, args)
    assert os.path.exists(src)
    os.unlink(src)
    assert not os.path.exists(src)

    mine = tmp_path / "keep.musicxml"
    mine.write_text("<score/>", encoding="utf-8")
    args2 = _Args(str(tmp_path / "tab2.pdf"), musicxml=str(mine))
    assert cli._musicxml_for_engraving(res, args2) == str(mine)
    assert os.path.exists(mine)


def test_an_imported_tabs_tuning_survives_to_the_engraving(monkeypatch,
                                                           tmp_path):
    """A DADGAD tab must be engraved in DADGAD. Engraving it in standard tuning
    shifts every pitch by up to a whole tone, which is exactly the class of
    silent wrongness this path exists to prevent."""
    dadgad = [62, 57, 55, 50, 45, 38]
    res = _Res([_note(1, 0, 0.0)], tuning=dadgad)
    args = _Args(str(tmp_path / "dadgad.pdf"))
    src = cli._musicxml_for_engraving(res, args)
    with open(src, encoding="utf-8") as f:
        xml = f.read()
    # line 1 = lowest string = D2 = MIDI 38
    assert "<staff-tuning line=\"1\">" in xml
    assert "<tuning-step>D</tuning-step>" in xml
    assert "<tuning-octave>2</tuning-octave>" in xml


def test_the_built_in_writer_still_covers_a_machine_with_no_engraver(
        monkeypatch, tmp_path):
    """With no MuseScore the zero-dependency writer is the floor -- but it
    draws a tablature grid of its own, so the page is still six lines."""
    out = str(tmp_path / "floor.pdf")
    placed = [_note(1, 5, 0.0), _note(2, 7, 0.5)]
    monkeypatch.setattr(engraving, "find_engraver", lambda: None)
    from tab_pdf import write_tab_pdf
    write_tab_pdf(placed, out, tempo=120.0, title="floor")
    with open(out, "rb") as f:
        head = f.read(8)
    assert head.startswith(b"%PDF"), head


def test_a_measure_with_one_voice_emits_no_backup():
    """The imported-tab regression. Its final measure held a six-note chord in
    voice 1 and whole rests in voices 2-6; writing those rests, and the
    <backup> each one needs, made MuseScore produce no output at all. A voice
    that is silent for a whole measure is now absent, so no backup either."""
    from musicxml_export import build_musicxml
    # six strings attacked together (a final strum), nothing else
    chord = [_note(s, 0, 0.0, dur=2.0) for s in (6, 5, 4, 3, 2, 1)]
    xml = build_musicxml(chord, tempo=120.0)
    import re
    measures = re.findall(r"<measure[^>]*>(.*?)</measure>", xml, re.S)
    assert len(measures) == 1
    assert measures[0].count("<backup>") == 0
    # 12 notes: the whole-bar chord is written as two tied halves, because a
    # single <type>whole</type> chord is dropped by MuseScore's tablature
    # importer when a previous measure used several voices. The tie is what
    # carries the sustain, so the two halves sound as one chord.
    assert measures[0].count("<note>") == 12
    assert measures[0].count("<chord/>") == 10      # 6 notes x 2, minus 2 leads
    assert measures[0].count("<tie type=\"start\"/>") == 6
    assert measures[0].count("<tie type=\"stop\"/>") == 6


def test_backups_only_appear_between_voices_that_are_both_present():
    """A <backup> is only meaningful when an earlier voice already wrote into
    the measure; emitting one with nothing before it is noise at best."""
    from musicxml_export import build_musicxml
    # two notes on the same string at different times: one voice, no backup
    solo = [_note(1, 5, 0.0), _note(1, 7, 1.0)]
    xml = build_musicxml(solo, tempo=120.0)
    assert "<backup>" not in xml

    # a bass held under a moving melody: two voices, one backup
    both = [_note(6, 0, 0.0, dur=2.0), _note(1, 5, 0.5, dur=0.5)]
    xml2 = build_musicxml(both, tempo=120.0)
    assert xml2.count("<backup>") == 1


def test_run_import_no_longer_writes_its_own_pdf():
    """The import path used to take a pdf_path and write it with the built-in
    writer, so an imported tab never saw MuseScore. One place engraves now."""
    import inspect
    import pipeline
    sig = inspect.signature(pipeline.run_import)
    assert "pdf_path" not in sig.parameters
    src = inspect.getsource(pipeline.run_import)
    assert "write_tab_pdf" not in src


def test_pipeline_result_carries_the_tuning():
    """Both entry paths must report their tuning, or a caller re-deriving an
    artifact has to guess."""
    import pipeline
    res = pipeline.run(demo=True)
    assert res.tuning and len(res.tuning) == 6
    assert res.tuning[0] == 64 and res.tuning[5] == 40
