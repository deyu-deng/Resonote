"""M31 — four notations from ONE arrangement.

The four outputs are *views*, not separate arrangements: a note's pitch and
rhythm must be identical in all of them. These tests pin the structural
contracts that are easy to break silently (wrong clef, wrong extension,
bar-crossing note, wrong scale degree).
"""

import os
import sys
import xml.etree.ElementTree as ET

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import scores                                                    # noqa: E402
from models import PlacedNote                                    # noqa: E402
from analysis import AnalysisResult, Chord                       # noqa: E402


def _arr():
    """12 notes spanning 2 bars, with a bass role and a chord symbol."""
    out = []
    pitches = [64, 67, 71, 60, 62, 65, 64, 67, 69, 60, 45, 43]
    for i, p in enumerate(pitches):
        out.append(PlacedNote(
            pitch=p, onset=i * 0.25, duration=1.1 if i == 0 else 0.25,
            string=(i % 6) + 1, fret=0, finger=1,
            role="bass" if p < 55 else "melody"))
    return out, AnalysisResult(
        tempo=120.0, key="C major",
        chords=[Chord(label="C", root=0, quality="", start=0.0, end=2.0)])


class TestNotationDispatch:
    def test_all_four_build(self):
        placed, an = _arr()
        for name in scores.NOTATIONS:
            out = scores.build(name, placed, tempo=120.0, analysis=an)
            assert isinstance(out, str) and len(out) > 50, name

    def test_unknown_notation_rejected(self):
        placed, _ = _arr()
        try:
            scores.build("guitar-hero", placed)
        except ValueError:
            pass
        else:
            assert False, "unknown notation must be rejected"


class TestPiano:
    def test_grand_staff_has_both_clefs(self):
        placed, an = _arr()
        root = ET.fromstring(scores.build("piano", placed, analysis=an))
        clefs = [(c.findtext("sign"), c.findtext("line"))
                 for c in root.iter("clef")]
        assert ("G", "2") in clefs, "treble clef missing"
        assert ("F", "4") in clefs, "bass clef missing"
        assert not any(c.findtext("sign") == "TAB" for c in root.iter("clef"))

    def test_no_guitar_geometry_leaks_in(self):
        placed, an = _arr()
        xml = scores.build("piano", placed, analysis=an)
        assert "<staff-tuning>" not in xml
        assert "<fret>" not in xml

    def test_pitches_preserved(self):
        placed, an = _arr()
        root = ET.fromstring(scores.build("piano", placed, analysis=an))
        written = []
        for p in root.iter("pitch"):
            step = p.findtext("step")
            octv = int(p.findtext("octave"))
            alter = int(p.findtext("alter") or 0)
            base = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}[step]
            written.append((12 * (octv + 1) + base + alter))
        for p in placed:
            assert p.pitch in written, f"pitch {p.pitch} lost in piano score"


class TestJianpu:
    def test_degree_in_c_major(self):
        assert scores._degree(60, 0) == (1, 0)   # C4 -> 1
        assert scores._degree(64, 0) == (3, 0)   # E4 -> 3
        assert scores._degree(72, 0) == (1, 1)   # C5 -> 1 with upper dot

    def test_no_bar_overflow(self):
        """A note longer than a bar must be cut, not printed with 26 dashes."""
        placed, an = _arr()
        html = scores.build("jianpu", placed, analysis=an)
        for cell in html.split('<span class="jp-digit">')[1:]:
            digit = cell.split("</span>")[0]
            assert len(digit) <= 9, f"runaway duration cell: {digit!r}"

    def test_has_key_and_tempo(self):
        placed, an = _arr()
        html = scores.build("jianpu", placed, analysis=an)
        assert "1=C" in html and "♩=120" in html


class TestChordsheet:
    def test_chord_symbol_present(self):
        placed, an = _arr()
        html = scores.build("chordsheet", placed, analysis=an)
        assert "C" in html and "cs-chord" in html

    def test_lyric_placeholder(self):
        placed, an = _arr()
        html = scores.build("chordsheet", placed, analysis=an)
        assert "cs-lyric" in html

    def test_chord_diagram_svg_present(self):
        """A chord symbol must carry a real six-string fretboard diagram."""
        placed, an = _arr()
        html = scores.build("chordsheet", placed, analysis=an)
        assert '<svg' in html and 'chord diagram' in html
        # 6 vertical strings -> at least 6 line elements for strings plus frets
        assert html.count('<line') >= 11

    def test_open_and_barré_voicings(self):
        """Open chords use fixed shapes; exotic roots get a movable barre."""
        assert scores._voicing("C") == (-1, 3, 2, 0, 1, 0)
        assert scores._voicing("Am") == (-1, 0, 2, 2, 1, 0)
        # A#maj7 is not in the open table -> computed from the A-form barre.
        v = scores._voicing("A#maj7")
        assert len(v) == 6 and v[0] == -1 and max(v) <= 12
        assert scores._parse_chord("N") is None

    def test_chord_spans_bars(self):
        """A 4-bar chord must show its diagram in every bar, not just the first."""
        placed, _ = _arr()
        an = AnalysisResult(tempo=120.0, key="C",
                            chords=[Chord("G", 7, "major", 0.0, 8.0)])
        html = scores.build("chordsheet", placed, analysis=an)
        assert html.count('cs-chord">G<') >= 2

    def test_strum_arrows_from_attacks(self):
        """Legacy fallback: attacks still produce down/up arrows."""
        items = [(0, 1, None), (1, 1, None), (4, 1, None)]
        cells = scores._strum_cells(items, 0)
        assert cells[0] == "↓" and cells[1] == "↑" and cells[4] == "↓"
        assert cells[2] == "·" and len(cells) == scores.SLOTS_PER_MEASURE

    def test_strum_fills_chord_duration_evenly(self):
        """A 2-second chord at 120bpm = 8 eighth slots = 8 strokes."""
        chords = [Chord("C", 0, "", 0.0, 2.0)]
        rows = scores._strum_rows(chords, 120.0, 0.0, 2)
        assert rows[0] == ["↓", "↑"] * 4          # full first bar
        assert rows[1] == ["↓", "↑"] * 4          # chord holds to song end

    def test_strum_downbeat_absolute_and_no_reset(self):
        """Beat 1 is always down; a mid-bar chord change does not reset U/D."""
        # chord 1 covers slots 0-2, chord 2 covers slots 3-7 of bar 1
        chords = [Chord("C", 0, "", 0.0, 0.75), Chord("G", 7, "", 0.75, 2.0)]
        rows = scores._strum_rows(chords, 120.0, 0.0, 1)
        # slot 3 is the 4th eighth (offbeat) -> up, not a fresh down
        assert rows[0][0] == "↓" and rows[0][3] == "↑" and rows[0][4] == "↓"

    def test_strum_patterns_and_fallback(self):
        """Pattern name selects the D/U template; unknown names stay safe."""
        chords = [Chord("C", 0, "", 0.0, 2.0)]
        quarter = scores._strum_rows(chords, 120.0, 0.0, 1, "quarter")[0]
        assert quarter.count("↓") == 4 and quarter.count("·") == 4
        assert scores._strum_rows(chords, 120.0, 0.0, 1, "nope")[0] == \
            scores._strum_rows(chords, 120.0, 0.0, 1, "even")[0]
        # build with no chord timeline still yields a legal sheet
        placed, _ = _arr()
        html = scores.build("chordsheet", placed, analysis=None)
        assert "cs-strum" in html


class TestFileWriters:
    def test_extensions_added(self, tmp_path):
        placed, an = _arr()
        for name, suffix in (("fingerstyle", ".musicxml"), ("piano", ".musicxml"),
                             ("jianpu", ".html"), ("chordsheet", ".html")):
            p = scores.write(name, placed, str(tmp_path / name),
                             analysis=an, title="T")
            assert p.endswith(suffix), (name, p)

    def test_fingerstyle_matches_legacy_exporter(self):
        """The delegated writer must stay byte-identical to the tested source."""
        placed, an = _arr()
        from musicxml_export import build_musicxml
        assert scores.build("fingerstyle", placed, analysis=an) == \
               build_musicxml(placed, tempo=120.0, title="Resonote", staves=2,
                              key="C major", chords=an.chords)
