"""M26 — bridging the bass line when the AMT only heard it in part of a song.

``assign_roles`` derives accompaniment only for a bare melody. On a real
recording, any real bass stem suppresses *all* derivation, which leaves the
chord segments where nothing was heard with no low note at all. This module
checks that ``fill_bass_gaps`` fills exactly those gaps, on the beat grid, and
never doubles a segment that already has a real bass note.
"""
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from analysis import AnalysisResult, Chord
from arrangement import (Arrangement, Role, RoleNote, assign_roles,
                         fill_bass_gaps)
from models import Note


def _analysis() -> AnalysisResult:
    # 4 segments of 2s each at 120 BPM (0.5s per beat), two bars per segment.
    chords = [Chord("C", 0, "", 0.0, 2.0, 1.0),
              Chord("G", 7, "", 2.0, 4.0, 1.0),
              Chord("F", 5, "", 4.0, 6.0, 1.0),
              Chord("C", 0, "", 6.0, 8.0, 1.0)]
    beats = [i * 0.5 for i in range(17)]
    return AnalysisResult(chords=chords, beats=beats, tempo=120.0,
                          key="C major", backend="note-based")


def _arr_with_real_bass(onset: float) -> Arrangement:
    a = Arrangement(style="fingerstyle", tempo=120.0)
    a.melody = [RoleNote(pitch=64, onset=0.0, duration=0.4, velocity=100,
                         role=Role.MELODY, source="voice")]
    a.bass = [RoleNote(pitch=40, onset=onset, duration=0.4, velocity=100,
                       role=Role.BASS, source="bass")]
    a.harmony = []
    a.analysis = _analysis()
    return a


class TestBassGapFill(unittest.TestCase):
    def test_fills_only_empty_segments(self):
        # real bass only inside the last segment (6.0-8.0)
        a = _arr_with_real_bass(6.25)
        out = fill_bass_gaps(a, _analysis())
        derived = [b for b in out.bass if str(b.source).startswith("derived:")]
        self.assertEqual(len(out.bass), 1 + len(derived))
        self.assertGreater(len(derived), 0, "empty segments should be filled")
        # none of the added notes may land in the segment that already has one
        for b in derived:
            self.assertLess(b.onset, 6.0, f"doubled a covered segment: {b}")

    def test_added_notes_sit_on_the_beat_grid_and_are_playable(self):
        a = _arr_with_real_bass(7.5)
        out = fill_bass_gaps(a, _analysis())
        derived = [b for b in out.bass if str(b.source).startswith("derived:")]
        beats = _analysis().beats
        for b in derived:
            self.assertTrue(any(abs(b.onset - t) < 1e-6 for t in beats),
                            f"bass off the beat grid: {b.onset}")
            self.assertGreaterEqual(b.pitch, 40, "below the low E string")
            self.assertLessEqual(b.pitch, 55, "not a bass register pitch")
            self.assertEqual(b.role, Role.BASS)
            self.assertLess(b.duration, 1.0, "a long bass would block its string")

    def test_bare_melody_derivation_is_left_alone(self):
        # Every bass note here is derived by assign_roles; no real stem exists.
        notes = [Note(pitch=60, onset=i * 0.5, duration=0.4)
                 for i in range(8)]
        a = assign_roles(notes, _analysis())
        a.style = "fingerstyle"
        before = list(a.bass)
        out = fill_bass_gaps(a, _analysis())
        self.assertEqual(out.bass, before,
                         "must not double a fully derived bass line")

    def test_no_analysis_is_a_noop(self):
        a = _arr_with_real_bass(7.5)
        before = list(a.bass)
        out = fill_bass_gaps(a, None)
        self.assertEqual(out.bass, before)

    def test_n_chord_segment_is_skipped(self):
        an = _analysis()
        an.chords[0] = Chord("N", -1, "", 0.0, 2.0, 1.0)
        a = _arr_with_real_bass(7.5)
        out = fill_bass_gaps(a, an)
        derived = [b for b in out.bass if str(b.source).startswith("derived:")]
        self.assertTrue(all(b.onset >= 2.0 for b in derived),
                        "the no-chord segment must stay empty")

    def test_real_bass_anywhere_in_segment_suppresses_fill(self):
        # one real note at 0.9s covers the whole first segment (0-2s)
        a = _arr_with_real_bass(0.9)
        out = fill_bass_gaps(a, _analysis())
        derived = [b for b in out.bass if str(b.source).startswith("derived:")]
        self.assertTrue(all(b.onset >= 2.0 for b in derived),
                        "a covered segment must not be doubled")

    def test_does_not_exceed_the_pluck_cap(self):
        a = _arr_with_real_bass(7.5)
        a.melody = [RoleNote(pitch=64, onset=t, duration=0.4, velocity=100,
                             role=Role.MELODY, source="voice")
                    for t in (0.0, 0.5, 1.0, 1.5)]
        out = fill_bass_gaps(a, _analysis())
        for t in (0.0, 0.5, 1.0, 1.5):
            n = sum(1 for x in out.melody + out.bass + out.harmony
                    if abs(x.onset - t) <= 0.05)
            self.assertLessEqual(n, 4, f"too many plucks at {t}s")


if __name__ == "__main__":
    unittest.main(verbosity=2)
