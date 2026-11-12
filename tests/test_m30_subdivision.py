"""M30 — the beat-grid subdivision is a parameter, not a hard-coded constant.

Why this deserves a test: ``fingering._groups`` splits notes into simultaneous
groups by onset, so L4.5's grid resolution silently changes what the L6 Viterbi
sees. An eighth-note grid merges a rolled chord's slightly-offset notes into
one group, and the decoder then forces them to share a hand position (plus the
same-string exclusion). Measured on GuitarSet GT notes: 0.819 raw onset ->
0.707 at subdivision 2, 0.791 at subdivision 4.

The contract here is narrow and deliberately so: the shipped default is 4
(chosen by the 6-file end-to-end A/B, see pipeline.run docstring), and the
value reaches BOTH quantizers so an A/B can vary exactly one thing. The A/B
itself pins the old 2 explicitly rather than relying on this default.
"""

import os
import sys
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models import Note                                        # noqa: E402
import pipeline as P                                           # noqa: E402
from pipeline import run                                       # noqa: E402
from quantize import quantize_notes, quantize_placed            # noqa: E402
from fingering import _groups                                  # noqa: E402


def _run(subdivision=None):
    """Run the demo pipeline and report the subdivision each quantizer saw."""
    kw = dict(demo=True, emit_wav=False, emit_midi=False)
    if subdivision is not None:
        kw["subdivision"] = subdivision
    with patch.object(P, "quantize_notes", wraps=quantize_notes) as qn, \
            patch.object(P, "quantize_placed", wraps=quantize_placed) as qp:
        run(**kw)
    return (qn.call_args.kwargs["subdivision"],
            qp.call_args.kwargs["subdivision"])


def _note(pitch, onset):
    return Note(pitch=pitch, onset=onset, duration=0.2,
                velocity=80, instrument="", track_id=0)


class TestSubdivisionContract:
    def test_default_is_four(self):
        # The A/B winner. If this drifts back to 2 the shipped tabs silently
        # lose ~10 points of note F1 and ~18 ms of onset accuracy.
        assert _run() == (4, 4)

    def test_forwarded_to_both_quantizers(self):
        assert _run(4) == (4, 4)
        assert _run(8) == (8, 8)

    def test_finer_grid_keeps_a_rolled_chord_apart(self):
        # 100 ms apart at 120 BPM. Eighth grid (250 ms): both snap to 0.0 and
        # become ONE simultaneous group. Sixteenth grid (125 ms): 0.0 / 0.125,
        # two groups. This is the mechanism behind the GT score difference.
        an = SimpleNamespace(tempo=120.0, beats=[0.0])
        notes = [_note(60, 0.0), _note(64, 0.10)]
        q2 = quantize_notes(notes, an, subdivision=2)
        q4 = quantize_notes(notes, an, subdivision=4)
        assert len(_groups(q2)) == 1
        assert len(_groups(q4)) == 2
        assert [n.onset for n in q4] == [0.0, 0.125]
