"""M28 — L5 woven texture (fingerstyle arrangement, not block chords).

The contract that matters is conservative on purpose: the melody and the bass
are the parts with a ground truth, so weaving may only RE-TIME or DROP harmony
notes. Everything else in the chain (pitch, melody rhythm, pluck counts) has
to survive unchanged.
"""

import os
import sys
from types import SimpleNamespace

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from arrangement import Arrangement, Role, RoleNote, weave_texture


def _rn(pitch, onset, duration=0.5, velocity=100, role=Role.HARMONY):
    return RoleNote(pitch=pitch, onset=onset, duration=duration,
                    velocity=velocity, role=role)


def _chord(label="C", root=0, quality="", start=0.0, end=4.0):
    return SimpleNamespace(label=label, root=root, quality=quality,
                           start=start, end=end, confidence=1.0)


def _analysis(chords=None, tempo=120.0):
    # weave_texture only needs tempo + chords; SimpleNamespace keeps the test
    # independent of the audio/beat machinery.
    return SimpleNamespace(tempo=tempo, chords=chords or [], beats=[], key="C major")


def _arrangement():
    # Four beats, each with melody + bass ON the beat and four chord tones
    # stacked at the same instant -- exactly the block-chord failure mode.
    melody = [_rn(72 + i, i * 0.5, 0.25, role=Role.MELODY) for i in range(4)]
    bass = [_rn(36 + i, i * 0.5, 0.5, role=Role.BASS) for i in range(4)]
    harmony = [_rn(p, i * 0.5, 1.0)
               for i in range(4) for p in (60, 64, 67, 72)]
    return Arrangement(melody=melody, bass=bass, harmony=harmony,
                       tempo=120.0, style="fingerstyle")


def _snapshot(notes):
    return [(n.pitch, n.onset, n.duration, n.velocity) for n in notes]


def test_melody_and_bass_are_never_touched():
    arr = _arrangement()
    mel, bass = _snapshot(arr.melody), _snapshot(arr.bass)
    weave_texture(arr, _analysis())
    assert _snapshot(arr.melody) == mel
    assert _snapshot(arr.bass) == bass


def test_one_chord_tone_per_beat_is_kept():
    arr = _arrangement()
    weave_texture(arr, _analysis())
    beats = {int(h.onset // 0.5) for h in arr.harmony}
    assert len(arr.harmony) == len(beats), "more than one chord tone in a beat"
    assert len(arr.harmony) == 4


def test_chord_tones_land_on_offbeat_eighth_slots():
    arr = _arrangement()
    weave_texture(arr, _analysis())
    eighth = 0.25
    slots = [int(round(h.onset / eighth)) for h in arr.harmony]
    assert slots and all(s % 2 == 1 for s in slots), slots


def test_surviving_notes_keep_their_pitch():
    arr = _arrangement()
    before = {n.pitch for n in arr.harmony}
    weave_texture(arr, _analysis())
    assert all(n.pitch in before for n in arr.harmony)


def test_durations_are_short_enough_not_to_seal_strings_or_cross_bars():
    arr = _arrangement()
    weave_texture(arr, _analysis())
    assert all(0 < h.duration <= 0.25 * 0.9 + 1e-9 for h in arr.harmony)


def test_no_note_moves_before_time_zero():
    arr = _arrangement()
    weave_texture(arr, _analysis())
    assert all(n.onset >= 0 for n in arr.melody + arr.bass + arr.harmony)


def test_chord_tones_are_preferred_over_non_chord_notes():
    arr = Arrangement(
        melody=[], bass=[],
        harmony=[_rn(61, 0.0, 0.5), _rn(64, 0.0, 0.5), _rn(66, 0.0, 0.5)])
    weave_texture(arr, _analysis([_chord("C", 0, "")]))
    # C major triad is C/E/G (60/64/67 pc); 61 and 66 are not chord tones.
    assert [h.pitch for h in arr.harmony] == [64]


def test_a_fully_occupied_grid_leaves_silence_rather_than_a_stack():
    # melody + bass already fill every eighth slot: a single chord tone per
    # beat can no longer be placed, so it must be dropped, not piled on.
    arr = Arrangement(
        melody=[_rn(72, s * 0.25, 0.2, role=Role.MELODY) for s in range(8)],
        bass=[], harmony=[_rn(60, 0.0, 0.5), _rn(64, 0.5, 0.5)])
    weave_texture(arr, _analysis())
    assert arr.harmony == []
    assert any("breathing room" in line for line in arr.judgment_log)


def test_empty_harmony_and_missing_analysis_are_no_ops():
    arr = Arrangement(melody=[], bass=[], harmony=[])
    weave_texture(arr, _analysis())
    assert arr.harmony == []
    arr2 = _arrangement()
    before = _snapshot(arr2.harmony)
    weave_texture(arr2, None)
    assert _snapshot(arr2.harmony) == before


def test_arrange_can_opt_out_of_weaving():
    """An A/B switch is essential: the flat layout must stay reachable so a
    regression in the texture can be measured rather than argued about."""
    from models import Note
    from arrange import arrange

    notes = [Note(pitch=72, onset=0.0, duration=0.25, instrument="voice"),
             Note(pitch=60, onset=0.0, duration=0.5, instrument="piano"),
             Note(pitch=64, onset=0.0, duration=0.5, instrument="piano"),
             Note(pitch=67, onset=0.0, duration=0.5, instrument="piano"),
             Note(pitch=36, onset=0.0, duration=0.5, instrument="bass")]
    an = _analysis([_chord("C", 0, "", 0.0, 2.0)])
    flat = arrange(notes, analysis=an, weave=False)
    woven = arrange(notes, analysis=an, weave=True)
    assert len(woven) <= len(flat)
    # the melody note (72) must still be there
    assert any(p.pitch == 72 for p in woven)


if __name__ == "__main__":
    import pytest
    raise SystemExit(pytest.main([__file__, "-q"]))
