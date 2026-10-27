"""M24 — the transcription cache.

L3 is the expensive stage (2.35x realtime on CPU); style, instruction, density
and export format all sit downstream of it. The cache is what makes "try a
different arrangement" a keystroke instead of a coffee break.

The contract that matters is the *refusal*: a cache that is quietly wrong is
worse than no cache at all, because the user gets a tab of a different song (or
of the same song through a different backend) and no way to tell. Every
mismatch must return None so the caller transcribes again.
"""

import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models import Note
from pipeline import (NOTES_CACHE_VERSION, load_notes_cache, save_notes_cache)


@pytest.fixture
def audio(tmp_path):
    p = tmp_path / "song.wav"
    p.write_bytes(b"not really audio, but it has a size and an mtime")
    return str(p)


def _notes():
    return [Note(pitch=64, onset=0.0, duration=0.5, velocity=100,
                 instrument="voice"),
            Note(pitch=48, onset=0.5, duration=1.0, velocity=90,
                 instrument="electric_bass")]


def test_round_trip_keeps_every_field_including_the_instrument( audio, tmp_path):
    cache = str(tmp_path / "n.json")
    save_notes_cache(cache, _notes(), audio, amt="muscriptor")
    back = load_notes_cache(cache, audio, amt="muscriptor")
    assert back is not None and len(back) == 2
    assert [(n.pitch, n.onset, n.duration, n.velocity, n.instrument)
            for n in back] == [(64, 0.0, 0.5, 100, "voice"),
                               (48, 0.5, 1.0, 90, "electric_bass")]


def test_a_cache_for_another_file_is_refused(audio, tmp_path):
    cache = str(tmp_path / "n.json")
    save_notes_cache(cache, _notes(), audio, amt="muscriptor")
    other = str(tmp_path / "different.wav")
    open(other, "wb").write(b"x")
    assert load_notes_cache(cache, other, amt="muscriptor") is None


def test_a_cache_older_than_the_audio_is_refused(audio, tmp_path):
    cache = str(tmp_path / "n.json")
    save_notes_cache(cache, _notes(), audio, amt="muscriptor")
    # touch the audio so it is newer than the cache
    st = os.stat(audio)
    os.utime(audio, (st.st_atime, st.st_mtime + 60))
    assert load_notes_cache(cache, audio, amt="muscriptor") is None


def test_a_cache_from_another_backend_is_refused(audio, tmp_path):
    cache = str(tmp_path / "n.json")
    save_notes_cache(cache, _notes(), audio, amt="basic-pitch")
    assert load_notes_cache(cache, audio, amt="muscriptor") is None
    # ...but asking for "auto" is not a claim about which backend ran
    assert load_notes_cache(cache, audio, amt="auto") is not None


def test_a_corrupt_cache_costs_a_warning_not_a_crash(tmp_path, audio):
    cache = str(tmp_path / "n.json")
    open(cache, "w").write("{ this is not json")
    assert load_notes_cache(cache, audio, amt="auto") is None


def test_a_cache_from_an_older_version_is_refused(audio, tmp_path):
    cache = str(tmp_path / "n.json")
    save_notes_cache(cache, _notes(), audio, amt="auto")
    text = open(cache, encoding="utf-8").read()
    open(cache, "w", encoding="utf-8").write(
        text.replace(f'"version": {NOTES_CACHE_VERSION}', '"version": 0'))
    assert load_notes_cache(cache, audio, amt="auto") is None


def test_a_missing_cache_is_not_an_error(tmp_path, audio):
    assert load_notes_cache(str(tmp_path / "nope.json"), audio, amt="auto") is None
