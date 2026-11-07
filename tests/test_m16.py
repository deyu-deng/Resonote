"""M16 -- handing print work to a real engraver.

The built-in PDF writer draws lines and digits; MuseScore does spacing,
beaming and page breaks. These tests pin the integration, and in particular
the fact that MuseScore's exit code cannot be trusted: it tears down through a
crash reporter that prints an error even when every file was written, so
success is defined by the artifact appearing.

They must pass on a machine with no notation software installed, so nothing
here shells out for real.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import engraving
from engraving import engrave, find_engraver
import midi_export
from midi_export import render_preview
from models import PlacedNote


def test_find_engraver_returns_nothing_or_a_real_path():
    exe = find_engraver()
    assert exe is None or os.path.exists(exe), exe


def test_engrave_is_falsey_without_an_engraver(monkeypatch, tmp_path):
    monkeypatch.setattr(engraving, "find_engraver", lambda: None)
    assert engrave(str(tmp_path / "in.gp5"), str(tmp_path / "out.pdf")) is False


def test_success_is_judged_by_the_artifact_not_the_exit_code(monkeypatch, tmp_path):
    out = str(tmp_path / "score.pdf")

    def fake_run(cmd, **kw):
        # MuseScore 4.7.5 writes the file and then dies noisily on teardown
        open(out, "wb").write(b"%PDF-1.4 fake")
        return type("R", (), {"returncode": 1, "stdout": "", "stderr":
                              "libc++abi: mutex lock failed"})()

    monkeypatch.setattr(engraving, "find_engraver", lambda: "/usr/bin/mscore")
    monkeypatch.setattr(engraving.subprocess, "run", fake_run)
    assert engrave(str(tmp_path / "in.gp5"), out) is True


def test_a_missing_artifact_is_a_failure_even_if_the_exit_code_is_zero(
        monkeypatch, tmp_path):
    monkeypatch.setattr(engraving, "find_engraver", lambda: "/usr/bin/mscore")
    monkeypatch.setattr(
        engraving.subprocess, "run",
        lambda *a, **kw: type("R", (), {"returncode": 0})())
    assert engrave("in.gp5", str(tmp_path / "never-written.pdf")) is False


def test_empty_output_does_not_count(monkeypatch, tmp_path):
    out = str(tmp_path / "empty.pdf")
    monkeypatch.setattr(engraving, "find_engraver", lambda: "/usr/bin/mscore")
    monkeypatch.setattr(engraving.subprocess, "run",
                        lambda *a, **kw: (open(out, "wb").close(),
                                          type("R", (), {"returncode": 0})())[1])
    assert engrave("in.gp5", out) is False


def test_no_soundfont_flag_is_not_passed(monkeypatch):
    """`-s` is documented in the MuseScore handbook but this build rejects it
    and exits without producing anything, so passing it is a silent failure."""
    seen = {}

    def fake_run(cmd, **kw):
        seen["cmd"] = cmd
        return type("R", (), {"returncode": 1})()

    monkeypatch.setattr(engraving, "find_engraver", lambda: "/usr/bin/mscore")
    monkeypatch.setattr(engraving.subprocess, "run", fake_run)
    engrave("in.gp5", "out.pdf")
    assert "-s" not in seen["cmd"]
    assert "-F" in seen["cmd"], "factory settings keep a first run from prompting"


def test_a_timeout_is_not_a_crash(monkeypatch, tmp_path):
    import subprocess as sp
    monkeypatch.setattr(engraving, "find_engraver", lambda: "/usr/bin/mscore")

    def raise_timeout(*a, **kw):
        raise sp.TimeoutExpired(cmd="mscore", timeout=1)

    monkeypatch.setattr(engraving.subprocess, "run", raise_timeout)
    assert engrave("in.gp5", str(tmp_path / "nope.pdf")) is False


def test_resonote_mscore_points_at_a_machine_local_install(monkeypatch, tmp_path):
    """Each dev machine keeps MuseScore somewhere of its own; the env var is
    the one candidate that does not need a code change."""
    exe = tmp_path / "mscore"
    exe.write_bytes(b"")
    monkeypatch.setenv("RESONOTE_MSCORE", str(exe))
    assert engraving.find_engraver() == str(exe)

    monkeypatch.setenv("RESONOTE_MSCORE", str(tmp_path / "absent"))
    assert engraving.find_engraver() != str(tmp_path / "absent")


def test_preview_prefers_a_real_sampler_over_the_built_in_synth(monkeypatch,
                                                                tmp_path):
    """Karplus-Strong is a plucked-string model, not a guitar. When a real
    SoundFont renderer is present we must use it and say which one we used.

    The engraver is pinned absent here: it outranks FluidSynth (see
    ``test_preview_prefers_the_engraver_over_fluidsynth``), so without that
    this test would be asserting about whichever tool happens to be installed.
    """
    out = str(tmp_path / "p.wav")
    monkeypatch.setattr(midi_export, "find_engraver", lambda: None)
    monkeypatch.setattr(midi_export, "find_fluidsynth", lambda: "/usr/bin/fluidsynth")
    monkeypatch.setattr(midi_export, "find_soundfont", lambda: "/usr/share/x.sf3")
    called = {}

    def fake_run(cmd, **kw):
        called["cmd"] = cmd
        # > the 44-byte header render_preview requires of a real WAV
        open(out, "wb").write(b"RIFF....WAVEfmt " + b"\0" * 64)
        return type("R", (), {"returncode": 0})()

    monkeypatch.setattr(midi_export.subprocess, "run", fake_run)
    backend = render_preview(
        [PlacedNote(pitch=64, onset=0.0, duration=0.5, string=1, fret=0,
                    finger=0)], out, tempo=111.1)
    assert backend.startswith("fluidsynth"), backend
    assert "-g" in called["cmd"], "FluidSynth defaults to master gain 0.1"
    assert called["cmd"][called["cmd"].index("-g") + 1] == "1.0"


def test_preview_prefers_the_engraver_over_fluidsynth(monkeypatch, tmp_path):
    """One engraver covers both the PDF and the audio, so it wins when present.

    A machine that can print a score can also play one -- there is no reason to
    install a second tool for the preview, and no reason for the audio path to
    diverge from the print path.
    """
    out = str(tmp_path / "p.wav")
    monkeypatch.setattr(midi_export, "find_engraver",
                        lambda: "/usr/bin/mscore")
    monkeypatch.setattr(midi_export, "find_fluidsynth", lambda: "/usr/bin/fluidsynth")
    monkeypatch.setattr(midi_export, "find_soundfont", lambda: "/usr/share/x.sf3")
    used = {}

    def fake_run(cmd, **kw):
        used["cmd"] = cmd
        # the output path follows "-o", and for the engraver that is the
        # *raw* render inside the temp dir, not the caller's out_path
        out_idx = cmd.index("-o") + 1
        open(cmd[out_idx], "wb").write(b"RIFF....WAVEfmt " + b"\0" * 64)
        return type("R", (), {"returncode": 0})()

    monkeypatch.setattr(midi_export.subprocess, "run", fake_run)
    # the raw render has to survive normalisation, so stub that too
    monkeypatch.setattr(midi_export, "_normalise_wav",
                        lambda src, dst: open(dst, "wb").write(
                            open(src, "rb").read()))
    backend = render_preview(
        [PlacedNote(pitch=64, onset=0.0, duration=0.5, string=1, fret=0,
                    finger=0)], out, tempo=111.1)
    assert backend.startswith("musescore"), backend
    assert "fluidsynth" not in used.get("cmd", [""])[0]


def test_preview_falls_back_to_the_built_in_synth_with_nothing_installed(
        monkeypatch, tmp_path):
    monkeypatch.setattr(midi_export, "find_engraver", lambda: None)
    monkeypatch.setattr(midi_export, "find_fluidsynth", lambda: None)
    monkeypatch.setattr(midi_export, "find_soundfont", lambda: None)
    out = str(tmp_path / "p.wav")
    backend = render_preview(
        [PlacedNote(pitch=64, onset=0.0, duration=0.5, string=1, fret=0,
                    finger=0)], out)
    assert backend == "karplus-strong (built-in)"
    assert os.path.getsize(out) > 1000


def test_a_broken_renderer_never_costs_the_preview(monkeypatch, tmp_path):
    """Every renderer can fail for a hundred reasons (bad bank, no audio
    device, a missing binary); the user should still get an audible file."""
    out = str(tmp_path / "p.wav")
    monkeypatch.setattr(midi_export, "find_engraver", lambda: "/usr/bin/mscore")
    monkeypatch.setattr(midi_export, "find_fluidsynth", lambda: "/usr/bin/fluidsynth")
    monkeypatch.setattr(midi_export, "find_soundfont", lambda: "/bad/x.sf2")

    def boom(*a, **kw):
        raise OSError("no such device")

    monkeypatch.setattr(midi_export.subprocess, "run", boom)
    backend = render_preview(
        [PlacedNote(pitch=64, onset=0.0, duration=0.5, string=1, fret=0,
                    finger=0)], out)
    assert backend == "karplus-strong (built-in)"
    assert os.path.exists(out)


def test_every_renderer_emits_the_same_wav_format(monkeypatch, tmp_path):
    """The artifact contract, not the renderer, is what downstream code sees.

    MuseScore writes 32-bit float WAV, which the stdlib ``wave`` module rejects
    ("unknown format: 3") -- so a reader that worked against the built-in synth
    would break the day an engraver appeared. Normalising at the source keeps
    every preview readable by the same code.
    """
    import wave
    import numpy as np

    raw = str(tmp_path / "raw.wav")
    # a 32-bit float stereo WAV, exactly MuseScore's shape
    frames = (np.sin(np.linspace(0, 40, 2048)) * 0.5).astype("<f4")
    stereo = np.stack([frames, frames], axis=1)
    import soundfile as sf
    sf.write(raw, stereo, 44100, subtype="FLOAT")

    out = str(tmp_path / "norm.wav")
    midi_export._normalise_wav(raw, out)

    with wave.open(out, "rb") as w:
        assert w.getnchannels() == 1
        assert w.getsampwidth() == 2
        assert w.getframerate() == 44100
        pcm = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2")
    assert pcm.max() > 0, "normalising must not silence the audio"


def test_gp5_title_transliterates_what_the_format_cannot_hold():
    """GP5 encodes strings as code page 1252, so Chinese cannot be stored --
    pyguitarpro raised UnicodeEncodeError from inside the write and cost the
    whole run. Dropping the characters left "Melody ()" where the artist was,
    which reads like a bug; pinyin keeps the title legible. MusicXML/PDF still
    carry the real UTF-8 title."""
    from gp_export import _gp5_text
    assert _gp5_text("Melody — 陶喆") == "Melody — Tao Zhe"
    assert _gp5_text("Rain 雨下一整晚") == "Rain Yu Xia Yi Zheng Wan"
    assert _gp5_text("Melody - David Tao") == "Melody - David Tao"
    assert _gp5_text("纯中文") == "Chun Zhong Wen", "all-CJK is still readable"
    assert "?" not in _gp5_text("Melody — 陶喆")
    # the shape a real "歌手 - 歌名.mp3" filename actually arrives in
    assert _gp5_text("陶喆 - Melody") == "Tao Zhe - Melody"
    assert _gp5_text("陶喆《Melody》") == "Tao Zhe Melody"
    assert _gp5_text("") == "Resonote"


def test_a_cjk_title_writes_a_gp5_instead_of_crashing(tmp_path):
    from gp_export import to_gp5
    from models import PlacedNote
    out = str(tmp_path / "t.gp5")
    to_gp5([PlacedNote(pitch=64, onset=0.0, duration=0.5, string=1, fret=0,
                       finger=0)], out, tempo=111.0, title="Melody — 陶喆")
    import guitarpro as gp
    assert gp.parse(out).title == "Melody — Tao Zhe"


def test_a_title_the_format_cannot_hold_is_announced(tmp_path, capsys):
    """The transliteration is correct; finding out only by opening the file is
    not. A user who passed --title deserves to see both the original and what
    the .gp5 actually says."""
    from gp_export import to_gp5
    from models import PlacedNote
    one = [PlacedNote(pitch=64, onset=0.0, duration=0.5, string=1, fret=0, finger=0)]

    to_gp5(one, str(tmp_path / "cjk.gp5"), tempo=111.0, title="雨下一整晚")
    said = capsys.readouterr().out
    assert "雨下一整晚" in said and "Yu Xia Yi Zheng Wan" in said, said

    capsys.readouterr()
    to_gp5(one, str(tmp_path / "latin.gp5"), tempo=111.0, title="Melody")
    assert "note" not in capsys.readouterr().out, "nothing was lost, so say nothing"
