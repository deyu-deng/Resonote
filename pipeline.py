"""Single orchestration entry for the Resonote pipeline (L1 -> L8).

Both the CLI (:mod:`main`) and the web backend (:mod:`web_server`) call
:func:`run` so the pipeline logic lives in exactly one place. It returns an
in-memory :class:`PipelineResult` (gp5/wav/midi bytes, html string, ascii
tab, analysis) and optionally writes the artifacts to disk when paths are
given.
"""

from __future__ import annotations

import os
import tempfile
from collections import Counter
from dataclasses import dataclass, field
from typing import List, Optional, Sequence

from models import Note, PlacedNote, STANDARD_TUNING

from transcribe import (
    get_backend, transcribe_audio,
    yourmt3_available, basic_pitch_available,
)
from separate import get_separator, demucs_available
from analysis import analyze, format_summary
from quantize import quantize_notes, quantize_placed
from arrange import arrange
from technique import infer_techniques
from gp_export import to_gp5
from midi_export import placed_to_midi, placed_to_wav, render_preview
from preview import ascii_tab, html_preview_string


# --------------------------------------------------------------------------- #
#  Transcription cache                                                         #
# --------------------------------------------------------------------------- #
# L3 is the expensive stage: 2.35x realtime on CPU, so a four-minute song costs
# ten minutes every time it runs. Almost every *other* thing a user changes --
# style, instruction, density, fingering, export format -- sits downstream of
# it. Caching the notes turns "try a different arrangement" from a coffee break
# into a keystroke.
#
# The cache is deliberately dumb: it stores what L3 produced and refuses to
# guess whether that is still right. A stale cache is worse than no cache, so
# the source file's size and mtime travel with it and a mismatch is reported
# rather than silently honoured.
NOTES_CACHE_VERSION = 1


def _notes_to_json(notes: Sequence[Note]) -> list:
    return [{"pitch": n.pitch, "onset": n.onset, "duration": n.duration,
             "velocity": n.velocity, "instrument": n.instrument}
            for n in notes]


def save_notes_cache(path: str, notes: Sequence[Note], source: str,
                     amt: str) -> None:
    import json
    payload = {
        "version": NOTES_CACHE_VERSION,
        "source": os.path.basename(source or ""),
        "source_size": os.path.getsize(source) if source and os.path.exists(source) else None,
        "source_mtime": os.path.getmtime(source) if source and os.path.exists(source) else None,
        "amt": amt,
        "count": len(notes),
        "notes": _notes_to_json(notes),
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f)
    return payload


def load_notes_cache(path: str, source: str, amt: str) -> Optional[List[Note]]:
    """Return cached notes, or None when the cache cannot be trusted.

    Never raises: a corrupt or outdated cache should cost the user a warning
    and a re-transcription, not the run.
    """
    import json
    try:
        with open(path, encoding="utf-8") as f:
            payload = json.load(f)
    except Exception:
        return None
    if payload.get("version") != NOTES_CACHE_VERSION:
        return None
    if source and payload.get("source") and payload["source"] != os.path.basename(source):
        print(f"[cache] {path} was written for {payload['source']!r}, "
              f"not {os.path.basename(source)!r}; transcribing again")
        return None
    if source and payload.get("source_mtime"):
        try:
            if abs(payload["source_mtime"] - os.path.getmtime(source)) > 1.0:
                print(f"[cache] {path} is older than the audio; transcribing again")
                return None
        except OSError:
            return None
    if payload.get("amt") not in (None, "", "auto") and amt not in ("auto", payload["amt"]):
        print(f"[cache] {path} was transcribed with {payload['amt']}, "
              f"you asked for {amt}; transcribing again")
        return None
    try:
        return [Note(pitch=int(n["pitch"]), onset=float(n["onset"]),
                     duration=float(n["duration"]),
                     velocity=int(n.get("velocity", 100)),
                     instrument=str(n.get("instrument", "")))
                for n in payload["notes"]]
    except Exception:
        return None


def is_midi(path: str) -> bool:
    return path.lower().endswith((".mid", ".midi"))


def measure_anchor(analysis) -> Optional[float]:
    """Timeline position of measure 1's first beat, or None when unknown.

    The first *detected downbeat* when the beat tracker reported one --
    ``beats[0]`` is not necessarily a downbeat, and every measure line in
    every exporter inherits whichever choice is made here. None (no analysis,
    import path, tracker found nothing) leaves the exporters on their
    first-note behaviour, so callers can just pass this through.
    """
    downbeats = getattr(analysis, "downbeats", None)
    if downbeats:
        return float(downbeats[0])
    return None


@dataclass
class PipelineResult:
    placed: List[PlacedNote]
    analysis: object                      # AnalysisResult (key/tempo/beats/chords)
    summary: str                          # human-readable analysis summary
    ascii_tab: str                        # six-line ASCII tablature
    html_preview: str                     # standalone HTML preview (string)
    gp5_bytes: bytes = b""
    wav_bytes: Optional[bytes] = None
    midi_bytes: Optional[bytes] = None
    tempo: float = 120.0
    key: str = ""
    role_counts: dict = field(default_factory=dict)
    # what L3 actually produced, kept so --dump-intermediate can report this
    # run instead of transcribing a second time and describing something else
    raw_notes: List[Note] = field(default_factory=list)
    # which renderer produced wav_bytes, so the CLI can say so out loud
    preview_backend: str = ""
    # how many notes L6.5 marked with a playing technique, so the CLI can
    # print the figure rather than the user having to assume it happened
    technique_count: int = 0
    # the tuning the score is written in, so a caller that needs to re-derive
    # an artifact (the PDF engraver's MusicXML, say) gets the same one instead
    # of silently assuming standard tuning
    tuning: Optional[Sequence[int]] = None


def _write_to_temp(write_fn) -> bytes:
    """Call ``write_fn(path)`` against a temp file and return its bytes."""
    fd, p = tempfile.mkstemp()
    os.close(fd)
    try:
        write_fn(p)
        return _read_back(p)
    finally:
        _unlink(p)


def _temp_path(suffix: str) -> str:
    fd, p = tempfile.mkstemp(suffix=suffix)
    os.close(fd)
    return p


def _unlink(p: str) -> None:
    try:
        os.unlink(p)
    except OSError:
        pass


def _read_back(p: str) -> bytes:
    with open(p, "rb") as f:
        return f.read()


def _load_for_beats(path: str):
    """Mono waveform + sample rate for the audio-driven beat tracker.
    beat_this resamples internally, so read at native rate and skip the
    decode/seek machinery in separate.py -- this is only ever the mixdown."""
    try:
        import soundfile as sf
        data, sr = sf.read(path, dtype="float32", always_2d=True)
        return data.mean(axis=1), sr
    except Exception as e:
        print(f"[beats] could not read audio for beat tracking ({e}); "
              "falling back to the note-based grid")
        return None, None


def run(input_path: Optional[str] = None, *,
        demo: bool = False,
        tempo: Optional[float] = None,
        no_separate: bool = False,
        amt: str = "auto",
        style: str = "fingerstyle",
        instruction: str = "",
        llm: bool = False,
        techniques: bool = True,
        gp5_path: Optional[str] = None,
        midi_path: Optional[str] = None,
        wav_path: Optional[str] = None,
        html_path: Optional[str] = None,
        musicxml_path: Optional[str] = None,
        judgment_file: Optional[str] = None,
        title: Optional[str] = None,
        emit_midi: bool = True,
        emit_wav: bool = True,
        progress=None,
        notes_cache: Optional[str] = None,
        subdivision: int = 4) -> PipelineResult:
    """Run the full pipeline and return a :class:`PipelineResult`.

    Either ``demo=True`` or ``input_path`` must be supplied. When a ``*_path``
    argument is given the corresponding artifact is also written to disk.

    ``subdivision`` is the beat-grid resolution used by L4.5 / L7 (2 = eighth
    notes, 4 = sixteenths). It is a parameter, not a constant, because it
    changes more than rhythm: ``fingering._groups`` splits notes into
    simultaneous groups by onset, so a coarse grid merges a rolled chord's
    slightly-offset notes into one group and the Viterbi then forces them to
    share a hand position. Measured on GuitarSet GT notes, eighth-note
    quantisation drops string agreement from 0.819 to 0.707 while sixteenths
    recover 0.791.

    Default is 4, chosen by a 6-file end-to-end A/B that reused ONE cached
    transcription per file so subdivision was the only variable
    (``experiments/eval_subdivision_ab.py``): F1 0.657 -> 0.753, median onset
    error 49.9 -> 31.6 ms, and correctly-fingered notes 262 -> 278. The
    *ratio* fingering_agreement falls 0.561 -> 0.527 only because the matched
    pool got bigger; see ``fingering_correct`` in eval_guitarset.py. A/B also
    checked GP5 / MusicXML round-trips and chart density: median note spacing
    is unchanged, only isolated notes move to sixteenth positions. 8 goes
    further (20 ms onset error) but starts emitting 32nd-note gaps and loses
    F1, so 4 is the knee.

    ``progress`` is called with a short stage name as each stage starts
    (``progress.StageProgress`` prints it with a running clock). Transcription
    takes minutes, and a silent command is indistinguishable from a hung one.
    """
    def say(stage: str) -> None:
        if progress is not None:
            progress(stage)

    audio, audio_sr = None, None
    if demo:
        from tests.make_sample import sample_notes
        notes: List[Note] = sample_notes()
    elif not input_path:
        raise ValueError("provide input_path or demo=True")
    elif is_midi(input_path):
        notes = get_backend("midi").transcribe(input_path)
    else:
        # Audio path: L2 (separate) -> L3 (transcribe)
        cached = None
        if notes_cache and os.path.exists(notes_cache):
            cached = load_notes_cache(notes_cache, input_path, amt)
        if cached is not None:
            say("using cached notes")
            print(f"[cache] reusing {len(cached)} notes from {notes_cache}")
            notes = cached
        else:
            say("transcribing")
            notes = transcribe_audio(
                input_path,
                use_separation=not no_separate,
                amt=amt,
            )
            if notes_cache:
                save_notes_cache(notes_cache, notes, input_path, amt)
                print(f"[cache] wrote {len(notes)} notes to {notes_cache}")
        # the mixdown, for a beat grid that is independent of the transcription
        audio, audio_sr = _load_for_beats(input_path)

    # L4 — music-theory analysis (feeds the L5 arrangement engine)
    say("analysing")
    analysis = analyze(notes, audio=audio, sr=audio_sr)

    # the detected tempo wins unless the caller explicitly overrides it
    eff_tempo = float(tempo) if tempo else float(analysis.tempo)

    # L4.5 — quantize note timing onto the detected beat grid
    qnotes = quantize_notes(notes, analysis, subdivision=subdivision)

    # L5/L6 — arrange + finger (role assignment, voicing, fingering)
    say("arranging")
    placed = arrange(qnotes, analysis=analysis,
                     instructions=instruction, style=style, llm=llm,
                     edits_file=judgment_file or "")
    placed = quantize_placed(placed, analysis,
                            subdivision=subdivision)  # idempotent net

    # L6.5 — techniques. Last, because it reads the *final* fingering: span
    # enforcement may have moved a note to another string, and a technique is
    # a property of one string's timeline, so marking before that would
    # describe positions that no longer exist.
    #
    # The import path never gets here: a tab somebody already made carries
    # their own technique marks (and our importer's job is to keep them), so
    # guessing on top of them would overwrite a human's judgement with ours.
    if techniques:
        placed = infer_techniques(placed, eff_tempo)

    # Measure grids start on a downbeat, not wherever the first note (or the
    # first detected beat) happened to land: with one wrong anchor every bar
    # line in the .gp5, the MusicXML and the PDF is shifted off the music.
    downbeat = measure_anchor(analysis)
    anchor = downbeat if downbeat is not None else \
        (analysis.beats[0] if analysis.beats else 0.0)
    # The song's own name, not a placeholder: this lands in the printed score's
    # title block, and "Resonote" on every export is what a template says, not
    # what a person wants to hand someone.
    score_title = title or (os.path.splitext(os.path.basename(input_path))[0]
                         if input_path else "Resonote")

    # --- exports (in-memory always; to disk when a path is given) ---
    say("writing")
    if gp5_path:
        to_gp5(placed, gp5_path, tempo=eff_tempo, anchor=anchor,
               title=score_title)
        gp5_bytes = open(gp5_path, "rb").read()
    else:
        gp5_bytes = _write_to_temp(
            lambda p: to_gp5(placed, p, tempo=eff_tempo, anchor=anchor,
                             title=score_title))

    if musicxml_path:
        from musicxml_export import write_musicxml
        write_musicxml(placed, musicxml_path, tempo=eff_tempo,
                       title=score_title, anchor=downbeat,
                       key=getattr(analysis, "key", "") or "",
                       chords=getattr(analysis, "chords", None))

    wav_bytes = None

    wav_bytes = None
    preview_backend = ""
    if emit_wav:
        target = wav_path or _temp_path(".wav")
        try:
            preview_backend = render_preview(placed, target, tempo=eff_tempo)
            wav_bytes = _read_back(target)
        finally:
            if not wav_path:
                _unlink(target)

    midi_bytes = None
    if emit_midi:
        if midi_path:
            placed_to_midi(placed, midi_path, tempo=eff_tempo)
            midi_bytes = open(midi_path, "rb").read()
        else:
            midi_bytes = _write_to_temp(
                lambda p: placed_to_midi(placed, p, tempo=eff_tempo))

    html_str = html_preview_string(
        placed,
        tempo=eff_tempo,
        subtitle=(getattr(analysis, "key", "") or ""),
        audio_src=(os.path.basename(wav_path) if wav_path else None))
    if html_path:
        with open(html_path, "w", encoding="utf-8") as f:
            f.write(html_str)

    rc = Counter(p.role or "melody" for p in placed)
    return PipelineResult(
        placed=placed,
        analysis=analysis,
        summary=format_summary(analysis),
        ascii_tab=ascii_tab(placed, tempo=eff_tempo),
        html_preview=html_str,
        gp5_bytes=gp5_bytes,
        wav_bytes=wav_bytes,
        midi_bytes=midi_bytes,
        tempo=eff_tempo,
        key=getattr(analysis, "key", "") or "",
        role_counts=dict(rc),
        raw_notes=list(notes),
        preview_backend=preview_backend,
        technique_count=infer_techniques.last_count,
        tuning=list(STANDARD_TUNING),
    )


def run_import(tab_path: str, *,
               gp5_path: Optional[str] = None,
               midi_path: Optional[str] = None,
               wav_path: Optional[str] = None,
               html_path: Optional[str] = None,
               musicxml_path: Optional[str] = None,
               emit_midi: bool = True,
               emit_wav: bool = True,
               tempo: Optional[float] = None,
               track_index: int = 0,
               title: Optional[str] = None,
               progress=None) -> PipelineResult:
    """Import an existing tab file and re-export it -- no re-arrangement.

    A tab somebody already made is ground truth: we keep the ``string`` /
    ``fret`` they chose and the tuning of the source, and skip L1-L7.
    This is the path for "I bought / downloaded a tab, give me my own PDF".

    ``tempo`` overrides the tempo found in the file; a text tab has none, so
    it defaults to 120 BPM.
    """
    from importers import load_tab

    if progress is not None:
        progress("reading tab")
    score = load_tab(tab_path, tempo=tempo, track_index=track_index)
    placed = score.placed
    if not placed:
        raise ValueError(f"{tab_path}: no notes could be imported")

    title = title or score.title or score.track_name or "Resonote"
    if progress is not None:
        progress("writing")
    gp5_bytes = b""
    if gp5_path:
        to_gp5(placed, gp5_path, tempo=score.tempo, title=title,
               tuning=score.tuning)
        gp5_bytes = open(gp5_path, "rb").read()

    # No pdf_path here on purpose: the caller engraves the PDF from the
    # MusicXML (main() does it for both entry paths), so an imported tab gets
    # the same publication-grade output as an arranged one instead of quietly
    # falling back to the built-in writer.
    if musicxml_path:
        from musicxml_export import write_musicxml
        write_musicxml(placed, musicxml_path, tempo=score.tempo,
                       title=title, tuning=score.tuning)

    wav_bytes = None
    preview_backend = ""
    if emit_wav:
        target = wav_path or _temp_path(".wav")
        try:
            preview_backend = render_preview(placed, target, tempo=score.tempo)
            wav_bytes = _read_back(target)
        finally:
            if not wav_path:
                _unlink(target)

    midi_bytes = None
    if emit_midi:
        if midi_path:
            placed_to_midi(placed, midi_path, tempo=score.tempo)
            midi_bytes = open(midi_path, "rb").read()
        else:
            midi_bytes = _write_to_temp(
                lambda p: placed_to_midi(placed, p, tempo=score.tempo))

    html_str = html_preview_string(
        placed, tempo=score.tempo,
        subtitle=(score.title or "") + (f" · {score.track_name}"
                                        if score.track_name else ""),
        audio_src=(os.path.basename(wav_path) if wav_path else None),
        tuning=score.tuning)
    if html_path:
        with open(html_path, "w", encoding="utf-8") as f:
            f.write(html_str)

    tuning_note = score.tuning_note()

    summary_lines = [
        f"imported  : {os.path.basename(tab_path)}",
        f"track     : {score.track_name or '-'}",
        f"tempo     : {score.tempo:.1f} BPM",
        f"measures  : {score.measures}",
        f"notes     : {len(placed)}",
    ]
    if tuning_note:
        summary_lines.append(tuning_note)
    for w in score.warnings:
        summary_lines.append(f"! {w}")
    summary_lines.append("mode      : import (fingering preserved, no re-arrangement)")

    return PipelineResult(
        placed=placed,
        analysis=None,
        summary="\n".join(summary_lines),
        ascii_tab=ascii_tab(placed, tempo=score.tempo, tuning=score.tuning),
        html_preview=html_str,
        gp5_bytes=gp5_bytes,
        wav_bytes=wav_bytes,
        midi_bytes=midi_bytes,
        tempo=float(score.tempo),
        key="",
        role_counts={"melody": len(placed)},
        tuning=list(score.tuning),
        preview_backend=preview_backend,
    )
