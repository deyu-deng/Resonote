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


def is_midi(path: str) -> bool:
    return path.lower().endswith((".mid", ".midi"))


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
        emit_wav: bool = True) -> PipelineResult:
    """Run the full pipeline and return a :class:`PipelineResult`.

    Either ``demo=True`` or ``input_path`` must be supplied. When a ``*_path``
    argument is given the corresponding artifact is also written to disk.
    """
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
        notes = transcribe_audio(
            input_path,
            use_separation=not no_separate,
            amt=amt,
        )
        # the mixdown, for a beat grid that is independent of the transcription
        audio, audio_sr = _load_for_beats(input_path)

    # L4 — music-theory analysis (feeds the L5 arrangement engine)
    analysis = analyze(notes, audio=audio, sr=audio_sr)

    # the detected tempo wins unless the caller explicitly overrides it
    eff_tempo = float(tempo) if tempo else float(analysis.tempo)

    # L4.5 — quantize note timing onto the detected beat grid
    qnotes = quantize_notes(notes, analysis, subdivision=2)

    # L5/L6 — arrange + finger (role assignment, voicing, fingering)
    placed = arrange(qnotes, analysis=analysis,
                     instructions=instruction, style=style, llm=llm,
                     edits_file=judgment_file or "")
    placed = quantize_placed(placed, analysis, subdivision=2)  # idempotent net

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

    anchor = analysis.beats[0] if analysis.beats else 0.0
    # The song's own name, not a placeholder: this lands in the printed score's
    # title block, and "Resonote" on every export is what a template says, not
    # what a person wants to hand someone.
    score_title = title or (os.path.splitext(os.path.basename(input_path))[0]
                         if input_path else "Resonote")

    # --- exports (in-memory always; to disk when a path is given) ---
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
                       title=score_title)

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
               title: Optional[str] = None) -> PipelineResult:
    """Import an existing tab file and re-export it -- no re-arrangement.

    A tab somebody already made is ground truth: we keep the ``string`` /
    ``fret`` they chose and the tuning of the source, and skip L1-L7.
    This is the path for "I bought / downloaded a tab, give me my own PDF".

    ``tempo`` overrides the tempo found in the file; a text tab has none, so
    it defaults to 120 BPM.
    """
    from importers import load_tab

    score = load_tab(tab_path, tempo=tempo, track_index=track_index)
    placed = score.placed
    if not placed:
        raise ValueError(f"{tab_path}: no notes could be imported")

    title = title or score.title or score.track_name or "Resonote"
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
