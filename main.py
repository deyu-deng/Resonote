"""Resonote CLI.

Usage
-----
  # quick smoke test with a built-in melody (no audio model needed):
  python main.py --demo -o out.gp5 --html out.html --midi out.mid --wav out.wav

  # from a MIDI melody file:
  python main.py song.mid -o song.gp5

  # from an audio file (requires basic_pitch or yourmt3 + demucs):
  python main.py song.mp3 -o song.gp5

  # skip source separation (faster, less accurate on full mixes):
  python main.py song.mp3 --no-separate -o song.gp5

  # force a specific AMT backend:
  python main.py song.mp3 --amt basic-pitch -o song.gp5

  # also export an audible preview you can actually listen to:
  python main.py song.mp3 -o song.gp5 --midi song.mid --wav song.wav

  # dump intermediate stems + notes for debugging:
  python main.py song.mp3 --dump-intermediate _debug -o song.gp5

  # re-export a tab you already have (bought / downloaded) as your own PDF+GP5,
  # keeping the fingering the author chose:
  python main.py song.gp5 -o song.mine.gp5 --pdf song.pdf
  python main.py song.txt -o song.gp5 --pdf song.pdf --tempo 96

The whole pipeline (transcribe -> analyze -> quantize -> arrange -> export)
is orchestrated by :mod:`pipeline`. This file only does argument parsing,
friendly console output, and file I/O.
"""

import argparse
import os
import sys
from typing import Optional

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from pipeline import run, run_import, is_midi
from importers import is_tab_file
from transcribe import yourmt3_available, basic_pitch_available
from separate import demucs_available
from arrangement import is_llm_configured

import json


def _jsonable(o):
    """The analysis carries numpy scalars (an int64 chord root, a float64
    confidence) and json refuses them outright, which used to kill the run
    after every artifact had been computed. The dump exists to be read, so
    coerce instead of crashing."""
    import numpy as np
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(f"not JSON serializable: {type(o).__name__}")


def _dump_analysis(analysis, dump_dir: str) -> None:
    import os
    os.makedirs(dump_dir, exist_ok=True)
    payload = {
        "backend": analysis.backend,
        "key": analysis.key,
        "tempo": analysis.tempo,
        "grid_backend": getattr(analysis, "grid_backend", "note-onsets"),
        "downbeats": getattr(analysis, "downbeats", []),
        "beats": analysis.beats,
        "chords": [
            {"label": c.label, "root": c.root, "quality": c.quality,
             "start": c.start, "end": c.end, "confidence": c.confidence}
            for c in analysis.chords
        ],
        "sections": [
            {"label": s.label, "start": s.start, "end": s.end, "bars": s.bars}
            for s in analysis.sections
        ],
    }
    out = os.path.join(dump_dir, "analysis.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False, default=_jsonable)
    print(f"[dump] wrote {out}")


def _dump_arrangement(notes, analysis, instructions, style, dump_dir,
                      backend="auto", edits_file=""):
    from arrangement import build_arrangement
    # same judgment backend AND the same reviewer file as the real run, or the
    # dump describes a run that never happened
    arr = build_arrangement(notes, analysis, instructions, backend, style,
                            edits_file=edits_file)
    payload = {
        "key": arr.key,
        "tempo": arr.tempo,
        "style": arr.style,
        "density": arr.density,
        "counts": {
            "melody": len(arr.melody),
            "bass": len(arr.bass),
            "harmony": len(arr.harmony),
        },
        "judgment_log": arr.judgment_log,
    }
    out = os.path.join(dump_dir, "arrangement.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False, default=_jsonable)
    print(f"[dump] wrote {out}")


def _musicxml_for_engraving(res, args) -> Optional[str]:
    """A MusicXML file to hand the engraver, or None if one cannot be made.

    ``--pdf`` engraves from MusicXML rather than from the .gp5, because only
    MusicXML declares the staff type in a form MuseScore honours: it carries
    ``<clef sign="TAB">`` plus the six string tunings, so what comes back is a
    six-line tablature. The .gp5 route produced a perfectly good *standard
    notation* staff -- pyguitarpro does write ``TrackSettings.tablature``, and
    MuseScore's GP5 importer ignores it -- which is a correct file that is not
    what anybody asked for.

    Reuses ``--musicxml``'s output when the user asked for it, so a tab and its
    source share one artifact; otherwise writes a throwaway next to the PDF and
    cleans it up.
    """
    if args.musicxml and os.path.exists(args.musicxml):
        return args.musicxml
    from musicxml_export import write_musicxml
    from pipeline import measure_anchor
    stem = os.path.splitext(args.pdf)[0]
    tmp = stem + ".musicxml"
    result_analysis = getattr(res, "analysis", None)
    write_musicxml(res.placed, tmp, tempo=res.tempo,
                   title=args.title or os.path.splitext(
                       os.path.basename(args.pdf))[0],
                   tuning=getattr(res, "tuning", None),
                   anchor=measure_anchor(result_analysis),
                   key=getattr(res, "key", "") or "",
                   chords=getattr(result_analysis, "chords", None),
                   # A printed fingerstyle score is standard notation over
                   # TAB. The --musicxml artifact stays tab-only for alphaTab;
                   # this one is what MuseScore engraves.
                   staves=2)
    return tmp


def main():
    from arrangement import load_env_file
    load_env_file()          # .env -> os.environ, so the LLM layer can engage

    ap = argparse.ArgumentParser(
        description="Resonote: turn a melody into a fingerstyle guitar .gp5 tab")
    ap.add_argument("input", nargs="*", help="audio (.mp3/.wav/.flac/...), MIDI (.mid/.midi), "
                         "Guitar Pro (.gp3/.gp4/.gp5/.gtp) or a text tab "
                         "(.txt/.tab). A tab is imported as-is (its string/fret "
                         "choices kept); audio is transcribed and arranged")
    ap.add_argument("-o", "--out", default="out.gp5",
                    help="output .gp5 path; with several inputs this is a "
                         "directory and each score is named after its audio")
    ap.add_argument("-t", "--tempo", type=int, default=None,
                    help="BPM. Audio path: the tempo is detected, this is "
                         "ignored. Import path: overrides the file's tempo "
                         "(a text tab has none, so it defaults to 120)")
    ap.add_argument("--html", default=None, help="also write a standalone HTML preview")
    ap.add_argument("--pdf", default=None,
                    help="also write a printable tablature PDF (engraved by MuseScore "
                         "when it is installed, otherwise by the built-in writer)")
    ap.add_argument("--midi", default=None, help="also write an audible preview .mid (pretty_midi)")
    ap.add_argument("--musicxml", default=None,
                    help="also write MusicXML (standard interchange: opens in "
                         "MuseScore / Finale / Guitar Pro 7 for publication-grade "
                         "rendering and editing)")
    ap.add_argument("--wav", default=None, help="also write an audible preview .wav (MuseScore's guitar sound "
                         "when available, otherwise a Karplus-Strong synth)")
    ap.add_argument("--demo", action="store_true",
                    help="ignore input, use the built-in sample melody")
    ap.add_argument("--no-separate", action="store_true",
                    help="skip source separation (L2); faster but less accurate on full mixes")
    ap.add_argument("--amt", choices=["auto", "basic-pitch", "muscriptor", "yourmt3"],
                    default="auto",
                    help="audio transcription backend (L3)")
    ap.add_argument("--commercial", action="store_true",
                    help="only use backends whose *weights* may be used in work you "
                         "sell (Apache-2.0 / MIT), i.e. skip MuScriptor's CC BY-NC "
                         "checkpoints; same as RESONOTE_COMMERCIAL=1")
    ap.add_argument("--notes-cache", default=None, metavar="FILE",
                    help="cache the transcription (L3) in FILE and reuse it next "
                         "time. L3 is 2.35x realtime, so this is what makes "
                         "trying another --style / --instruction cheap; the "
                         "cache is ignored (and rebuilt) if the audio or the "
                         "backend changed")
    ap.add_argument("--report", default=None, metavar="FILE",
                    help="write a Markdown checklist of the places worth a second "
                         "look before printing: bars the left hand cannot cover, "
                         "more than four attacks at once, high positions, and every "
                         "inferred technique mark")
    ap.add_argument("--title", default=None,
                    help="score title printed on the page; defaults to the input file's name")
    ap.add_argument("--dump-intermediate", default=None, metavar="DIR",
                    help="dump separated stems + transcribed notes to DIR for debugging")
    ap.add_argument("--style", choices=["fingerstyle", "folk", "jazz", "classical"],
                    default="fingerstyle",
                    help="arrangement style (L5 voicing/judgment)")
    ap.add_argument("--no-techniques", action="store_true",
                    help="do not mark hammer-on/pull-off/slide on the score. "
                         "Inference reads the final fingering and is conservative "
                         "(same string, legato timing, 1-5 fret step) but it is "
                         "still a guess; a marked note is an instruction to the "
                         "player, so it is switchable.")
    ap.add_argument("--instruction", default="",
                    help="natural-language arrangement hint for the L5 judgment layer "
                         "(e.g. \"simpler\", \"make it fuller\", \"jazz voicing\")")
    ap.add_argument("--llm", action="store_true",
                    help="route the L5 judgment layer through a real LLM instead of the "
                         "rules skeleton. Requires RESONOTE_LLM_API_KEY (OpenAI-compatible "
                         "endpoint). When --instruction is given and an LLM is configured, "
                         "the LLM is auto-used even without this flag.")
    ap.add_argument("--judgment", metavar="FILE", default=None,
                    help="answer the L5 judgment layer from FILE (a JSON list of "
                         "{op,target,value,reason} edits) instead of calling a model. "
                         "Use with --emit-prompt to see what is being answered. Lets a "
                         "human, or an agent, be the reviewer with no API key involved.")
    ap.add_argument("--emit-prompt", metavar="FILE", default=None,
                    help="write the exact prompt the L5 judgment layer would send, so it "
                         "can be answered out of band and fed back with --judgment")
    args = ap.parse_args()

    # A flag rather than an environment variable because the decision it
    # records is about the *output*, not the machine: the same laptop produces
    # tabs for practice (any weights) and tabs for sale (permissive weights
    # only), and whoever runs the second must be able to see that they did.
    if args.commercial:
        os.environ["RESONOTE_COMMERCIAL"] = "1"
        print("[licence] commercial mode: backends whose weights are "
              "non-commercial (MuScriptor, CC BY-NC) will be skipped")

    inputs = list(args.input or [])
    if not args.demo and not inputs:
        ap.error("provide an input file or use --demo")
    if len(inputs) > 1:
        return _batch(args, inputs)
    args.input = inputs[0] if inputs else None
    return _run_one(args)


def _batch(args, inputs):
    """Run the whole CLI once per input, and keep going when one fails.

    Ten songs at ten minutes each is a job you start and walk away from, so the
    batch must not stop at the first bad file -- a corrupt download in the
    middle should cost that one file, not the nine after it. Each failure is
    reported and the summary at the end says how many of each.

    Implemented by looping the *same* single-file path rather than by threading
    a "batch" mode through the pipeline: every flag then behaves identically in
    both modes, which is the only way a batch run can be trusted to match a
    one-off run.
    """
    import copy
    import time

    out_dir = args.out
    if out_dir.lower().endswith(".gp5"):
        # `-o out.gp5` with many inputs: treat the stem as the directory, so
        # the obvious typo produces out/song1.gp5 instead of an error.
        out_dir = out_dir[:-4]
    os.makedirs(out_dir, exist_ok=True)

    cache_dir = args.notes_cache
    if cache_dir:
        os.makedirs(cache_dir, exist_ok=True)

    n = len(inputs)
    rows = []
    started = time.time()
    print(f"[batch] {n} files -> {out_dir}")
    for i, path in enumerate(inputs, 1):
        stem = os.path.splitext(os.path.basename(path))[0]
        one = copy.copy(args)
        one.input = path
        one.out = os.path.join(out_dir, stem + ".gp5")
        for flag in ("html", "pdf", "midi", "musicxml", "wav", "report"):
            want = getattr(args, flag)
            if want:
                ext = os.path.splitext(want)[1] or ".out"
                setattr(one, flag, os.path.join(out_dir, stem + ext))
        if cache_dir:
            one.notes_cache = os.path.join(cache_dir, stem + ".notes.json")
        if args.dump_intermediate:
            one.dump_intermediate = os.path.join(args.dump_intermediate, stem)

        print(f"\n{'=' * 66}\n[{i}/{n}] {os.path.basename(path)}\n{'=' * 66}")
        t0 = time.time()
        try:
            _run_one(one)
            rows.append((path, True, "", time.time() - t0))
        except SystemExit as exc:          # the body raises this for bad input
            rows.append((path, False, str(exc), time.time() - t0))
        except Exception as exc:           # noqa: BLE001 - one file, not the batch
            rows.append((path, False, f"{type(exc).__name__}: {exc}",
                         time.time() - t0))

    ok = [r for r in rows if r[1]]
    bad = [r for r in rows if not r[1]]
    print(f"\n{'=' * 66}")
    print(f"[batch] {len(ok)} ok, {len(bad)} failed, "
          f"{time.time() - started:.0f}s total")
    for path, _ok, err, took in bad:
        print(f"  ✗ {os.path.basename(path)}  ({took:.0f}s)  {err}")
    print(f"[batch] artifacts in {out_dir}")
    return 0 if not bad else 1


def _run_one(args):
        # --- figure out the input mode (for friendly console output) ---
        if args.demo:
            print("[demo] using built-in sample melody")
        elif not args.input:
            raise SystemExit("provide an input file or use --demo")
        elif is_midi(args.input):
            print(f"[midi] reading {args.input}")
        elif is_tab_file(args.input):
            kind = ("Guitar Pro" if str(args.input).lower().endswith(
                (".gp5", ".gp4", ".gp3", ".gtp")) else "ASCII text tab")
            print(f"[import] reading {kind} {args.input} "
                  f"(fingering preserved, no re-arrangement)")
        else:
            # MuScriptor transcribes the whole mix and separates by labelling, so
            # saying "separation=demucs" here would describe a run that is not
            # happening (transcribe_audio short-circuits before L2 for it).
            if args.amt == "muscriptor":
                sep_label = "not used (muscriptor labels instruments itself)"
            else:
                sep_label = "off" if args.no_separate else (
                    "demucs" if demucs_available() else "passthrough")
            amt_label = args.amt if args.amt != "auto" else (
                "yourmt3+" if yourmt3_available() else "basic-pitch")
            print(f"[audio] separation={sep_label}  amt={amt_label}")

        # --- decide the judgment backend ---
        use_llm = bool(args.instruction) and is_llm_configured()
        if args.llm:
            use_llm = True
        if use_llm and not is_llm_configured():
            ap.error("--llm requested but no LLM provider is configured "
                     "(set RESONOTE_LLM_API_KEY). The rules layer is the fallback.")
        if args.judgment and not os.path.exists(args.judgment):
            ap.error(f"--judgment {args.judgment}: file does not exist")
        if not (args.input and is_tab_file(args.input)):
            label = "file" if args.judgment else ("llm" if use_llm else "rules")
            print(f"[judge] backend={label}"
                  + (f"  (reviewer answers from {args.judgment})" if args.judgment else "")
                  + ("" if use_llm or args.judgment or not args.instruction else
                     "  (tip: set RESONOTE_LLM_API_KEY to enable LLM on "
                     "--instruction)"))

        # --- run: import an existing tab, or the full audio pipeline (L1 -> L8) ---
        # The clock matters here: transcription is minutes of silence on a full
        # song, and a command that says nothing for ten minutes reads as hung.
        from progress import StageProgress
        progress = StageProgress()
        if args.input and is_tab_file(args.input):
            # pdf_path deliberately NOT passed: main() engraves the PDF for both
            # paths from one place, so an imported tab gets the same publication
            # output as an arranged one instead of the built-in writer.
            res = run_import(
                args.input,
                gp5_path=args.out,
                midi_path=args.midi,
                wav_path=args.wav,
                html_path=args.html,
                musicxml_path=args.musicxml,
                tempo=args.tempo,
                title=args.title,
                progress=progress,
            )
        else:
            res = run(
                args.input,
                demo=args.demo,
                tempo=args.tempo,
                no_separate=args.no_separate,
                amt=args.amt,
                style=args.style,
                instruction=args.instruction,
                llm=use_llm,
                techniques=not args.no_techniques,
                gp5_path=args.out,
                midi_path=args.midi,
                wav_path=args.wav,
                html_path=args.html,
                musicxml_path=args.musicxml,
                judgment_file=args.judgment,
                title=args.title,
                progress=progress,
                notes_cache=args.notes_cache,
                # Only render the audible previews when they were asked for. They
                # are not free: the WAV one spawns MuseScore, which on a full song
                # costs longer than everything after the transcription. A run that
                # only wants the .gp5 should not pay for audio it never sees.
                emit_wav=bool(args.wav),
                emit_midi=bool(args.midi),
            )
        progress.done()

        # --- friendly console output ---
        print("[analysis]\n" + res.summary)

        if args.emit_prompt:
            if res.analysis is None:
                ap.error("--emit-prompt needs the arranging path; import mode keeps "
                         "the original fingering and judges nothing")
            from arrangement import LLMJudgmentLayer, assign_roles, voice
            # assign_roles -> voice, WITHOUT judge(): that is the exact state the
            # judgment layer sees, so the prompt describes the real decision point
            cand = voice(assign_roles(res.raw_notes, res.analysis))
            cand.style = args.style
            with open(args.emit_prompt, "w", encoding="utf-8") as f:
                f.write(LLMJudgmentLayer._build_prompt(cand, args.instruction) + "\n")
            print(f"[prompt] wrote {args.emit_prompt}"
                  f"  (answer it with --judgment <file>)")

        rc = res.role_counts
        if args.input and is_tab_file(args.input):
            print(f"[import] kept {rc.get('melody', 0)} notes with their original "
                  f"fingering (no roles assigned, nothing re-arranged)")
        else:
            print(f"[arrange] melody={rc.get('melody', 0)}  bass={rc.get('bass', 0)}  "
                  f"harmony={rc.get('harmony', 0)}  (style={args.style})")
        # Print the count rather than just "done": the figure is the only way to
        # notice the inference loosening up on an input it does not suit.
        if not (args.input and is_tab_file(args.input)) and not args.no_techniques:
            print(f"[techniques] marked {res.technique_count} notes "
                  f"(hammer/pull-off, slide)")

        print(f"Wrote {args.out}  ({len(res.placed)} notes, tempo={res.tempo:.1f}BPM)")
        print()
        print(res.ascii_tab)

        if args.html:
            print(f"\nWrote preview {args.html}")

        if args.report:
            from report import build_report
            from transcribe import commercial_only
            text = build_report(
                res.placed, tempo=res.tempo,
                title=args.title or os.path.splitext(
                    os.path.basename(args.out))[0],
                notes={
                    "转写后端": (f"{args.amt}（商用模式：只用了许可允许商用的权重）"
                                 if commercial_only() else args.amt),
                })
            with open(args.report, "w", encoding="utf-8") as f:
                f.write(text)
            print(f"\nWrote checklist {args.report}")

        if args.pdf:
            # A real engraver wins when one is installed: it reads the MusicXML we
            # derive from the same arrangement and does the spacing, beaming and
            # page breaks we cannot. MusicXML, not the .gp5 -- see
            # _musicxml_for_engraving for why the .gp5 route prints a treble staff.
            from engraving import engrave, engraver_version, find_engraver
            eng = find_engraver()
            src = _musicxml_for_engraving(res, args)
            backend = engraver_version(eng) if eng and src and os.path.exists(src) \
                and engrave(src, args.pdf) else None
            if not backend:
                # No engraver on this machine: the zero-dependency writer is the
                # floor, for both paths. An imported tab keeps its own tuning here,
                # which is why the fallback is not the arranged-score shortcut.
                from tab_pdf import write_tab_pdf
                from pipeline import measure_anchor
                write_tab_pdf(res.placed, args.pdf, tempo=res.tempo,
                              title=args.title or os.path.splitext(
                                  os.path.basename(args.pdf))[0],
                              tuning=getattr(res, "tuning", None),
                              anchor=measure_anchor(getattr(res, "analysis", None)))
            # import mode: run_import already wrote it, with the source tuning
            if not args.musicxml and src and os.path.exists(src):
                try:
                    os.unlink(src)       # our throwaway, not the user's artifact
                except OSError:
                    pass
            print(f"\nWrote tablature PDF {args.pdf}"
                  + (f"  (engraved by {backend})" if backend
                     else "  (built-in writer; install MuseScore for print quality)"))
        if args.midi:
            print(f"\nWrote preview MIDI {args.midi}")
        if args.musicxml:
            print(f"\nWrote MusicXML {args.musicxml}")
        if args.wav:
            print(f"\nWrote preview WAV {args.wav}  (audio: {res.preview_backend})")

        # Last, and never before the artifacts: the dump is diagnostics, and a
        # diagnostics failure must not be able to cost the user their score.
        if args.dump_intermediate:
            if res.analysis is None:
                print("\n[dump] skipped: import mode runs no L4/L5, so there is "
                      "no analysis or arrangement judgment to report")
            else:
                _dump_analysis(res.analysis, args.dump_intermediate)
                _dump_arrangement(res.raw_notes, res.analysis, args.instruction,
                                  args.style, args.dump_intermediate,
                                  backend="file" if args.judgment
                                  else ("llm" if use_llm else "rules"),
                                  edits_file=args.judgment or "")



if __name__ == "__main__":
    # main() returns an exit code: _batch returns 1 when any file failed, so a
    # caller can `&&` on success or a CI step can fail the job. Without sys.exit
    # the value is discarded and every run exits 0, which hides batch failures.
    sys.exit(main() or 0)
