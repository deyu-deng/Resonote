"""Beat and downbeat detection from the waveform, for L4.

Our own detector (:func:`analysis.detect_beats`) reads the beat grid off the
inter-onset intervals of the notes we already transcribed. That is structurally
circular -- it inherits every timing error of the transcription, and it has no
concept of a downbeat, so bar 1 gets anchored to whichever note happened to
come first.

Measured on a real song (陶喆 Melody, fixtures/audio/taozhe-melody.mp3): the
pipeline reported 94 BPM while the audio's own onset-strength autocorrelation
peaks at 0.540 s (+0.42) and 1.080 s (+0.49), i.e. ~111 BPM, and is flat at
0.645 s (-0.05), which is where 94 BPM would have to show a peak. A wrong tempo
is not a cosmetic problem: it mis-frames every note value in the printed score.

beat_this (CPJKU, MIT, ISMIR 2024) is a beat/downbeat tracker with an explicit
CPU path, so when it is installed the grid comes from the audio and the notes
are quantized onto something independent of themselves.
"""

from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np

_MODEL = None            # the checkpoint is 77 MB; load it once per process

# How irregular an inter-beat-interval set may be before the grid is treated
# as broken rather than expressive. Measured across six GuitarSet excerpts:
# the four well-tracked ones sit at IQR/median 0.00-0.10 and the one that
# was dropping beats sits at 0.60, so 0.25 separates them with room to spare.
REGULARITY_TOL = 0.25


def available() -> bool:
    try:
        import beat_this.inference          # noqa: F401
        return True
    except Exception:
        return False


def _base_period(ibis: np.ndarray, lo: float = 0.22, hi: float = 1.2) -> float:
    """Recover the beat period from a set of intervals that contain missed
    beats and subdivisions.

    When a tracker drops beats, the surviving intervals are the true period
    multiplied by a small integer (2, 3, 4) with a shorter one for an eighth
    note in between -- so the median is no longer the period. What still holds
    is that the whole set lands on integer multiples of the *right* period and
    on nothing else, so that is what is searched for.

    Each fit is weighted by 1/multiple, not counted flat: any divisor of the
    true period also fits the set at higher multiples, so a flat count always
    prefers the finest grid (measured on a real excerpt, it picked the eighth
    note at 244 BPM over the beat at 119). Explaining an interval as one beat
    is the strong claim; explaining it as six is weak, and the weight says so.
    """
    ibis = np.asarray(ibis, dtype=float)
    if ibis.size < 4:
        return 0.0
    scores = []
    for p in np.arange(lo, hi, 0.002):
        ratio = ibis / p
        mult = np.round(ratio)
        ok = (np.abs(ratio - mult) < 0.12) & (mult >= 1) & (mult <= 4)
        if ok.any():
            scores.append((float((1.0 / mult[ok]).sum() / ibis.size), float(p)))
    if not scores:
        return 0.0
    best = max(s for s, _ in scores)
    # among near-ties take the widest period: a subdivision of the true period
    # fits almost as well, and choosing the finer grid is the failure this
    # function exists to avoid
    coarse = max(p for s, p in scores if s >= best - 0.005)

    # The coarse pass cannot be more precise than its own fit window (+-12%),
    # so every period in that window scores the same and the widest one is
    # simply the window's right edge. Recovering the period from the integer
    # multiples the fit settled on puts it back where it belongs.
    ratio = ibis / coarse
    mult = np.round(ratio)
    ok = (np.abs(ratio - mult) < 0.12) & (mult >= 1) & (mult <= 4)
    if ok.any():
        return float(np.median(ibis[ok] / mult[ok]))
    return coarse


def _rebuild_grid(beats: np.ndarray, period: float) -> np.ndarray:
    """Lay a regular grid on ``period`` through the detected beats' span.

    A damaged grid is unusable as a quantization target, so a metronome-like
    grid is strictly better than the broken one -- notes at least land in the
    right slots. Phase is taken from the first beat, which the tracker is
    usually confident about (it is the one with the most surrounding onsets).
    """
    if beats.size < 2 or period <= 0:
        return beats
    start, end = float(beats[0]), float(beats[-1])
    if end <= start:
        return beats
    n = int(round((end - start) / period))
    if n < 1:
        return beats
    return np.linspace(start, start + n * period, n + 1)


def _regularity(ibis: np.ndarray) -> float:
    """IQR of the intervals relative to their median: 0 is a metronome."""
    med = float(np.median(ibis)) if ibis.size else 0.0
    if med <= 0:
        return 0.0
    return float(np.subtract(*np.percentile(ibis, [75, 25]))) / med


def detect(audio: np.ndarray, sr: int) -> Optional[Dict]:
    """Return {"beats", "downbeats", "tempo"} in seconds, or None if beat_this
    is not installed or the model refuses the audio."""
    global _MODEL
    if not available():
        return None
    try:
        from beat_this.inference import Audio2Beats
        if _MODEL is None:
            _MODEL = Audio2Beats(checkpoint_path="final0", device="cpu")
        # Postprocessor.__call__ returns (beat, downbeat) -- but the library's
        # own File2File unpacks them as (downbeats, beats), so copy that
        # example and the two streams are swapped. Unpacked from the source.
        beats, downbeats = _MODEL(np.asarray(audio, dtype=np.float32), sr)
        beats = np.asarray(beats, dtype=float).ravel()
        downbeats = np.asarray(downbeats, dtype=float).ravel()
        if beats.size < 2:
            return None
        beats = np.sort(beats)
        period = float(np.median(np.diff(beats)))
        if not (0.2 <= period <= 2.0):        # nonsense tempo, ignore it
            return None

        # A grid that wanders (dropped beats, drifting intervals) is not a
        # tempo to report, it is a grid that cannot be quantized onto: at
        # 75 BPM where the music is 119, an eighth note is 0.40 s long instead
        # of 0.25 s and every rhythmic value in the printed score is wrong.
        # Rebuilding the period from the intervals themselves is safe here
        # because the damaged grid is unusable as it stands.
        irregularity = _regularity(np.diff(beats))
        if irregularity > REGULARITY_TOL:
            base = _base_period(np.diff(beats)) or period
            rebuilt = _rebuild_grid(beats, base)
            # Two different damages need the same answer: a wrong period AND a
            # right period with dropped beats. The second one leaves the median
            # untouched, so "the period changed" is not the test -- "the grid
            # changed" is.
            if len(rebuilt) != len(beats) or abs(base - period) > 0.01:
                print(f"[beats] grid was irregular (IQR/median "
                      f"{irregularity:.2f}): {len(beats)} beats at "
                      f"{60.0 / period:.1f} BPM -> {len(rebuilt)} at "
                      f"{60.0 / base:.1f} BPM")
                beats, period = rebuilt, base

        return {"beats": [float(b) for b in beats],
                "downbeats": [float(d) for d in np.sort(downbeats)],
                "tempo": 60.0 / period,
                "irregularity": irregularity}
    except Exception as e:                    # a missing/broken model is not
        print(f"[beats] beat_this failed ({e}); falling back to note-based grid")
        return None
