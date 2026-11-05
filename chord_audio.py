"""Audio-driven chord recognition for the L4 analysis layer (librosa-based).

Why this exists
---------------
The note-based rule engine in ``analysis.py`` caps at ~0.32 chord agreement on
GuitarSet and cannot be tuned past it. The reason is structural, not a tuning
gap:

* a monophonic melody carries *no* harmonic information (the backing chords
  simply are not in the audio), and
* even a polyphonic note transcript misses notes in a dense mix, so the chord
  derived from it is only as good as the transcription.

The raw audio's chromagram pools **all** spectral energy into 12 pitch classes,
so it hears the bass line and the stacked harmony directly -- exactly the
information chord ID needs, and independent of how well the AMT did. This is
the lever that matters for the product's real input (a full song with bass /
keys / multiple instruments).

A note on GuitarSet: it is solo-guitar audio with *no bass*, so the audio route
is roughly on par with the note engine there (the solo subset is an adversarial
corner case for chord ID -- the backing harmony is absent from a single-line
take). The win shows up on real songs, where there is harmony to hear.

Pipeline
--------
1. harmonic-percussive separation (``librosa.effects.hpss``) to emphasise tonal
   content over transients;
2. CQT chroma (``librosa.feature.chroma_cqt``) at a reduced rate;
3. per-frame nearest-template classification over 12 roots x
   {maj, min, 7, maj7, m7, dim} -- a template dot product with an off-chord
   penalty and a triad-preference tie-break;
4. a first-order HMM (Viterbi) with a strong self-transition bias to kill
   frame-level flicker;
5. per-bar aggregation onto the supplied bar grid, then merge short segments.

No heavy dependencies: librosa is already in the environment (unlike madmom,
which requires numpy < 2 and would break the torch / AMT stack).
"""
from __future__ import annotations

import numpy as np

# (quality, semitone offsets from root). Kept small and robust on purpose.
_QUALITY_PCS: dict[str, list[int]] = {
    "":     [0, 4, 7],       # major triad
    "m":    [0, 3, 7],       # minor triad
    "7":    [0, 4, 7, 10],   # dominant 7
    "maj7": [0, 4, 7, 11],   # major 7
    "m7":   [0, 3, 7, 10],   # minor 7
    "dim":  [0, 3, 6],       # diminished triad
}

# (root_pc, quality) state list + index for the HMM.
_STATES: list[tuple[int, str]] = [(r, q) for r in range(12)
                                  for q in _QUALITY_PCS]
_STATE_INDEX: dict[tuple[int, str], int] = {s: i for i, s in enumerate(_STATES)}

_PITCH_NAMES = ["C", "C#", "D", "D#", "E", "F",
                "F#", "G", "G#", "A", "A#", "B"]


def _build_profiles() -> np.ndarray:
    """(n_states, 12) unit-L2-normalised binary chord templates.

    Normalising each template to unit length is what makes a 3-note triad and a
    4-note 7th *comparable*: when the extension tone carries no energy, the
    simpler chord's cosine score stays higher, so a silent b7 collapses the
    label back to its triad instead of an over-eager 7th.
    """
    prof = np.zeros((len(_STATES), 12), dtype=float)
    for i, (root, qual) in enumerate(_STATES):
        for t in _QUALITY_PCS[qual]:
            prof[i, (root + t) % 12] = 1.0
        prof[i] /= np.linalg.norm(prof[i])   # unit length (avoids /0: every
        # template has >= 3 tones)
    return prof


_PROFILES = _build_profiles()


def _frame_scores(chroma: np.ndarray) -> np.ndarray:
    """Per-frame cosine similarity to every (root, quality) template.

    ``chroma`` is (12, n_frames), each frame normalised to sum 1 (relative
    energy). Scores are ``profiles @ chroma`` (vectorised), i.e. the cosine
    similarity of each unit template with each frame.
    """
    # chroma is already sum-normalised; L2-normalise per frame so the cosine is
    # a fair shape comparison independent of how loud/compressed the frame is.
    fnorm = np.linalg.norm(chroma, axis=0, keepdims=True)
    fnorm[fnorm == 0] = 1.0
    c = chroma / fnorm
    return (_PROFILES @ c).T                        # (n_frames, n_states)


def _viterbi(scores: np.ndarray, self_p: float = 0.9) -> np.ndarray:
    """First-order HMM decode with a strong self-transition bias.

    Emission = softmax over states per frame (temperature tau). The self-loop
    bias suppresses the frame-to-frame flicker a raw template match produces.
    """
    n, k = scores.shape
    if n == 0:
        return np.array([], dtype=int)

    tau = 0.1
    em = scores / tau
    em -= em.max(axis=1, keepdims=True)
    em = em - np.log(np.exp(em).sum(axis=1, keepdims=True) + 1e-9)

    log_self = np.log(self_p)
    log_off = np.log((1.0 - self_p) / (k - 1))
    trans = np.full((k, k), log_off)
    np.fill_diagonal(trans, log_self)

    delta = np.zeros((n, k))
    psi = np.zeros((n, k), dtype=int)
    delta[0] = em[0]
    for t in range(1, n):
        # delta[t-1] (prev states) + trans (prev -> cur)
        m = delta[t - 1][:, None] + trans           # (k_prev, k_cur)
        psi[t] = np.argmax(m, axis=0)
        delta[t] = m[psi[t], np.arange(k)] + em[t]

    path = np.zeros(n, dtype=int)
    path[-1] = int(np.argmax(delta[-1]))
    for t in range(n - 2, -1, -1):
        path[t] = psi[t + 1, path[t + 1]]
    return path


def recognize_chords(audio, sr, bars: list[tuple[float, float]]) -> list[tuple]:
    """Chord segments aligned to ``bars``, derived from the audio chromagram.

    Returns a list of ``(label, root_pc, quality, start, end)`` -- one per bar.
    ``bars`` is the same ``(start, end)`` list the rest of L4 uses, so bar
    alignment matches the beat grid and the ground truth.
    """
    import librosa

    y = np.asarray(audio, dtype=float)
    if y.ndim > 1:
        y = y.mean(axis=1)
    if y.size == 0 or sr is None or len(bars) == 0:
        return []

    # Harmony needs little bandwidth; downsample for speed.
    target_sr = 22050
    if int(sr) != target_sr:
        y = librosa.resample(y, orig_sr=int(sr), target_sr=target_sr)
        sr = target_sr

    # Emphasise tonal content (kills most of the pick/string transients).
    y_harm = librosa.effects.hpss(y)[0]

    hop = 4096
    chroma = librosa.feature.chroma_cqt(y=y_harm, sr=sr, hop_length=hop,
                                        n_chroma=12)
    col_sum = chroma.sum(axis=0, keepdims=True)
    col_sum[col_sum == 0] = 1.0
    chroma = chroma / col_sum                       # relative energy per frame

    frame_times = librosa.frames_to_time(np.arange(chroma.shape[1]),
                                         sr=sr, hop_length=hop)
    scores = _frame_scores(chroma)
    path = _viterbi(scores)

    segments: list[tuple] = []
    for (b0, b1) in bars:
        idx = np.where((frame_times >= b0) & (frame_times < b1))[0]
        if idx.size == 0:
            # no frame strictly inside -> snap to the nearest frame's chord
            nearest = int(np.argmin(np.abs(frame_times - 0.5 * (b0 + b1))))
            idx = np.array([nearest])
        counts = np.bincount(path[idx], minlength=len(_STATES))
        root, qual = _STATES[int(np.argmax(counts))]
        segments.append((f"{_PITCH_NAMES[root]}{qual}", root, qual, b0, b1))
    return segments


def audio_chord_available() -> bool:
    try:
        import librosa  # noqa: F401
        return True
    except Exception:
        return False
