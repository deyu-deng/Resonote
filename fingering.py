"""L6 -- fingering: choose the string and fret for every note.

Why this replaces the old DP
----------------------------
The previous fingering (``arrange.finger_melody``) moved a cost of
``3*|dstring| + 1*|dfret|`` between consecutive notes. It has no notion of
where the left hand *is*, only of how far it moved, so it drifts: measured on
GuitarSet's own notes -- perfect input, no transcription error at all -- it
puts only **61%** of notes on the string the player actually used
(``experiments/eval_fingering.py``). The notes are right; the hand is wrong.

A guitarist does not move fret by fret. The left hand sits at a *position*
(index finger on fret p+1, the other fingers covering p+2..p+4, stretch to
p+5) and stays there until the music forces a shift. Open strings are free
anywhere. Everything a player finds comfortable or awkward follows from that
one fact. GuitarSet confirms it: the hand sits between frets 3 and 10 for
three quarters of the notes, and 94% of simultaneous groups span a single fret.

So this is a Viterbi decode over hidden states

    (hand position p in 0..19, string of the previous note s in 1..6)

The fret of a note is *determined* by the string chosen for it
(``fret = pitch - open[s]``), so there is no separate fret dimension and no
way to decode a note that no finger could reach. Costs are a linear function
of interpretable features; the weights are fitted on GuitarSet (see
``experiments/train_fingering.py``), not guessed.

Hard constraints, not soft costs
--------------------------------
Two things are illegal rather than merely expensive, and here they are
structural instead of being patched up afterwards by the exporters:

  * a fret outside ``[p+1, p+5]`` is unreachable from position p, so those
    states do not exist in the search;
  * while a note is still sounding its string is occupied, so the next note
    may not be placed on that string at a different fret (a string can only be
    fretted in one place at a time).

Every feature is scaled to roughly [0, 1] so the fitted weights are comparable
with each other and the perceptron update does not have to fight a ``fret``
column twenty times the size of an ``open`` one.
"""

from typing import List, Optional, Sequence, Tuple

import numpy as np

from models import PlacedNote

# string 1 = high E. Index 0 of the arrays below is string 1.
OPEN = np.array([64, 59, 55, 50, 45, 40], dtype=np.int64)
MAX_FRET = 19
N_POS = 20                 # hand positions: index finger on fret p + 1
N_STR = 6
N_STATE = N_POS * N_STR    # state = p * N_STR + (s - 1)
INF = 1e9
# sounding string occupied: not a preference, it is physically blocked
BLOCK = 1e6
# cost per fret outside the hand in relax mode (see _out_of_reach)
RELAX_OUT = 8.0
# beyond this many assignments a simultaneous group is placed greedily
MAX_COMBOS = 4096

# Feature names in weight order. Kept beside the decoder so the two cannot
# drift apart; ``train_fingering.py`` prints the fitted vector against these.
FEATURES = [
    "open",            # played on an open string
    "fret",            # fret / 19 -- low positions are easier
    "high",            # extra cost above fret 9
    "finger",          # which finger: (fret - (p+1)) / 4, 0 = index
    "pos",             # hand position / 19
    "str1", "str2", "str3", "str4", "str5", "str6",   # per-string bias
    "shift",           # |dpos| / 19   -- changing hand position
    "shift_up",        # towards the bridge
    "shift_down",      # towards the nut
    "strjump",         # |dstring| / 5 -- right-hand string crossing
    "samestring",      # consecutive notes on one string
    "fretjump",        # |dfret| / 19
    "dir",             # does the string move agree with the melodic direction
]
N_FEAT = len(FEATURES)
N_EMIT = 11                # features 0..10 are per-note (emission)
I_POS = 4                  # index of the hand-position feature
I_STR1 = 5                 # first per-string feature

# Hand-set weights: a sane starting point (stay low, do not shift, prefer one
# string). The values that ship are the fitted ones, see DEFAULT_WEIGHTS.
_HAND_WEIGHTS = [
    -0.30,   # open
    0.10,    # fret
    0.10,    # high
    0.20,    # finger
    0.00,    # pos
    0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    1.00,    # shift
    0.0,     # shift_up
    0.0,     # shift_down
    0.30,    # strjump
    -0.20,   # samestring
    0.10,    # fretjump
    -0.20,   # dir
]


# --------------------------------------------------------------------------- #
# constant geometry of the state space (independent of any score)
# --------------------------------------------------------------------------- #

def _state_geometry() -> dict:
    p = np.arange(N_POS)
    s = np.arange(1, N_STR + 1)
    P = np.repeat(p, N_STR)                     # (120,) position per state
    S = np.tile(s, N_POS)                       # (120,) string per state
    dP = (P[:, None] - P[None, :]).astype(np.float64)
    dS = (S[:, None] - S[None, :]).astype(np.float64)
    return {
        "P": P,
        "S": S,
        "shift": np.abs(dP) / (N_POS - 1),
        "shift_up": np.maximum(dP, 0) / (N_POS - 1),
        "shift_down": np.maximum(-dP, 0) / (N_POS - 1),
        "strjump": np.abs(dS) / (N_STR - 1),
        "samestring": (dS == 0).astype(np.float64),
        # sp - s, scaled: positive when moving to a higher (thinner) string
        "minus": (-dS / (N_STR - 1)).astype(np.float64),
        # open[s] - open[s_prev]; |dfret| = |dpitch - this|
        "dopen": (OPEN[S - 1][:, None] - OPEN[S - 1][None, :]).astype(np.float64),
    }


_GEO: Optional[dict] = None


def _geo() -> dict:
    global _GEO
    if _GEO is None:
        _GEO = _state_geometry()
    return _GEO


_COST_CACHE: dict = {}


def _emit_costs(w: Sequence[float]) -> np.ndarray:
    """cost[pitch_index][state], pitch_index = pitch - 40 (pitchs 40..83).

    Unreachable states (no finger of a hand at that position can reach the
    fret) are ``INF``: reachability is an exclusion, not a penalty.
    """
    key = tuple(np.asarray(w, dtype=np.float64).round(12))
    hit = _COST_CACHE.get(key)
    if hit is not None:
        return hit
    if len(_COST_CACHE) > 64:            # weights change every perceptron step
        _COST_CACHE.clear()
    w = np.asarray(w, dtype=np.float64)
    out = _emit_costs_uncached(w)
    _COST_CACHE[key] = out
    return out


def _emit_costs_uncached(w: Sequence[float]) -> np.ndarray:
    pitches = np.arange(40, OPEN[0] + MAX_FRET + 1)[:, None]   # (44, 1)
    f = (pitches - OPEN[None, :]).astype(np.float64)           # (44, 6)
    ok = (f >= 0) & (f <= MAX_FRET)

    Pv = np.arange(N_POS)[None, None, :].astype(np.float64)    # (1, 1, 20)
    fv = f[:, :, None]                                         # (44, 6, 1)
    reach = (fv == 0) | ((fv >= Pv + 1) & (fv <= Pv + 5))

    finger = np.where(fv > 0, np.maximum(fv - (Pv + 1), 0) / 4.0, 0.0)
    cost = (w[0] * (fv == 0)
            + w[1] * (fv / MAX_FRET)
            + w[2] * (np.maximum(fv - 9, 0) / 10.0)
            + w[3] * finger
            + w[I_POS] * (Pv / (N_POS - 1))
            + w[I_STR1:I_STR1 + N_STR][None, :, None])
    cost = np.where(ok[:, :, None] & reach, cost, INF)
    # (44, 6, 20) -> (44, 120) with state = p * 6 + string_index
    return np.ascontiguousarray(cost.transpose(0, 2, 1).reshape(len(pitches),
                                                                N_STATE))


def _emit_features() -> np.ndarray:
    """feat[pitch_index][state][k] for the emission features (training only).

    Emission features do not depend on the weights, so this is computed once
    and reused for every perceptron update.
    """
    pitches = np.arange(40, OPEN[0] + MAX_FRET + 1)[:, None]
    f = (pitches - OPEN[None, :]).astype(np.float64)
    Pv = np.arange(N_POS)[None, None, :].astype(np.float64)
    fv = f[:, :, None]
    full = fv.shape[:2] + (N_POS,)                 # (44, 6, 20)
    fv3 = np.broadcast_to(fv, full)
    finger = np.where(fv3 > 0, np.maximum(fv3 - (Pv + 1), 0) / 4.0, 0.0)
    onehot = np.zeros((1, N_STR, 1, N_STR))
    for i in range(N_STR):
        onehot[0, i, 0, i] = 1.0
    feat = np.concatenate([
        (fv3 == 0).astype(np.float64)[..., None],
        (fv3 / MAX_FRET)[..., None],
        (np.maximum(fv3 - 9, 0) / 10.0)[..., None],
        finger[..., None],
        np.broadcast_to(Pv / (N_POS - 1), full)[..., None],
        np.broadcast_to(onehot, full + (N_STR,)),
    ], axis=-1)                                    # (44, 6, 20, 11)
    return np.ascontiguousarray(
        feat.transpose(0, 2, 1, 3).reshape(len(pitches), N_STATE, N_EMIT))


_EMIT_FEAT: Optional[np.ndarray] = None


def emit_features() -> np.ndarray:
    global _EMIT_FEAT
    if _EMIT_FEAT is None:
        _EMIT_FEAT = _emit_features()
    return _EMIT_FEAT


def _trans(w: Sequence[float], dpitch: int, block: bool) -> np.ndarray:
    """Transition cost between the 120 states for one step.

    Only ``dpitch`` and ``block`` vary per step, so the matrix is cached on
    that pair and reused along the piece.
    """
    g = _geo()
    w = np.asarray(w, dtype=np.float64)
    dfret = np.abs(float(dpitch) - g["dopen"]) / MAX_FRET
    t = (w[11] * g["shift"] + w[12] * g["shift_up"] + w[13] * g["shift_down"]
         + w[14] * g["strjump"] + w[15] * g["samestring"]
         + w[16] * dfret
         + w[17] * (np.sign(dpitch) * g["minus"]))
    if block:
        # the string still sounds: it can only be reused at the same fret
        t = t + BLOCK * g["samestring"] * (dfret > 0)
    return t


def trans_features(a: int, b: int, dpitch: int) -> np.ndarray:
    """The 7 transition features of one arc (training only)."""
    g = _geo()
    dfret = abs(float(dpitch) - float(g["dopen"][a, b])) / MAX_FRET
    return np.array([
        g["shift"][a, b], g["shift_up"][a, b], g["shift_down"][a, b],
        g["strjump"][a, b], g["samestring"][a, b], dfret,
        np.sign(dpitch) * g["minus"][a, b],
    ])


# --------------------------------------------------------------------------- #
# decoding
# --------------------------------------------------------------------------- #

def _fold(pitch: int) -> int:
    """Bring a pitch into the guitar's range the way a player would."""
    lo, hi = int(OPEN[N_STR - 1]), int(OPEN[0]) + MAX_FRET
    while pitch < lo:
        pitch += 12
    while pitch > hi:
        pitch -= 12
    return pitch


def _groups(notes: Sequence) -> List[List[int]]:
    """Split notes into simultaneous groups, in time order.

    Simultaneous notes share one hand position by definition, so they are one
    step of the decode, not several.
    """
    order = sorted(range(len(notes)), key=lambda i: (notes[i].onset, notes[i].pitch))
    out: List[List[int]] = []
    cur: List[int] = []
    key = None
    for i in order:
        k = round(notes[i].onset, 3)
        if key is not None and k != key:
            out.append(cur)
            cur = []
        cur.append(i)
        key = k
    if cur:
        out.append(cur)
    return out


class _Step:
    """One step: the cost of every state, and the placement it stands for.

    ``valid`` is what makes this fast. A note can be placed on at most six
    strings and reached from at most five hand positions, so only ~30 of the
    120 states are ever reachable -- decoding on all of them would spend 80%
    of the time computing transitions between states that cannot happen.
    """

    __slots__ = ("emit", "alloc", "pitch", "valid")

    def __init__(self, emit, alloc, pitch, valid=None):
        self.emit = emit        # (120,) cost per state (INF = unreachable)
        self.alloc = alloc      # alloc[state] = tuple of (string, fret)
        self.pitch = pitch      # representative pitch (lowest of the group)
        self.valid = (valid if valid is not None
                      else np.nonzero(emit < INF)[0])


def _single_step(pitch: int, table: np.ndarray,
                 only: Optional[int] = None) -> _Step:
    """One note. ``only`` forces a string (used to decode the ground truth)."""
    idx = pitch - 40
    if not (0 <= idx < len(table)):
        raise ValueError(f"pitch {pitch} outside the fingering table")
    emit = table[idx].copy()
    if only is not None:
        mask = np.ones(N_STATE, dtype=bool)
        mask[(only - 1)::N_STR] = False
        emit[mask] = INF
    valid = np.nonzero(emit < INF)[0]
    alloc: List[Optional[Tuple[Tuple[int, int], ...]]] = [None] * N_STATE
    for si in valid:
        s = int(si) % N_STR + 1
        alloc[int(si)] = ((s, pitch - int(OPEN[s - 1])),)
    return _Step(emit, alloc, pitch, valid)


def _note_cost(w, s: int, f: int, p: int) -> float:
    finger = max(0, f - (p + 1)) / 4.0 if f else 0.0
    return (w[0] * (f == 0) + w[1] * (f / MAX_FRET)
            + w[2] * (max(0, f - 9) / 10.0) + w[3] * finger
            + w[I_POS] * (p / (N_POS - 1)) + w[I_STR1 + s - 1])


def _out_of_reach(fret: int, pos: int) -> float:
    """What it costs to put a note outside the hand's window -- relax mode only.

    A group whose notes no single position can reach is a transcription
    cluster, not a chord, and dropping it outright would delete music. So
    reachability stops being an exclusion -- but it must not stop mattering.
    Unpriced, the search simply takes the cheapest string for every note, and
    string 6 is the cheapest: a pitch then lands on fret 17 because that is
    where it happens to sit on the thick string, sixteen frets from the hand.
    The price is steep enough to dominate every fitted weight (all ~1 or less),
    so an unreachable note goes to the *nearest* playable place instead.
    """
    if fret == 0:
        return 0.0
    return RELAX_OUT * max(0, (pos + 1) - fret, fret - (pos + 5)) / 4.0


def _chord_step(pitches: List[int], w: Sequence[float],
                only: Optional[Sequence[int]] = None,
                relax: bool = False) -> _Step:
    """A group of simultaneous notes: they must take different strings.

    Assignments are enumerated exactly while that is cheap (the overwhelming
    majority of groups are one note, and four is already rare); past
    ``MAX_COMBOS`` the notes are placed greedily in pitch order, because
    6**6 assignments is not a search, it is a hang.
    """
    import itertools

    w = np.asarray(w, dtype=np.float64)
    cands = [[(s + 1, p - int(OPEN[s])) for s in range(N_STR)
              if 0 <= p - int(OPEN[s]) <= MAX_FRET] for p in pitches]
    if only is not None:
        cands = [[(int(only[i]), pitches[i] - int(OPEN[int(only[i]) - 1]))]
                 for i in range(len(pitches))]

    emit = np.full(N_STATE, INF, dtype=np.float64)
    alloc: List[Optional[Tuple[Tuple[int, int], ...]]] = [None] * N_STATE

    n_combo = 1
    for c in cands:
        n_combo *= max(1, len(c))
    # Two notes on one string at one instant is illegal in GP5, so distinct
    # strings are tried first and duplicates only as a last resort (a group of
    # six notes that only one string can sound still has to come back with
    # something, and the resolver downstream fixes the duplicate).
    passes = (True, False) if relax else (True,)
    if n_combo > MAX_COMBOS:
        for distinct in passes:
            for p in range(N_POS):
                used, combo, total = set(), [], 0.0
                for c in cands:
                    pick = None
                    for s, f in c:
                        if distinct and s in used:
                            continue
                        if f != 0 and not (p + 1 <= f <= p + 5) and not relax:
                            continue
                        cost = _note_cost(w, s, f, p) + _out_of_reach(f, p)
                        if pick is None or cost < pick[0]:
                            pick = (cost, (s, f))
                    if pick is None:
                        combo = None
                        break
                    used.add(pick[1][0])
                    combo.append(pick[1])
                    total += pick[0]
                if combo:
                    si = p * N_STR + (max(c[0] for c in combo) - 1)
                    if total < emit[si]:
                        emit[si] = total
                        alloc[si] = tuple(combo)
            if np.any(emit < INF):
                break
        return _Step(emit, alloc, min(pitches))

    for distinct in passes:
        for combo in itertools.product(*cands):
            if distinct and len({c[0] for c in combo}) != len(combo):
                continue
            rep = max(c[0] for c in combo)      # thickest string: hand's base
            for p in range(N_POS):
                total = 0.0
                for s, f in combo:
                    if not relax and f != 0 and not (p + 1 <= f <= p + 5):
                        total = INF
                        break
                    total += _note_cost(w, s, f, p) + _out_of_reach(f, p)
                if total >= INF:
                    continue
                si = p * N_STR + (rep - 1)
                if total < emit[si]:
                    emit[si] = total
                    alloc[si] = tuple(combo)
        if np.any(emit < INF):
            break
    return _Step(emit, alloc, min(pitches))


def _build_steps(notes, groups, w, forced=None) -> List[_Step]:
    table = _emit_costs(w)
    steps: List[_Step] = []
    for gi, grp in enumerate(groups):
        pitches = [_fold(int(notes[i].pitch)) for i in grp]
        only = forced[gi] if forced is not None else None
        if len(pitches) == 1:
            steps.append(_single_step(pitches[0], table,
                                      only[0] if only else None))
            continue
        step = _chord_step(pitches, w, only)
        if len(step.valid) == 0:
            # no position reaches every note of the group on distinct strings.
            # Dropping the reach and string-conflict rules still leaves playable
            # notes (the exporters resolve a doubled string); a crash or a
            # silently missing note does not.
            step = _chord_step(pitches, w, only, relax=True)
        steps.append(step)
    return steps


def decode_states(notes: Sequence, w: Sequence[float], forced=None
                  ) -> Tuple[List[int], List[List[int]], List[_Step]]:
    """Viterbi. Returns the state path alongside the steps it came from.

    ``forced`` pins each group to given strings; that is how the ground truth
    is turned into a path, so the perceptron can compare like with like
    instead of against a hand-made notion of the right answer.
    """
    if not notes:
        return [], [], []
    w = np.asarray(w, dtype=np.float64)
    groups = _groups(notes)
    steps = _build_steps(notes, groups, w, forced)

    n = len(steps)
    g = _geo()
    # the part of the transition that does not depend on the pitch gap: with
    # the weights fixed for this decode it is a constant matrix, so it is built
    # once and gathered from, rather than recomputed per step
    const = (w[11] * g["shift"] + w[12] * g["shift_up"]
             + w[13] * g["shift_down"] + w[14] * g["strjump"]
             + w[15] * g["samestring"])
    same = g["samestring"]

    dp = np.full(N_STATE, INF)
    dp[steps[0].valid] = steps[0].emit[steps[0].valid]
    back = np.full((n, N_STATE), -1, dtype=np.int32)

    for i in range(1, n):
        pv, cv = steps[i - 1].valid, steps[i].valid
        ends = [notes[j].onset + max(notes[j].duration, 1e-6)
                for j in groups[i - 1]]
        blocked = max(ends) > notes[groups[i][0]].onset + 1e-9
        d = int(steps[i].pitch) - int(steps[i - 1].pitch)
        rows, cols = pv[:, None], cv[None, :]
        sub = const[rows, cols]
        dfret = np.abs(float(d) - g["dopen"][rows, cols]) / MAX_FRET
        sub = sub + w[16] * dfret + w[17] * (np.sign(d) * g["minus"][rows, cols])
        if blocked:
            # that string is still sounding: only reusable at the same fret
            sub = sub + BLOCK * same[rows, cols] * (dfret > 0)
        m = dp[pv][:, None] + sub
        am = np.argmin(m, axis=0)
        nxt = np.full(N_STATE, INF)
        nxt[cv] = m[am, np.arange(len(cv))] + steps[i].emit[cv]
        dp = nxt
        back[i][cv] = pv[am]

    last = int(steps[-1].valid[int(np.argmin(dp[steps[-1].valid]))])
    path = [0] * n
    path[-1] = last
    for i in range(n - 1, 0, -1):
        path[i - 1] = int(back[i][path[i]])
    return path, groups, steps


def _fallback(pitch: int) -> Tuple[Tuple[int, int], ...]:
    """Lowest reachable place for a pitch no position can reach."""
    best = None
    for s in range(1, N_STR + 1):
        f = pitch - int(OPEN[s - 1])
        if 0 <= f <= MAX_FRET and (best is None or f < best[1]):
            best = (s, f)
    if best is None:
        best = (1, max(0, min(MAX_FRET, pitch - int(OPEN[0]))))
    return (best,)


def _fix_sounding(notes, groups, steps, path, w) -> List[tuple]:
    """Move notes off strings that are still sounding.

    The Viterbi cannot do this on its own. Whether a string is free at some
    moment depends on the path taken to that moment, and the path is only
    known once the decode is finished -- so the two things the decode needs
    are mutually unavailable during it. The rule is enforced afterwards,
    within the hand position the decode picked, so the note stays reachable
    and only the string changes.
    """
    chosen_all: List[tuple] = []
    active: List[tuple] = []          # (end time, string, fret) still sounding
    for gi, st in enumerate(path):
        t = notes[groups[gi][0]].onset
        if active:
            active = [a for a in active if a[0] > t + 1e-9]
        p = st // N_STR
        alloc = steps[gi].alloc[st] or _fallback(steps[gi].pitch)
        chosen = []
        for s, f in alloc:
            pitch = int(OPEN[s - 1]) + f
            if any(a[1] == s and a[2] != f for a in active):
                best = None
                for s2 in range(1, N_STR + 1):
                    if any(a[1] == s2 for a in active):
                        continue
                    f2 = pitch - int(OPEN[s2 - 1])
                    if not (0 <= f2 <= MAX_FRET):
                        continue
                    if f2 != 0 and not (p + 1 <= f2 <= p + 5):
                        continue
                    cost = _note_cost(w, s2, f2, p)
                    if best is None or cost < best[0]:
                        best = (cost, s2, f2)
                if best is not None:
                    s, f = best[1], best[2]
            chosen.append((int(s), int(f)))
        for ni, (s, f) in zip(groups[gi], chosen):
            n = notes[ni]
            active.append((n.onset + max(n.duration, 1e-6), s, f))
        chosen_all.append(tuple(chosen))
    return chosen_all


def placements(notes, path, groups, steps, w) -> List[Tuple[int, int]]:
    """Turn a state path back into one (string, fret) per input note."""
    out: List[Optional[Tuple[int, int]]] = [None] * len(notes)
    chosen = _fix_sounding(notes, groups, steps, path, w)
    for gi, grp in enumerate(groups):
        for slot, ni in enumerate(grp):
            s, f = chosen[gi][slot] if slot < len(chosen[gi]) else chosen[gi][-1]
            out[ni] = (int(s), int(f))
    return out


def decode(notes: Sequence, w: Sequence[float],
           forced=None) -> List[Tuple[int, int]]:
    """Finger ``notes``: one (string, fret) per note, in input order."""
    if not notes:
        return []
    path, groups, steps = decode_states(notes, w, forced)
    return placements(notes, path, groups, steps, w)


# --------------------------------------------------------------------------- #
# public entry point
# --------------------------------------------------------------------------- #

def assign_fingers(placed: List[PlacedNote], window: int = 2) -> None:
    """Left-hand fingers from the local hand position.

    Runs after a decode, so the hand position is known: the index finger sits
    at the lowest fret in the window and the others are counted off from it.
    """
    n = len(placed)
    for i, p in enumerate(placed):
        if p.fret == 0:
            p.finger = 0
            continue
        lo = max(0, i - window)
        hi = min(n, i + window + 1)
        fretted = [q.fret for q in placed[lo:hi] if q.fret > 0]
        base = min(fretted) if fretted else p.fret
        p.finger = max(1, min(4, (p.fret - base) + 1))


PLUCK = {6: "p", 5: "p", 4: "i", 3: "i", 2: "m", 1: "a"}


def finger(notes: Sequence, weights: Optional[Sequence[float]] = None,
           role: str = "melody") -> List[PlacedNote]:
    """Finger every note in ``notes``.

    Roles come from L5 and are carried through untouched: *what* is played is
    not this layer's business, only *where*. That is deliberate -- the ground
    truth this was fitted on carries no role labels, and a low bass note has
    no choice of string anyway, so a model that plays naturally puts it low
    without being told to.
    """
    if not notes:
        return []
    w = DEFAULT_WEIGHTS if weights is None else weights
    pos = decode(notes, w)
    placed = []
    for n, (s, f) in zip(notes, pos):
        placed.append(PlacedNote(
            pitch=int(OPEN[s - 1]) + f, onset=n.onset, duration=n.duration,
            string=s, fret=f, finger=0, pluck=PLUCK.get(s, ""),
            role=getattr(n, "role", "") or role))
    assign_fingers(placed)
    return placed


# --------------------------------------------------------------------------- #
# fitted weights
# --------------------------------------------------------------------------- #
# Averaged structured perceptron on the 240 GuitarSet excerpts whose songs are
# absent from the end-to-end eval (experiments/train_fingering.py). Measured on
# the 120 held-out excerpts, given the notes the player actually played:
#
#     hand-set weights    0.508     old note-by-note DP   0.611
#     these weights       0.819
#
# Reproduce with ``experiments/eval_fingering.py --record``. A fresh 12-epoch
# run of the trainer lands at 0.813 (last epoch) / 0.802 (epoch-averaged), so
# anything within about a point of 0.819 is the same model; if you retrain,
# re-record the json in the same breath or the two numbers drift apart and the
# file starts describing a model that is not the one shipping.
#
# The dominant weight is ``shift``: staying in one hand position is worth more
# than every other consideration put together, which is what the old DP could
# not express and what a guitarist does without thinking.
DEFAULT_WEIGHTS: List[float] = [
    0.0017,   # open
    0.0141,   # fret
    0.0384,   # high
    0.0434,   # finger
    0.0618,   # pos
    0.0531,   # str1
    0.0286,   # str2
    0.0083,   # str3
    -0.0151,  # str4
    -0.0319,  # str5
    -0.0430,  # str6
    0.8736,   # shift
    -0.0627,  # shift_up
    -0.0637,  # shift_down
    0.1541,   # strjump
    -0.0085,  # samestring
    -0.1019,  # fretjump
    -0.0402,  # dir
]
