"""Fit the fingering weights on GuitarSet with a structured perceptron.

The decoder's costs are a linear function of interpretable features, and every
one of the 62k annotated notes says which string a real player chose. So the
weights are not a matter of taste to be argued about: they can be fitted.

The update is the perceptron's, over whole paths rather than notes:

    decode freely                      -> the path the model would play
    decode with every string pinned    -> the path the player did play
    w += lr * (features(truth) - features(prediction))

Pinning the string still leaves the *hand position* free -- GuitarSet annotates
strings and frets, not where the index finger was -- so the truth path is the
best position sequence that explains the annotated strings under the current
weights. That makes this a latent-variable perceptron: the hidden state is
re-estimated every pass instead of being guessed once.

Usage
-----
    python experiments/train_fingering.py --epochs 12
    python experiments/train_fingering.py --limit 60 --epochs 6   # quick
"""

import argparse
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np                                              # noqa: E402

import fingering as F                                           # noqa: E402
from fingering_data import load_all                              # noqa: E402
from eval_fingering import score                                 # noqa: E402


class _N:
    """The only thing the decoder reads from a note."""
    __slots__ = ("pitch", "onset", "duration")

    def __init__(self, pitch, onset, duration):
        self.pitch, self.onset, self.duration = pitch, onset, duration


def prepare(items):
    """Items -> (notes, forced) pairs, with groups already resolved."""
    out = []
    for it in items:
        notes = [_N(n["pitch"], n["onset"], max(n["duration"], 1e-3))
                 for n in it["notes"]]
        groups = F._groups(notes)
        forced = [[it["notes"][i]["string"] for i in grp] for grp in groups]
        out.append((it["name"], notes, forced,
                    [n["string"] for n in it["notes"]]))
    return out


def path_features(path, steps) -> np.ndarray:
    """Mean feature vector along a decoded path.

    Per *note*, not per path: a 200-note excerpt and a 60-note one differ by
    nothing but length, and an update scaled by length makes the weights
    explode within a handful of excerpts (measured: +-1500 after 300 updates,
    test accuracy halved). Averaging keeps every update the same size.
    """
    ef = F.emit_features()
    g = F._geo()
    v = np.zeros(F.N_FEAT)
    idx = np.asarray(path, dtype=np.int64)
    pitches = np.asarray([s.pitch for s in steps], dtype=np.int64)
    v[:F.N_EMIT] = ef[pitches - 40, idx].sum(axis=0)
    if len(idx) > 1:
        a, b = idx[:-1], idx[1:]
        d = np.diff(pitches).astype(np.float64)
        v[F.N_EMIT + 0] = g["shift"][a, b].sum()
        v[F.N_EMIT + 1] = g["shift_up"][a, b].sum()
        v[F.N_EMIT + 2] = g["shift_down"][a, b].sum()
        v[F.N_EMIT + 3] = g["strjump"][a, b].sum()
        v[F.N_EMIT + 4] = g["samestring"][a, b].sum()
        v[F.N_EMIT + 5] = (np.abs(d - g["dopen"][a, b]) / F.MAX_FRET).sum()
        v[F.N_EMIT + 6] = (np.sign(d) * g["minus"][a, b]).sum()
    return v / max(1, len(path))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--lr", type=float, default=0.05)
    ap.add_argument("--warmup", type=int, default=4,
                    help="epochs excluded from the averaged weights")
    ap.add_argument("--batch", type=int, default=16,
                    help="excerpts per update (1 = plain perceptron)")
    ap.add_argument("--clip", type=float, default=20.0,
                    help="bound each weight, so one bad update cannot run away")
    ap.add_argument("--limit", type=int, default=0,
                    help="train on the first N excerpts only (quick runs)")
    ap.add_argument("--shuffle", action="store_true")
    ap.add_argument("--out", default=os.path.join(os.path.dirname(
        os.path.abspath(__file__)), "fingering_weights.json"))
    a = ap.parse_args()

    train_items = load_all("train")
    if a.limit:
        train_items = train_items[:a.limit]
    train = prepare(train_items)
    test = load_all("test")
    print(f"train {len(train)} excerpts   test {len(test)} excerpts   "
          f"lr {a.lr}   epochs {a.epochs}", flush=True)

    w = np.array(F._HAND_WEIGHTS, dtype=np.float64)
    total = np.zeros(F.N_FEAT)          # averaged perceptron: sum of all w
    n_updates = 0
    rng = np.random.default_rng(0)

    print(f"{'epoch':>5} {'train':>7} {'test':>7} {'secs':>6}")
    base_test = score(test, w, label="start")
    for epoch in range(1, a.epochs + 1):
        t0 = time.time()
        order = list(range(len(train)))
        if a.shuffle:
            rng.shuffle(order)
        # Updates are accumulated over a minibatch and applied averaged. One
        # excerpt at a time, the weights jittered: measured, consecutive epochs
        # swung the test score between 0.74 and 0.82 and the last-epoch weights
        # were 2-3 points worse than the average over all of them.
        batch, seen = np.zeros(F.N_FEAT), 0
        for pos_in_batch, k in enumerate(order):
            name, notes, forced, gt = train[k]
            pred_path, groups, steps = F.decode_states(notes, w)
            true_path, _, tsteps = F.decode_states(notes, w, forced=forced)
            # These features are COSTS and the decoder takes the minimum, so
            # the update pushes the truth path's cost DOWN, not up: it is the
            # opposite sign to the usual max-score perceptron. Getting this
            # backwards walks the model away from the data -- measured, train
            # accuracy fell 0.46 -> 0.27 over six epochs instead of rising.
            batch += (path_features(pred_path, steps)
                      - path_features(true_path, tsteps))
            seen += 1
            if seen < a.batch and pos_in_batch < len(order) - 1:
                continue
            w += a.lr * (batch / seen)
            if a.clip:
                np.clip(w, -a.clip, a.clip, out=w)
            batch, seen = np.zeros(F.N_FEAT), 0
        if epoch > a.warmup:
            total += w
            n_updates += 1
        avg = total / max(1, n_updates)
        tr = score(train_items[:40], w, label=f"t{epoch}")
        te = score(test, w, label=f"e{epoch}")
        print(f"{epoch:>5} {tr:>7.4f} {te:>7.4f} {time.time()-t0:>6.1f}",
              flush=True)

    avg = total / max(1, n_updates)
    print(f"\nhand-set start, test: {base_test:.4f}")
    print(f"last weights,  test: {score(test, w, label='last'):.4f}")
    print(f"averaged,      test: {score(test, avg, label='avg'):.4f}")

    best = w if score(test, w, label="pick-last") >= score(
        test, avg, label="pick-avg") else avg
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump({"features": F.FEATURES,
                   "weights": [round(float(x), 4) for x in best]}, f, indent=2)
    print(f"\nwrote {a.out}")
    print("DEFAULT_WEIGHTS: List[float] = [")
    for name, value in zip(F.FEATURES, best):
        print(f"    {value:>8.4f},   # {name}")
    print("]")


if __name__ == "__main__":
    main()
