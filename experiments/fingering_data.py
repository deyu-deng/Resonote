"""Turn every GuitarSet JAMS annotation into a fingering dataset.

Why this exists
---------------
GuitarSet ships **360** JAMS files but the audio is only distributed as one
657 MB bundle, and the ZIP host is unreachable from here -- so only six audio
fixtures were fetched (``tools/zip_range_fetch.py``). The annotations, however,
are a plain 39 MB download and the whole set is on disk.

Fingering needs no audio. The task is *symbolic*: given the notes a guitarist
played, choose the string and fret for each. Every one of those 360 files is a
real player's answer to exactly that question, recorded through a hexaphonic
pickup so the string is known, not inferred. That is ~360 labelled excerpts
against the 6 we can actually score end-to-end -- sixty times more supervision
than the eval set, and it is already sitting in ``fixtures/``.

Split
-----
By song, never by file. Each song appears as several tempo/key variants and is
played by six players in two styles, so a random file split would put the same
tune on both sides and the held-out number would be fiction. The five songs
that the end-to-end eval uses (``BN1 BN3 Funk1 Rock2 Jazz1``) are held out
entirely, so any number reported on the test split has no overlap with the
audio the pipeline is scored on.

Usage
-----
    python experiments/fingering_data.py            # stats
    python experiments/fingering_data.py --json experiments/fingering_data.json
"""

import argparse
import glob
import json
import os
import sys
from collections import Counter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

FIX = os.path.join(ROOT, "fixtures", "guitarset", "annotation")

# data_source 0..5 -> our string numbering (1 = high E). Settled by the pitch
# ranges in the annotations: ds0 medians ~44 (low E region), ds5 ~70 (high E).
DS_TO_STRING = {0: 6, 1: 5, 2: 4, 3: 3, 4: 2, 5: 1}
OPEN_MIDI = {1: 64, 2: 59, 3: 55, 4: 50, 5: 45, 6: 40}

# the songs the end-to-end eval scores against; none of them may be trained on
TEST_SONGS = {"BN1", "BN3", "Funk1", "Rock2", "Jazz1"}


def load_notes(path: str):
    """One JAMS file -> (notes, meta). Notes are time-sorted."""
    with open(path, encoding="utf-8") as f:
        jam = json.load(f)

    notes = []
    for ann in jam["annotations"]:
        if ann["namespace"] != "note_midi":
            continue
        ds = ann["annotation_metadata"].get("data_source")
        string = DS_TO_STRING.get(int(ds)) if ds is not None else None
        if string is None:
            continue
        for o in ann["data"]:
            pitch = int(round(float(o["value"])))
            fret = pitch - OPEN_MIDI[string]
            if not (0 <= fret <= 19):       # outside the neck: not playable,
                continue                    # and not a fingering label
            notes.append({"pitch": pitch, "onset": float(o["time"]),
                          "duration": float(o["duration"]),
                          "string": string, "fret": fret})
    notes.sort(key=lambda n: (n["onset"], n["string"]))

    base = os.path.basename(path)[:-len(".jams")]
    idx, rest = base.split("_", 1)
    song = rest.split("-")[0]
    style = base.rsplit("_", 1)[-1]
    return notes, {"name": base, "song": song, "style": style, "idx": idx}


def load_all(split: str = "all"):
    """Every JAMS file, optionally restricted to a split (``train``/``test``)."""
    out = []
    for path in sorted(glob.glob(os.path.join(FIX, "*.jams"))):
        notes, meta = load_notes(path)
        if not notes:
            continue
        side = "test" if meta["song"] in TEST_SONGS else "train"
        if split not in ("all", side):
            continue
        meta["split"] = side
        out.append({"notes": notes, **meta})
    return out


def stats(items):
    n = sum(len(it["notes"]) for it in items)
    by_split = Counter(it["split"] for it in items)
    frets = [x["fret"] for it in items for x in it["notes"]]
    strings = Counter(x["string"] for it in items for x in it["notes"])
    print(f"excerpts {len(items)}  ({dict(by_split)})")
    print(f"notes    {n}   median per excerpt "
          f"{sorted(len(it['notes']) for it in items)[len(items)//2]}")
    print(f"open     {sum(1 for f in frets if f == 0)/max(1,len(frets)):.3f}")
    print(f"fret<=4  {sum(1 for f in frets if f <= 4)/max(1,len(frets)):.3f}")
    print("strings  " + " ".join(f"s{k}:{strings[k]}" for k in sorted(strings)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", default=None)
    ap.add_argument("--split", default="all")
    a = ap.parse_args()
    items = load_all(a.split)
    stats(items)
    if a.json:
        with open(a.json, "w", encoding="utf-8") as f:
            json.dump(items, f)
        print(f"wrote {a.json}")


if __name__ == "__main__":
    main()
