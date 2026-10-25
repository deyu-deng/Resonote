"""Fetch selected files out of a remote ZIP by byte range, no full download.

Zenodo distributes GuitarSet's audio as a 657 MB zip, and we want four 30-second
excerpts. The ZIP format is built for this: the central directory at the end of
the file maps every member to its offset, so a HEAD for the size, two ranged
GETs for the directory, and one ranged GET per member is the whole job.

Usage:
    python tools/zip_range_fetch.py <url> <member> [<member> ...] --out DIR
"""

import argparse
import os
import struct
import sys
import urllib.request
import zlib

EOCD_SIG = b"PK\x05\x06"
CDH_SIG = b"PK\x01\x02"
LFH_SIG = b"PK\x03\x04"

METHOD_STORE = 0
METHOD_DEFLATE = 8


def _get(url: str, start: int, end: int) -> bytes:
    req = urllib.request.Request(url, headers={
        "Range": f"bytes={start}-{end}",
        "User-Agent": "resonote-eval/1.0",
    })
    with urllib.request.urlopen(req, timeout=300) as r:
        return r.read()


def _head_size(url: str) -> int:
    req = urllib.request.Request(url, method="HEAD",
                                 headers={"User-Agent": "resonote-eval/1.0"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return int(r.headers["Content-Length"])


def _central_directory(url: str, size: int) -> dict:
    """member name -> (local header offset, compressed size, method)."""
    tail_len = min(size, 1 << 20)
    base = size - tail_len
    tail = _get(url, base, size - 1)
    pos = tail.rfind(EOCD_SIG)
    if pos < 0:
        raise SystemExit("no end-of-central-directory record found")
    # EOCD: sig(4) disk(2) cd_disk(2) entries_here(2) entries_total(4)
    #       cd_size(4) cd_offset(4) comment_len(2)
    cd_size, cd_off = struct.unpack("<II", tail[pos + 12:pos + 20])

    if cd_off >= base:
        # the whole directory is inside the tail we already hold
        start = cd_off - base
        cd = tail[start:start + cd_size]
    else:
        cd = _get(url, cd_off, cd_off + cd_size - 1) if cd_size else b""

    out = {}
    i = 0
    # central directory header: sig(4) ver_made(2) ver_need(2) flags(2)
    #   method(2) time(2) date(2) crc(4) csize(4) usize(4) nlen(2) elen(2)
    #   clen(2) disk(2) iattr(2) eattr(4) lho(4)
    while i + 46 <= len(cd) and cd[i:i + 4] == CDH_SIG:
        method, = struct.unpack("<H", cd[i + 10:i + 12])
        csize, _usize = struct.unpack("<II", cd[i + 20:i + 28])
        nlen, elen, clen = struct.unpack("<HHH", cd[i + 28:i + 34])
        off, = struct.unpack("<I", cd[i + 42:i + 46])
        name = cd[i + 46:i + 46 + nlen].decode("utf-8", "replace")
        out[name] = (off, csize, method)
        i += 46 + nlen + elen + clen
    return out


def fetch(url: str, member: str, out_dir: str) -> str:
    size = _head_size(url)
    entries = _central_directory(url, size)
    if member not in entries:
        near = [k for k in entries if member.split("/")[-1] in k][:5]
        raise SystemExit(f"{member} not in archive; similar: {near}")
    off, csize, method = entries[member]

    head = _get(url, off, off + 29)
    if head[:4] != LFH_SIG:
        raise SystemExit(f"{member}: expected a local file header at {off}")
    nlen, elen = struct.unpack("<HH", head[26:30])
    data_start = off + 30 + nlen + elen
    blob = _get(url, data_start, data_start + csize - 1)
    if len(blob) != csize:
        raise SystemExit(f"{member}: got {len(blob)} of {csize} bytes")

    if method == METHOD_DEFLATE:
        # raw DEFLATE, i.e. without the zlib header -- -15 is the window bits
        # that says so. A stored member needs no step at all.
        blob = zlib.decompress(blob, -15)
    elif method != METHOD_STORE:
        raise SystemExit(f"{member}: unsupported zip method {method}")

    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, os.path.basename(member))
    with open(path, "wb") as f:
        f.write(blob)
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("url")
    ap.add_argument("members", nargs="+")
    ap.add_argument("--out", default=".")
    a = ap.parse_args()
    for m in a.members:
        p = fetch(a.url, m, a.out)
        print(f"{os.path.getsize(p):>12,}  {p}", file=sys.stderr)


if __name__ == "__main__":
    main()
