"""A per-score checklist for the human who has to play it.

Why this exists
---------------
Every other output answers "what does the arrangement sound like". This one
answers "where will I get stuck", which is a different question and, for a tab
you are going to play yourself, the more useful one.

It is deliberately *not* a quality score. A number out of ten would be invented;
what can be stated exactly is which moments the left hand cannot cover, which
notes sit high on the neck, and where a technique symbol was inferred rather
than heard -- and those are the places worth a second look before printing.

What it can and cannot say
--------------------------
Everything here is derived from the placed notes, so it works on any input,
including a .gp5 that was edited by hand and read back. It cannot say a note is
*wrong*: a wrong pitch that is easy to finger looks fine to this report. That
distinction is why the list is short and specific rather than a grade.
"""

from __future__ import annotations

from typing import List, Optional, Sequence

from models import PlacedNote

# A left hand covers four frets comfortably, five with a stretch. Six is a
# different chord, not a wider hand.
MAX_SPAN = 5
# One right hand plucks at most four strings at once (p-i-m-a); a fifth attack
# at the same instant is either a transcription artefact or a roll.
MAX_ATTACKS = 4
# Above the twelfth fret the neck narrows and the dots run out; worth knowing.
HIGH_FRET = 12


def _measure_of(onset: float, t0: float, bar_seconds: float) -> int:
    if bar_seconds <= 0:
        return 1
    return int((onset - t0) // bar_seconds) + 1


def _clock(seconds: float) -> str:
    m, s = divmod(max(0.0, seconds), 60.0)
    return f"{int(m)}:{s:04.1f}"


def _group_by_onset(placed: Sequence[PlacedNote]) -> dict:
    groups: dict = {}
    for p in sorted(placed, key=lambda n: (n.onset, n.pitch)):
        groups.setdefault(round(p.onset, 3), []).append(p)
    return groups


def analyse(placed: Sequence[PlacedNote], tempo: float = 120.0) -> dict:
    """Everything the report prints, as data (so a caller can also emit JSON)."""
    if not placed:
        return {"empty": True}
    t0 = min(p.onset for p in placed)
    bar = 60.0 / float(tempo or 120.0) * 4 if tempo else 2.0
    groups = _group_by_onset(placed)

    stuck: List[dict] = []
    crowded: List[dict] = []
    high: List[dict] = []
    techniques: List[dict] = []

    for onset, grp in sorted(groups.items()):
        fretted = [p for p in grp if p.fret > 0]
        span = (max(p.fret for p in fretted) - min(p.fret for p in fretted)
                if len(fretted) > 1 else 0)
        row = {
            "onset": onset,
            "time": _clock(onset),
            "measure": _measure_of(onset, t0, bar),
            "span": span,
            "notes": [f"{p.pitch}:{p.string}/{p.fret}" for p in grp],
        }
        if span > MAX_SPAN:
            stuck.append(row)
        if len(grp) > MAX_ATTACKS:
            crowded.append({**row, "count": len(grp)})
        if any(p.fret >= HIGH_FRET for p in grp):
            high.append(row)

    for p in sorted(placed, key=lambda n: n.onset):
        t = getattr(p, "technique", None)
        if t is None or t.is_empty():
            continue
        if t.hammer:
            kind = "击弦 H"
        elif t.pull_off:
            kind = "勾弦 P"
        elif t.slide:
            kind = f"滑音 →{t.slide} 品"
        else:
            kind = "其他"
        techniques.append({
            "time": _clock(p.onset),
            "measure": _measure_of(p.onset, t0, bar),
            "kind": kind,
            "note": f"{p.pitch}:{p.string}/{p.fret}",
        })

    return {
        "empty": False,
        "notes": len(placed),
        "measures": _measure_of(max(p.onset for p in placed), t0, bar),
        "tempo": tempo,
        "duration": max(p.onset + p.duration for p in placed) - t0,
        "stuck": stuck,
        "crowded": crowded,
        "high": high,
        "techniques": techniques,
        "span_avg": (sum((max(p.fret for p in g if p.fret > 0)
                          - min(p.fret for p in g if p.fret > 0))
                         for g in groups.values()
                         if len([p for p in g if p.fret > 0]) > 1)
                     / max(1, sum(1 for g in groups.values()
                                  if len([p for p in g if p.fret > 0]) > 1))),
    }


def _table(rows: Sequence[dict], columns: Sequence[tuple]) -> List[str]:
    if not rows:
        return []
    head = "| " + " | ".join(label for _key, label in columns) + " |"
    rule = "|" + "|".join("---" for _ in columns) + "|"
    out = [head, rule]
    for r in rows:
        cells = []
        for key, _label in columns:
            v = r.get(key, "")
            cells.append(" · ".join(v) if isinstance(v, list) else str(v))
        out.append("| " + " | ".join(cells) + " |")
    return out


def build_report(placed: Sequence[PlacedNote], tempo: float = 120.0,
                 title: str = "Resonote",
                 notes: Optional[dict] = None) -> str:
    """Markdown checklist. ``notes`` carries extras the caller knows (backend,
    licence mode, counts) so the report describes the run that produced it."""
    d = analyse(placed, tempo)
    if d.get("empty"):
        return f"# {title}\n\n(没有音符)\n"

    lines = [f"# {title} · 出谱报告", ""]
    meta = [f"{d['notes']} 个音", f"{d['measures']} 小节",
            f"{d['tempo']:.0f} BPM", f"时长 {_clock(d['duration'])}",
            f"技法 {len(d['techniques'])} 处"]
    lines.append("　·　".join(meta))
    lines.append("")
    if notes:
        for k, v in notes.items():
            if v:
                lines.append(f"- **{k}**：{v}")
        lines.append("")

    lines.append(f"## 左手按不过来的地方（{len(d['stuck'])} 处）")
    lines.append("")
    if d["stuck"]:
        lines.append("同时发声的音跨了 6 品以上。系统已经试过换弦、也试过减掉装饰音，"
                     "这些是剩下的——**需要你自己决定减哪个音**，或者换一个把位弹。")
        lines.append("")
        lines += _table(d["stuck"], [
            ("time", "时间"), ("measure", "小节"), ("span", "跨距"),
            ("notes", "音（MIDI:弦/品）")])
    else:
        lines.append("没有。全部在 5 品以内。")
    lines.append("")

    if d["crowded"]:
        lines.append(f"## 同时拨弦超过 4 个（{len(d['crowded'])} 处）")
        lines.append("")
        lines.append("右手一次最多拨四根弦（p-i-m-a）。这些地方要么是扫弦，要么是转写多出来的音。")
        lines.append("")
        lines += _table(d["crowded"], [
            ("time", "时间"), ("measure", "小节"), ("count", "同时音数"),
            ("notes", "音")])
        lines.append("")

    if d["high"]:
        lines.append(f"## 高把位（{len(d['high'])} 处，≥{HIGH_FRET} 品）")
        lines.append("")
        lines += _table(d["high"], [
            ("time", "时间"), ("measure", "小节"), ("notes", "音")])
        lines.append("")

    lines.append(f"## 技法标记（{len(d['techniques'])} 处，逐条核对）")
    lines.append("")
    lines.append("这些是**推断**出来的，不是从音频里听出来的：同弦、前后紧接、差一个半音算击/勾，"
                 "差 3-5 品算滑音。标错的地方请直接删掉——比留着一个错指令好。")
    lines.append("")
    lines += _table(d["techniques"], [
        ("time", "时间"), ("measure", "小节"), ("kind", "技法"), ("note", "音")])
    lines.append("")
    lines.append("---")
    lines.append("")
    lines.append(f"同音跨度平均 {d['span_avg']:.1f} 品（不含空弦）。"
                 f"超过 {MAX_SPAN} 品的时刻占全部同时发声时刻的 "
                 f"{100 * len(d['stuck']) / max(1, len(_group_by_onset(placed))):.1f}%。")
    return "\n".join(lines) + "\n"
