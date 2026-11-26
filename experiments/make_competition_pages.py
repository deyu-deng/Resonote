"""Generate the competition handout (one-page PDF) and a static showcase site.

Both are built from artifacts the pipeline already wrote under
``output/roadshow/``. Nothing here needs a network connection or a backend:
the showcase is plain HTML + assets, so it can be dropped on any static host
(or the contestant's own server) without running Python there.

Usage
-----
    python experiments/make_competition_pages.py
"""

import json
import os

import pymupdf

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "output", "roadshow")
SITE = os.path.join(ROOT, "output", "showcase")

FONT = "C:/Windows/Fonts/msyh.ttc"        # regular
FONT_BOLD = "C:/Windows/Fonts/msyhbd.ttc"

# measured, not guessed -- see experiments/subdivision_ab.json
AB = json.load(open(os.path.join(ROOT, "experiments", "subdivision_ab.json"),
                    encoding="utf-8"))["summary"]
S2, S4 = AB["2"], AB["4"]


def _hex(rgb):
    return tuple(c / 255.0 for c in rgb)


INK = _hex((24, 32, 48))
MUTED = _hex((90, 104, 128))
ACCENT = _hex((22, 104, 200))
GREEN = _hex((18, 140, 92))
BG = _hex((247, 249, 252))
LINE = _hex((220, 228, 238))


def make_handout():
    """One-page A4 PDF, well under the form's 10 MB cap."""
    doc = pymupdf.open()
    page = doc.new_page(width=595, height=842)
    p = lambda *a, **k: page.insert_text(*a, **k)
    box = page.insert_textbox
    page.draw_rect(page.rect, color=None, fill=BG, overlay=False)
    page.insert_font(fontname="cn", fontfile=FONT)
    page.insert_font(fontname="cnb", fontfile=FONT_BOLD)

    # header band
    page.draw_rect(pymupdf.Rect(0, 0, 595, 96), color=None,
                   fill=_hex((18, 42, 78)), overlay=True)
    p((36, 42), "Resonote", fontname="cnb", fontsize=25,
      color=(1, 1, 1))
    p((36, 68), "音频 / MIDI  →  指弹吉他六线谱（可弹 · 可听 · 可导出）",
      fontname="cn", fontsize=10.5, color=_hex((186, 206, 232)))
    p((430, 52), "浙江大学 · 参赛作品", fontname="cn", fontsize=9,
      color=_hex((186, 206, 232)))

    y = 122
    p((36, y), "一句话", fontname="cnb", fontsize=11, color=ACCENT)
    box(pymupdf.Rect(36, y + 18, 559, y + 72),
        "把一段旋律交给 Resonote，它自己听出音高和节拍、安排把位与指法，"
        "直接产出 Guitar Pro 六线谱、PDF 曲谱和试听音频——全文无需人工画谱。",
        fontname="cn", fontsize=11, lineheight=1.5, color=INK)

    y = 196
    p((36, y), "「能弹」的四个标准", fontname="cnb", fontsize=11, color=ACCENT)
    cards = [
        ("旋律音准", "MuScriptor / basic-pitch 双后端\nGuitarSet note F1 0.753"),
        ("节奏密度", "beat_this 拍点 + 破损网格重建\nonset 中位误差 31.6 ms"),
        ("指法舒服", "把位感知 Viterbi + GuitarSet 拟合权重\n真值弦一致率 0.819"),
        ("和声正确", "调性 / 段落 / 和弦分析\n驱动 L5 低音与织体生成"),
    ]
    for i, (t, d) in enumerate(cards):
        x = 36 + i * 133
        page.draw_rect(pymupdf.Rect(x, y + 18, x + 123, y + 104),
                       color=LINE, fill=(1, 1, 1), overlay=True, width=0.8)
        p((x + 9, y + 36), t, fontname="cnb", fontsize=9.5, color=INK)
        box(pymupdf.Rect(x + 9, y + 52, x + 116, y + 99), d,
            fontname="cn", fontsize=7.4, lineheight=1.4, color=MUTED)

    y = 328
    p((36, y), "实测：把节拍网格从八分改成十六分（6 首 GuitarSet 端到端 A/B）",
      fontname="cnb", fontsize=11, color=ACCENT)
    cols = [("指标", 36), ("八分网格", 300), ("十六分网格（现默认）", 432)]
    for t, x in cols:
        p((x, y + 24), t, fontname="cnb", fontsize=8.6, color=MUTED)
    page.draw_line((36, y + 30), (559, y + 30), color=LINE, width=0.8)
    metrics = [
        ("音准 F1", f"{S2['mean_f1']:.3f}", f"{S4['mean_f1']:.3f}"),
        ("指法正确音数", str(S2["total_fingering_correct"]),
         str(S4["total_fingering_correct"])),
        ("onset 中位误差", f"{S2['mean_onset_err_ms']:.1f} ms",
         f"{S4['mean_onset_err_ms']:.1f} ms"),
    ]
    for i, (a, b, c) in enumerate(metrics):
        ry = y + 44 + i * 22
        if i % 2 == 0:
            page.draw_rect(pymupdf.Rect(36, ry - 13, 559, ry + 9),
                           color=None, fill=BG, overlay=True)
        p((36, ry), a, fontname="cn", fontsize=9.5, color=INK)
        p((300, ry), b, fontname="cn", fontsize=9.5, color=MUTED)
        p((432, ry), c, fontname="cnb", fontsize=9.5, color=GREEN)
    box(pymupdf.Rect(36, y + 118, 559, y + 158),
        "注：指法「比率」会随匹配池变大而假性下降，故同时报告绝对正确音数。"
        "A/B 每首复用同一份转写缓存，只有网格分辨率一个变量。",
        fontname="cn", fontsize=8, color=MUTED)

    y = 512
    p((36, y), "技术管线（9 层，纯 Python + 本地模型）", fontname="cnb",
      fontsize=11, color=ACCENT)
    box(pymupdf.Rect(36, y + 20, 559, y + 96),
        "L1 预处理 → L2 demucs 分离 → L3 MuScriptor 转写 → L4 乐理/beat_this "
        "→ L4.5 网格量化 → L5 编曲 → L6 把位感知 Viterbi 指法 → L7 量化 → "
        "L8 GP5 / MusicXML / MuseScore PDF / 试听 → L9 Web UI。"
        "可选接入 cstr/tab-labeler ONNX 打分器（CC BY 4.0）。",
        fontname="cn", fontsize=9.4, lineheight=1.5, color=INK)

    y = 626
    p((36, y), "现场路演", fontname="cnb", fontsize=11, color=ACCENT)
    box(pymupdf.Rect(36, y + 18, 559, y + 92),
        "用 Resonote 从音频直出的《Bossa Nova in E-flat》指弹谱，"
        "现场弹奏并对照网页演示：音频 → 谱面 → 试听 → Guitar Pro 导出闭环。"
        "谱面为消费者级六线谱，含和弦标记与拨弦指法。",
        fontname="cn", fontsize=9.6, lineheight=1.5, color=INK)

    page.draw_line((36, 782), (559, 782), color=LINE, width=0.8)
    p((36, 798), "谱例音频来自 GuitarSet (Xi et al., ISMIR 2018), CC BY 4.0；"
      "谱面与试听由 Resonote 自动生成。", fontname="cn", fontsize=7.6,
      color=MUTED)

    # msyh.ttc is ~18 MB; embedding it whole would blow past the form's 10 MB
    # cap. Subsetting keeps only the glyphs actually used (22 MB -> 0.17 MB).
    doc.subset_fonts()
    path = os.path.join(OUT, "onepager.pdf")
    doc.save(path, deflate=True, garbage=4)
    print(f"wrote {path} ({os.path.getsize(path)/1024:.1f} KB)")
    return path


def make_showcase():
    """Self-contained static site: index.html + copied assets."""
    os.makedirs(SITE, exist_ok=True)
    import shutil

    for name in ("roadshow.wav", "roadshow.pdf", "roadshow.gp5"):
        src = os.path.join(OUT, name)
        if os.path.exists(src):
            shutil.copy2(src, os.path.join(SITE, name))

    # high-res score preview for the page
    d = pymupdf.open(os.path.join(OUT, "roadshow.pdf"))
    pix = d[0].get_pixmap(dpi=150)
    pix.save(os.path.join(SITE, "score.png"))

    html = """<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Resonote — 音频到指弹吉他谱</title>
<style>
:root{--bg:#0d1117;--card:#151b24;--ink:#e6edf3;--mut:#8b949e;
--acc:#58a6ff;--ok:#3fb950;--line:#30363d}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);
font:15px/1.7 -apple-system,BlinkMacSystemFont,"Segoe UI","Microsoft YaHei",sans-serif}
.wrap{max-width:920px;margin:0 auto;padding:48px 22px 80px}
h1{font-size:38px;margin:0 0 8px;letter-spacing:-.5px}
h1 span{color:var(--acc)}
.lead{color:var(--mut);font-size:17px;margin:0 0 34px}
h2{font-size:19px;margin:38px 0 14px;padding-left:11px;border-left:3px solid var(--acc)}
.card{background:var(--card);border:1px solid var(--line);border-radius:12px;
padding:20px 22px;margin:14px 0}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:14px}
.stat b{display:block;font-size:28px;color:var(--ok);line-height:1.2}
.stat span{color:var(--mut);font-size:13px}
audio{width:100%;margin:6px 0}
img{width:100%;border-radius:8px;border:1px solid var(--line);background:#fff}
a{color:var(--acc);text-decoration:none}
a:hover{text-decoration:underline}
.btn{display:inline-block;padding:9px 16px;border:1px solid var(--acc);
border-radius:8px;margin:8px 8px 0 0;font-weight:600}
code{background:#21262d;padding:2px 6px;border-radius:5px;color:#79c0ff}
.foot{color:var(--mut);font-size:12px;margin-top:44px;border-top:1px solid var(--line);padding-top:16px}
</style></head><body><div class="wrap">
<h1>Resonote <span>· 音频到指弹吉他谱</span></h1>
<p class="lead">给一段旋律，自动生成可弹、可听、可导出的 Guitar Pro 六线谱。全流程无需人工画谱。</p>

<div class="grid">
<div class="card stat"><b>0.753</b><span>音准 note F1（GuitarSet 6 首）</span></div>
<div class="card stat"><b>31.6 ms</b><span>onset 中位误差</span></div>
<div class="card stat"><b>0.819</b><span>真值音符指法一致率</span></div>
</div>

<h2>听一下：Resonote 直出的谱面试听</h2>
<div class="card">
<p style="margin:0 0 10px;color:var(--mut)">《Bossa Nova in E-flat》— 音频输入后由管线自动编曲、指法、渲染</p>
<audio controls preload="metadata" src="roadshow.wav"></audio>
</div>

<h2>谱面长这样</h2>
<div class="card"><img src="score.png" alt="Resonote 自动生成的六线谱"></div>

<h2>下载</h2>
<div class="card">
<a class="btn" href="roadshow.pdf">PDF 曲谱</a>
<a class="btn" href="roadshow.gp5">Guitar Pro 5</a>
<a class="btn" href="roadshow.wav">试听音频</a>
</div>

<h2>它是怎么做到的</h2>
<div class="card">
9 层管线：预处理 → demucs 分离 → MuScriptor 转写 → 乐理/beat_this 拍点 →
网格量化 → 编曲 → <b>把位感知 Viterbi 指法</b> → 量化 → GP5 / MusicXML /
MuseScore PDF / 试听 / Web UI。<br><br>
指法层在 GuitarSet 真值音符上达到 <b>0.819</b> 弦一致率（旧逐音 DP 为 0.611）；
节拍网格分辨率经 6 首端到端 A/B 从八分改为十六分，音准 F1 由 0.657 提升到 0.753。
</div>

<div class="foot">谱例音频来自 GuitarSet (Xi et al., ISMIR 2018), CC BY 4.0。
谱面、指法与试听由 Resonote 自动生成。项目开源于 github.com/deyu-deng/Resonote。</div>
</div></body></html>"""
    path = os.path.join(SITE, "index.html")
    with open(path, "w", encoding="utf-8") as f:
        f.write(html)
    print(f"wrote {path}")
    for f in sorted(os.listdir(SITE)):
        print(f"  {f:20s} {os.path.getsize(os.path.join(SITE,f))/1024:9.1f} KB")
    return path


if __name__ == "__main__":
    make_handout()
    make_showcase()
