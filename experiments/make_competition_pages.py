"""Generate the competition handout (one-page A4 PDF) and self-contained 3D showcase HTML.

Builds:
  1. One-page competition intro PDF (``output/showcase/Resonote-一页纸作品介绍.pdf``
     and ``output/roadshow/onepager.pdf``) with font subsetting (< 500 KB).
  2. Single self-contained 3D showcase HTML (``output/showcase/index.html`` and
     ``output/showcase/resonote-competition.html``) with Three.js + pre-baked
     songs + MuseScore publication PDFs embedded.

Usage
-----
    python experiments/make_competition_pages.py
"""

import json
import os
import re
import shutil

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "output", "roadshow")
PREP = os.path.join(ROOT, "output", "prep")
SITE = os.path.join(ROOT, "output", "showcase")

SONG_ORDER = ("melody", "qingtian", "aiaiai", "zebra", "yuxia", "opend")

FONT_CANDIDATES = [
    ("C:/Windows/Fonts/msyh.ttc", "C:/Windows/Fonts/msyhbd.ttc"),
    ("/System/Library/Fonts/STHeiti Light.ttc", "/System/Library/Fonts/STHeiti Medium.ttc"),
    ("/System/Library/Fonts/Hiragino Sans GB.ttc", "/System/Library/Fonts/Hiragino Sans GB.ttc"),
]


def _pick_fonts():
    for reg, bold in FONT_CANDIDATES:
        if os.path.exists(reg) and os.path.exists(bold):
            return reg, bold
    return None, None


def _hex(rgb):
    return tuple(c / 255.0 for c in rgb)


INK = _hex((18, 19, 23))
MUTED = _hex((92, 96, 108))
ACCENT = _hex((36, 71, 255))
PINK = _hex((229, 25, 111))
MINT = _hex((0, 156, 132))
BG = _hex((245, 246, 250))
LINE = _hex((218, 222, 232))


def make_handout():
    """One-page A4 PDF, well under the form's 10 MB cap."""
    import subprocess
    os.makedirs(OUT, exist_ok=True)
    os.makedirs(SITE, exist_ok=True)
    ab = json.load(open(os.path.join(ROOT, "experiments", "subdivision_ab.json"),
                        encoding="utf-8"))["summary"]
    s2, s4 = ab["2"], ab["4"]

    chrome = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
    if os.path.exists(chrome):
        html_p = os.path.join(OUT, "onepager.html")
        pdf_p = os.path.join(OUT, "onepager.pdf")
        site_pdf = os.path.join(SITE, "Resonote-一页纸作品介绍.pdf")
        onepager_html = f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<style>
@page {{ size: A4; margin: 0; }}
* {{ box-sizing: border-box; }}
body {{ margin: 0; width: 210mm; height: 297mm; padding: 14mm 15mm; font-family: -apple-system, "PingFang SC", "Hiragino Sans GB", sans-serif; color: #121317; background: #fff; font-size: 9.5pt; line-height: 1.5; }}
.hdr {{ background: #121317; color: #fff; padding: 14pt 18pt; border-bottom: 4pt solid #2447ff; display: flex; justify-content: space-between; align-items: flex-end; margin-bottom: 14pt; }}
.hdr h1 {{ margin: 0; font-size: 22pt; letter-spacing: -0.03em; }}
.hdr p {{ margin: 3pt 0 0; font-size: 9pt; color: #c4cce0; }}
.hdr .tag {{ font-size: 8.5pt; color: #7ba3ff; font-weight: 700; }}
h2 {{ font-size: 10.5pt; color: #2447ff; margin: 12pt 0 6pt; font-weight: 800; letter-spacing: 0.02em; }}
.lead {{ margin: 0; font-size: 9.6pt; }}
.cards {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 8pt; }}
.card {{ background: #f5f6fa; border: 0.8pt solid #dadde8; padding: 8pt 9pt; border-radius: 4pt; }}
.card h3 {{ margin: 0 0 4pt; font-size: 9.5pt; }}
.card p {{ margin: 0; font-size: 7.8pt; color: #5c606c; line-height: 1.42; }}
.pipe {{ background: #f5f6fa; border-left: 3pt solid #2447ff; padding: 8pt 11pt; font-size: 9pt; }}
table {{ width: 100%; border-collapse: collapse; font-size: 9pt; }}
th, td {{ text-align: left; padding: 5pt 8pt; border-bottom: 0.6pt solid #dadde8; }}
th {{ color: #5c606c; font-size: 8.2pt; }}
.win {{ color: #009c84; font-weight: 800; }}
ul {{ margin: 4pt 0 0; padding-left: 14pt; font-size: 9pt; }}
li {{ margin-bottom: 4pt; }}
.foot {{ margin-top: 14pt; padding-top: 8pt; border-top: 0.6pt solid #dadde8; font-size: 7.8pt; color: #5c606c; display: flex; justify-content: space-between; }}
</style></head><body>
<div class="hdr">
  <div><h1>RESONOTE</h1><p>把听见的心动旋律，写成指尖可触的乐谱 · 音频 / MIDI / 谱图 → 出版级乐谱</p></div>
  <div class="tag">千问Go! · 浙江大学专场</div>
</div>
<h2>01 · 从“听见”到“弹响”的距离</h2>
<p class="lead">很多人心里都有一首想亲手弹出来的歌，却常被复杂的和声与把位挡在门外；传统 AI 转谱也往往只给出一串冰冷的 MIDI 音符或无法落指的草稿。Resonote 希望弥合技术与琴弦之间的最后一步——让机器不仅听懂旋律与情绪，更像一位懂吉他手虎口与指腹的编曲伙伴，把任意音频、MIDI 与曲谱图像直接化作能拿起来弹的 Guitar Pro 工程、MuseScore 出版级 PDF、钢琴大谱表、简谱与弹唱谱。</p>
<h2>02 · 「能弹」的四项温度与尺度</h2>
<div class="cards">
  <div class="card"><h3>听清旋律</h3><p>MuScriptor + Basic-Pitch 双后端多音高转写，留住人声与主线呼吸（GuitarSet F1 0.753）</p></div>
  <div class="card"><h3>踩准脉搏</h3><p>beat_this 重拍追踪与破损网格重建，1/16 细粒度对齐律动（onset 误差 31.6 ms）</p></div>
  <div class="card"><h3>顺手把位</h3><p>把位感知 Viterbi HMM，约束手跨≤5品与零同弦碰撞（真值弦一致率 0.819）</p></div>
  <div class="card"><h3>懂得留白</h3><p>主旋律 + 低音 + 少量和声点缀的减法美学，四谱同 IR 无损投影</p></div>
</div>
<h2>03 · 九层计算音乐学管线</h2>
<div class="pipe"><b>L1</b> 预处理 → <b>L2</b> HTDemucs 混合时频域音源分离 → <b>L3</b> MuScriptor 多乐器 AMT 转写 → <b>L4</b> beat_this 重拍与色度和弦分析 → <b>L4.5</b> 十六分网格量化 → <b>L5</b> 声部角色分配与声部进行（规则 / LLM 裁决）→ <b>L6</b> 把位感知 Viterbi 指法求解 → <b>L6.5</b> 击勾滑弦推断 → <b>L8</b> GP5 / MusicXML / MuseScore 出版级 PDF / 简谱 / 弹唱谱同源导出。</div>
<h2>04 · 消融实测：节拍网格细分（6 首 GuitarSet 端到端 A/B）</h2>
<table>
  <thead><tr><th>评测指标</th><th>八分网格</th><th>十六分网格（现默认）</th></tr></thead>
  <tbody>
    <tr><td>音准 Note F1</td><td>{s2['mean_f1']:.3f}</td><td class="win">{s4['mean_f1']:.3f}</td></tr>
    <tr><td>指法正确绝对音数</td><td>{s2['total_fingering_correct']}</td><td class="win">{s4['total_fingering_correct']}</td></tr>
    <tr><td>Onset 中位误差</td><td>{s2['mean_onset_err_ms']:.1f} ms</td><td class="win">{s4['mean_onset_err_ms']:.1f} ms</td></tr>
  </tbody>
</table>
<h2>05 · 3D 交互体验与现场路演</h2>
<ul>
  <li><b>有温度的 3D 工坊</b>：基于 Three.js 打造的极简白瓷 3D 舞台，让 AI 作曲匠「Noto」通过自然对话与用户共同选定风格与谱型，在悬浮六弦琴颈与粒子律动中完成谱曲交付。</li>
  <li><b>开箱即弹的曲库</b>：内置多首华语流行、民谣与指弹小品示例，全部经由真实管线演算并内嵌 MuseScore 出版级 PDF，离线即可试听、翻谱与带走。</li>
  <li><b>29 日线下路演</b>：我们将带着一把吉他来到现场，照着 Resonote 自动生成的指弹谱即席弹奏一曲——让技术最终回归音乐本身。</li>
</ul>
<div class="foot"><span>RESONOTE · 让每一段旋律，长出能弹的谱</span><span>github.com/deyu-deng/Resonote</span></div>
</body></html>"""
        with open(html_p, "w", encoding="utf-8") as f:
            f.write(onepager_html)
        subprocess.run([
            chrome, "--headless", "--disable-gpu", "--no-pdf-header-footer",
            f"--print-to-pdf={pdf_p}", f"file://{html_p}"
        ], capture_output=True, timeout=30)
        if os.path.exists(pdf_p) and os.path.getsize(pdf_p) > 0:
            shutil.copy2(pdf_p, site_pdf)
            print(f"wrote {site_pdf} ({os.path.getsize(site_pdf)/1024:.1f} KB)")
            return site_pdf
    print("[handout] skipped")
    return None


def _load_prebaked_songs():
    songs = []
    if not os.path.isdir(PREP):
        return songs
    seen = set()
    for slug in SONG_ORDER:
        p = os.path.join(PREP, f"{slug}.json")
        if os.path.exists(p):
            songs.append(json.load(open(p, encoding="utf-8")))
            seen.add(slug)
    for fn in sorted(os.listdir(PREP)):
        if fn.endswith(".json") and fn[:-5] not in seen:
            songs.append(json.load(open(os.path.join(PREP, fn), encoding="utf-8")))
    return songs


def _replace_marker(html: str, name: str, body: str) -> str:
    pattern = re.compile(
        rf"/\*\s*__{name}_START__\s*\*/.*?/\*\s*__{name}_END__\s*\*/",
        re.DOTALL,
    )
    if not pattern.search(html):
        raise SystemExit(f"marker __{name}__ missing in showcase/index.html")
    return pattern.sub(lambda _m: body, html, count=1)


def make_showcase():
    """Assemble the single-file self-contained 3D showcase HTML."""
    os.makedirs(SITE, exist_ok=True)
    source = os.path.join(ROOT, "showcase", "index.html")
    if not os.path.exists(source):
        raise SystemExit(f"missing authoritative page source: {source}")

    html = open(source, encoding="utf-8").read()

    three_path = os.path.join(PREP, "three.iife.min.js")
    if os.path.exists(three_path):
        three_js = open(three_path, encoding="utf-8").read().replace("</script>", "<\\/script>")
        html = _replace_marker(
            html,
            "RESONOTE_THREE",
            f"/* __RESONOTE_THREE_START__ */\n{three_js}\n/* __RESONOTE_THREE_END__ */",
        )

    songs = _load_prebaked_songs()
    if songs:
        payload = json.dumps(songs, ensure_ascii=False).replace("</", "<\\/")
        html = _replace_marker(
            html,
            "RESONOTE_BUNDLE",
            f"/* __RESONOTE_BUNDLE_START__ */\nwindow.RESONOTE_BUNDLE = {payload};\n/* __RESONOTE_BUNDLE_END__ */",
        )

    index_path = os.path.join(SITE, "index.html")
    comp_path = os.path.join(SITE, "resonote-competition.html")
    with open(index_path, "w", encoding="utf-8") as f:
        f.write(html)
    shutil.copy2(index_path, comp_path)

    print(f"wrote {comp_path} ({os.path.getsize(comp_path)/1024:.1f} KB, {len(songs)} pre-baked songs)")
    return comp_path


if __name__ == "__main__":
    make_handout()
    make_showcase()
