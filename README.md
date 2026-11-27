# Resonote

把一首歌（音频 / MIDI）或一份现成谱子，自动转成**能弹的指弹吉他谱**。

- **输入**：mp3/wav 音频、MIDI、Guitar Pro 3/4/5（.gp3/.gp4/.gp5/.gtp）、ASCII 文本谱（.txt/.tab）
- **输出**：`.gp5`（编辑）、`.musicxml`（标准交换）、MIDI、WAV 试听、HTML 预览、PDF（出版级）
- **核心思路**：好谱子是**减法**——分离出主旋律 + 低音支撑 + 少量和声点缀，而不是复刻整曲音频
- 测试：**348 个**（`pytest tests/`）——Windows 端实测全绿
- **eval**：`experiments/eval_guitarset.py` 拿 GuitarSet（CC BY 4.0，真实木吉他 + 每音的弦/品标注）打真实分，基线见 `experiments/guitarset_baseline.json`

---

## 1. 快速开始

```bash
# 环境：mac 侧用 Python 3.11（basic_pitch 在 mac 绑 tensorflow-macos<2.15.1，见 §8）
# Windows 侧 3.12 已实测全绿
python -m venv .venv
uv pip install --python .venv -r requirements.txt   # 或 .venv 里的 pip install -r requirements.txt

# 解释器路径按平台不同：mac/linux = .venv/bin/python，Windows = .venv\Scripts\python.exe
# 下文一律记作 $PY
.venv/bin/python -m pytest tests/ -q               # Windows: .venv\Scripts\python.exe -m pytest tests/ -q

# 最小冒烟：内置样例旋律，不依赖音频模型
.venv/bin/python main.py --demo -o out.gp5 --html out.html

# 真歌：第一次慢（转写 2.35× 实时），之后把转写缓存下来，改编配就是几秒
.venv/bin/python main.py song.mp3 -o song.gp5 --pdf song.pdf \
    --report song.md --notes-cache song.notes.json
.venv/bin/python main.py song.mp3 -o simpler.gp5 --instruction "简单一点" \
    --notes-cache song.notes.json      # 这次不重新转写

# 批量：一次喂一整个文件夹，失败不中断，最后给汇总；-o 接目录，
# 每个谱子按音频名命名。转写缓存也按文件拆开（--notes-cache 当目录用）
.venv/bin/python main.py songs/*.mp3 -o outdir/ --notes-cache cache/
# 末尾打印：  [batch] 12 ok, 1 failed, 540s total   进程退出码 1（有失败）
# 失败的那个单独列出，成功的照样落盘，不会拖垮后面九首
```

跑起来会打印阶段和计时（终端里原地刷新，管道里一行一个事件）：

```
  transcribing 3:41  ✓
  analysing 0:02  ✓
  arranging 0:01  ✓
  writing 0:04  ✓
  done in 3:48
```

没有这一行字的时候，一首歌十分钟不吭声，用户会以为卡死然后 Ctrl-C。

### 双机开发（mac + Windows 同一份 checkout）

git 是唯一同步通道，**任何东西都不要从一台拷到另一台**。下面这些本来就是各自一份、已被 gitignore：

| 资产 | 规则 |
|---|---|
| `.venv/` | 每台机器自己 `python -m venv` 建。**拷贝 venv 会带来断链解释器和整包重装问题**（曾把 mac 的 `.venv` 拷进 Windows 项目目录，直接跑不起来） |
| `.env` | 每台自己配；密钥不走 git |
| `fixtures/` | 版权资产，不走 git。mac 侧是指向云盘的软链，Windows 侧要自建同名结构；测得的 BPM/调性等**元数据**记在 `fixtures/manifest.json` |
| `runs/` | 产物按日期归档，不走 git |
| MuseScore / FluidSynth / node | 外部工具，路径按机器不同 → 用 `RESONOTE_MSCORE`、`RESONOTE_SOUNDFONT` 指过去，找不到时代码会静默降级并打印用的是哪个 |

常用命令：

```bash
# 音频 → 指弹谱（全链路：分离 → 转写 → 乐理 → 编曲 → 指法 → 导出）
# --pdf 装了 MuseScore 就走它出出版级排版，否则退回自写 writer（会打印用的是哪个）
$PY main.py "歌.mp3" -o out.gp5 --pdf out.pdf --html out.html \
    --midi out.mid --wav out.wav --musicxml out.musicxml

# 现成谱子（GP5 / 文本谱）→ 重新导出，**保留原作者指法，不重新编配**
$PY main.py song.gp5 -o mine.gp5 --pdf mine.pdf

# LLM 参与编曲判断（需 .env 配置，见 §4）
$PY main.py song.mid -o out.gp5 \
    --instruction "突出主旋律，和声点缀少而精，整体简单一些" --llm

# Web 界面（浏览器打开 http://127.0.0.1:8000）
$PY web_server.py --port 8000
```

### 对外展示页（比赛 / 路演用的静态站）

> **要改展示页，只改 `showcase/index.html`——它是唯一权威源，已在 git 中。**

`showcase/index.html` 是纯静态单文件（内联 CSS/JS，零 CDN、零后端），瑞士网格 +
多巴胺配色。生成脚本 `experiments/make_competition_pages.py` 会把它复制到
`output/showcase/` 并放入生成的谱面/音频/四种记谱法文件，那个目录才是部署产物。
所以：**改源文件 → 跑生成脚本 → 发布 `output/showcase/`**。别直接编辑 `output/` 里的副本，
下次生成会被覆盖。四种谱子里的简谱/弹唱谱是 `scores.py` 生成的，谱面内容是产物、不是源。

页面里的 `00 / STUDIO` 是**上传工作台**（评委可上传自己的音频/现成谱、选风格与谱种）：
静态页只负责界面，请求发到 `web_server.py`。部署形态：
```bash
# 国内服务器上跑后端（0.0.0.0 对外开放）
$PY web_server.py --port 8000 --host 0.0.0.0
# 静态站 output/showcase/ 扔到任意静态托管；页面“API 地址”填 https://服务器/api
```
`POST /api/arrange` 一次返回四种记谱法（gp5 + piano/jianpu/chordsheet）+ MIDI/WAV，
`GET /api/demo` 用内置样例。已支持 CORS 预检，跨域可用。**图片上传仅作参考预览，
不生成谱子**（项目无 OMR）。

---

## 2. 架构：9 层管线

`pipeline.py` 是唯一编排入口（CLI 与 web 共用）：

| 层 | 职责 | 模块 | 依赖的开源库 |
|---|---|---|---|
| L2 | 音源分离（人声/贝斯/其他/鼓） | `separate.py` | **demucs** (MIT) |
| L3 | 音频→音符（AMT 转写） | `transcribe.py` | **MuScriptor medium**（CC BY-NC-4.0，默认）+ **basic-pitch** (Apache-2.0) 兜底 |
| L4 | 乐理：节拍/和弦/调性/段落 | `analysis.py` + `beats.py` | librosa (ISC)、**beat_this** (MIT，拍点/重拍) |
| L5 | 编曲引擎：角色分配/voicing/**判断层** | `arrangement.py` | 自研 + LLM（MiniMax，OpenAI 兼容协议） |
| L6 | 指法：Viterbi 选(手位, 弦)，权重在 GuitarSet 上拟合 | `fingering.py`（+ `arrange.py` 收尾） | 自研 |
| L6.5 | **技法推断**（击勾弦/滑音） | `technique.py` | 自研（保守规则，可 `--no-techniques` 关） |
| L7 | 量化：onset/duration 吸附到节拍网格 | `quantize.py` | 自研 |
| L8 | 导出 GP5 / MusicXML / MIDI / WAV / PDF | 见下 | **pyguitarpro** (LGPL)、**pretty_midi** (MIT)、alphaTab (MPL-2.0)、**MuseScore Studio** (GPL，外部进程，PDF + 试听) |
| L9 | Web UI（stdlib http.server + 静态页） | `web_server.py` + `web/` | 自写 SVG 六线谱 |

**设计原则：能用成熟开源就不自研。** 自研的只有三块：L4 乐理、L5/L6 编曲与指法（产品差异化核心，无成熟开源方案）、各格式的导出 writer。

**两条入口路径**（都在 `pipeline.py`）：
- `run()` — 音频 → 9 层全走 → 编曲导出
- `run_import()` — 现成谱（GP3/4/5、ASCII 文本谱）→ 再导出，**跳过 L1–L7，保留原作者指法**（现成谱是 ground truth，不重新编配）

---

## 3. 输入 / 输出格式

### 输入

| 格式 | 支持 | 说明 |
|---|---|---|
| `.mid/.midi` | ✅ | pretty_midi 直读 |
| `.mp3/.wav` | ✅ | basic-pitch 转写；开分离后走 demucs |
| `.gp3/.gp4/.gp5/.gtp` | ✅ | **保留原作者指法与调弦**，跳过 L1-L7 不重新编配 |
| `.txt/.tab`（ASCII 谱） | ✅ | 自动识别调弦（含 DADGAD/Drop D）、两种行序、BOM/CRLF |
| 图片谱（OMR） | 🔶 原型 | `experiments/omr/`，谱线检测已 100%，符号识别 ~80% |
| MusicXML / `.gpx` / `.gp` | ❌ | 未写导入（`.gp` 可经 alphaTab 从 GP5 转出，见 `experiments/gp5_to_gp7.mjs`） |

**注意**：GP5 ≠ 过时。Guitar Pro 8 原生向下兼容打开 .gp3/4/5，GP5 是 tab 生态兼容面最广的格式；需要 GP7/8 的 `.gp` 时用 alphaTab 的 `Gp7Exporter` 转换（已验证）。

### 输出

| 格式 | 用途 | 生成器 |
|---|---|---|
| `.gp5` | 编辑（Guitar Pro/TuxGuitar/MuseScore 全兼容） | pyguitarpro |
| `.musicxml` | 标准交换，出版级渲染用 MuseScore 打开 | 自写（语法按官方教程逐条核对，alphaTab 独立验证过） |
| `.pdf` | 打印对照（**出版级**） | **MuseScore Studio 无头排版**；没装则降级自写 `tab_pdf`（会打印用的是哪个） |
| `.mid` / `.wav` | 试听 | pretty_midi / **MuseScore 渲染（真吉他音色）**；都没装则降级 Karplus-Strong |
| `.html` | 浏览器预览：ASCII 六线谱 + 逐音表 + 试听 | 自写（**不是** alphaTab） |
| `.md` 报告 | 打印前该看哪儿：左手按不出的地方、高把位、逐条技法核对 | `report.py` |

调弦全链路保留：DADGAD、Drop D 等非标准调弦从输入贯穿到 GP5/MusicXML/PDF。

### 谱面上标了什么

「能弹」不等于「谱子好看」，而指弹谱和普通六线谱的区别就在标记上。现在每一版产物都带：

| 标记 | 来源 | 写在哪儿 | PDF 上看得见吗 |
|---|---|---|---|
| **右手 p / i / m / a** | `fingering.PLUCK`，由音符落在哪根弦决定（6/5→p，3→i，2→m，1→a） | GP5 `rightHandFinger`；MusicXML `<right-hand>` | ❌ MuseScore 不画 |
| **左手 1-4** | 解码出的手位（同把位内最低品是食指） | GP5 `leftHandFinger`；MusicXML `<fingering>` | ✅ 每拍最多印一个 |
| **击弦 H / 勾弦 P** | `technique.py`：同弦、前后紧接、差一个半音；方向决定是哪一个 | GP5 `hammer`；MusicXML `<hammer-on>`/`<pull-off>` **+ `<slur>` 对** | ✅ 画成连音弧 |
| **滑音 slide** | 同弦、差 3-5 品、前一个音够短、两端都不是空弦、前后紧接 | GP5 `slides`；MusicXML `<slide>` **+ `<glissando>` 对** | ✅ 画成滑音线 |

**PDF 的能力边界（实测，不是推测）**：

| 技法 | MuseScore 画得出 | 我们推断得出 | 结论 |
|---|---|---|---|
| 击勾弦、滑音 | ✅ slur / glissando | ✅ | **已上谱** |
| 泛音 | ✅ 小圆圈 | ❌ 与「同品的按弦音」在记谱上无法区分 | 需要音频证据 |
| 闷音 P.M. | ✅ 文字标注 | ❌ 需要右手信息 | 需要音频证据 |
| 揉弦 | ❌ `<wavy-line>` 不导入 | ❌ 需要音高曲线 | 两条路都不通 |
| 推弦 | ❌ `<bend>` 不画 | ❌ 需要音高曲线 | 两条路都不通 |

所以「更多技法」现在的瓶颈**不在排版，在推断**：能画的还有泛音和闷音，但要先把它们从音频里听出来（或让用户自己标）。揉弦和推弦连排版器都不支持，只能走自写排版（`tab_pdf`）或换 LilyPond。

**故意不标的**：推弦、闷音、揉弦、泛音、装饰音。它们需要音高曲线或右手信息，而转写已经把音高曲线压成了离散音符——按规则硬标等于在谱上写错指令，比不写更糟。`--no-techniques` 可整体关掉技法推断。

**实测密度**（《Melody》，1992 音）：**124 个技法标记，6.2%** —— 击弦 39 / 勾弦 34 / 滑音 51，大约每 16 个音一个；右手 p/i/m/a 覆盖全部 1992 个音，左手 1-4 覆盖 1666 个按弦音。第一版规则标出了 239 个（12%），其中 162 个是滑音——两个条件都太松，而且**测试全绿**，是看着产物才发现：2 品级进是换指不是滑音，"间隔一个八分"的连奏其实是独立拨弦。

两个坑（都已踩过）：① 指法必须在**所有位置调整之后**重算——`enforce_playability` 和 `_resolve_string_collisions` 都会换弦，用旧弦上的指法就是印在纸上的错指令；② 延长音（tie）不重复印指法，否则一个音拖四拍会印四遍。

### 出谱报告（`--report`）

其它产物回答"这谱子听起来是什么"，报告回答"**我弹的时候会卡在哪**"。对一份要自己弹的谱子，后一个问题更实际：

```bash
$PY main.py song.mp3 -o song.gp5 --report song.md
```

报告里三样东西：

1. **左手按不过来的地方**——同时发声的音跨 6 品以上的每一处，带时间、小节、跨距和具体音。系统已经试过换弦、试过减掉装饰音，剩下的**不自动删音**：删哪个是音乐决定，交给你。
2. **高把位**（≥12 品）和**同时拨弦超过 4 个**的地方。
3. **逐条技法标记**——每一个都是推断的，标错了直接删。

它刻意不给"评分"。评分是编出来的，能说准的是"这一处手够不着"，那就只说这个。

---

### 要拿产出去卖，先看这两条

这条和"发布软件"是两件不同的事：**不发布软件、只卖生成的谱子，仍然是一次商业使用**，而它撞上两道墙——一道我们能解，一道解不了。

**第一道：模型权重。** MuScriptor 代码 MIT、**权重 CC BY-NC-4.0**。拿它的输出去卖，就是在商业使用这些权重，NC 不允许。所以出商用谱要加一个开关：

```bash
$PY main.py song.mp3 --commercial -o song.gp5   # = RESONOTE_COMMERCIAL=1
```

它会把 `auto` 换成 Basic-Pitch（Apache-2.0），并拒绝显式指定 MuScriptor。**代价是实测过的**，同一首《Melody》：

| | MuScriptor（禁商用） | Basic-Pitch（Apache-2.0） |
|---|---|---|
| 全曲耗时 | 8-10 分钟 | **50 秒** |
| 音数 | 1997 | 1570 |
| 跨度均值 | 2.1 | 2.8 |
| 超 5 品占比 | **2%** | **10%** |
| 最大同时音 | 4 | 5 |
| GuitarSet overall F1 | 0.722 | 0.640 |

有意思的是速度差 12 倍：批量出谱时这一条可能比 F1 更值钱——商用档一小时能过十几首，禁商用档一小时六首。

链路其余部分的许可都是干净的：demucs MIT、beat_this **MIT（代码和权重都是）**、Basic-Pitch Apache-2.0、librosa ISC、pyguitarpro LGPL（只影响分发软件，不影响产出）。MuseScore 是 GPL，但拿它排版不改变产出的版权归属。

**第二道：歌本身的版权。** 把一首流行歌做成六线谱去卖，是在制作并发行**改编作品**，需要词曲权利人的改编权 + 复制发行权（国内走音著协/出版社）。这条和用不用 AI 无关，AI 只是让侵权变得更快。可行的三条路，按风险从低到高：

1. **公版曲目**：作者逝世满 50 年、或超过保护期的作品（古典、民歌、大量老歌）。零版权风险，可以立刻卖，缺点是需求也小。
2. **拿授权**：单曲或打包找出版社/音著协。适合验证过需求之后再做量。
3. **卖服务不卖谱**：客户提供他们自己有权使用的音频（自己弹的、已授权的），你交付定制扒谱。风险性质不同，但仍然不是免责。

**最后一句商业现实**：免费谱满地都是，付费的前提是"明显比免费的好"。以现在 2% 超 5 品、技法 6.2% 的水平，它是**一份很好的初稿**，不是成品。真正能卖的是"把三小时的活压到四十分钟"——你卖的是省下来的时间，价格锚点是人工扒谱，不是 9.9 元一份的谱。

---

## 4. LLM 判断层

L5 编曲引擎有一个判断层，规则版永远可用，LLM 版按指令做出**可解释**的编曲决策。

**配置**（项目根 `.env`，已 gitignore，绝不提交）：

```
RESONOTE_LLM_API_KEY=...
RESONOTE_LLM_BASE_URL=https://api.minimaxi.com/v1
RESONOTE_LLM_MODEL=MiniMax-Text-01
```

当前 provider 是 MiniMax。两个坑：
- 端点必须 `api.minimaxi.com/v1`（`.io` 是国际站，CN key 会 401）
- 不支持 `response_format=json_object`，且返回常包 ```json 围栏 → 代码已适配

**行为**：`--instruction` 非空且配置了 key → 自动走 LLM；`--llm` 强制；否则走规则层。LLM 挂掉/返回坏 JSON 时**不崩**，回退规则层并在判断日志写明。

**查看 LLM 的决策**：加 `--dump-intermediate DIR`，读 `DIR/arrangement.json` 的 `judgment_log`，每条 edit 都带理由，例如：

```
judged by LLM layer
LLM edit: set_density all = light（用户希望整体编配简单一些…）
LLM edit: drop harmony = 1.06（为了突出主旋律，和声应点缀少而精…）
```

> 历史坑：`.env` 曾从未被加载（`is_llm_configured()` 读的是进程环境），导致 LLM 层长期静默失效。`load_env_file()` 已在两个入口调用，**别删**。

---

## 5. 验证方法学（这个项目最重要的纪律）

**「文件生成了」≠「能弹」。** 每次交付前必须验证：

```bash
# 1. 全量测试
$PY -m pytest tests/ -q                         # 348 个

# 2. 可弹性核验（同时音数 / 品位跨度——人手只有 4-5 品）
$PY experiments/verify_playability.py [产物.gp5]   # 默认取 runs/ 下最新

# 3. L6 指法单独打分（只问"放哪根弦"，把转写误差排除在外）
$PY experiments/eval_fingering.py               # GuitarSet 120 段留出集

# 3. 独立实现交叉校验（不信 pyguitarpro 自己），gp5 / gp / musicxml / mid 通用
cd tools/alphatab && npm install              # 一次性，13MB，无传递依赖
node tools/alphatab/verify-score.mjs <产物文件>
```

**两个 reader 必须给出同一组数字。** `verify-score.mjs`（alphaTab）与
`verify_playability.py`（我们的 import 通路）从不同实现读同一份产物，若音数 /
同时音数 / 品位跨度不一致，说明其中一方的时间轴或延音链有问题——2026-09-27 就是
靠这个抓到 MusicXML 的 `<duration>` 与 `<type>` 不自洽（见 §6）。

**4. 排版出来的东西要用人眼看一遍。** 「PDF 生成了」不等于「谱是对的」：MuseScore
会把结构合法但语义错的输入渲染成空谱表或浮空数字（`staves=2` 现在就是这个状态）。
出图后转 PNG 看一眼第一页：

```bash
# $MS = 本机 MuseScore CLI。代码里已带 mac/Windows/Linux 候选路径，找不到就用
# RESONOTE_MSCORE 指过去；出图别写 /tmp，输出到当前目录即可
"$MS" -F -o preview.png <产物.gp5>
```

**5. 拿 Ground Truth 打分，不只是自比。** `experiments/eval_guitarset.py` 用 GuitarSet
（真实木吉他 + 每音的弦/品标注）测四条 done 里的音准/节奏/指法/和声：

```bash
$PY experiments/eval_guitarset.py                 # 全部样本
$PY experiments/eval_guitarset.py 00_BN1-129-Eb_solo --json out.json
```

`fixtures/` 整体 gitignore（混有版权图片），基线数字与下载方式记在
`experiments/guitarset_baseline.json`。**当前基线（2026-10-25，GuitarSet 6 文件，容差按 GT tempo 定）**：

| 指标 | basic-pitch | **MuScriptor medium**（现默认） |
|---|---|---|
| 旋律 note F1 | 0.695 | **0.705** |
| 整体 note F1 | 0.629 | **0.640** |
| 和弦标签一致率 | 0.303 | **0.318**（comp 文件 0.91） |
| 指法 string 一致率 | 0.285 | 0.304 |
| tempo ±3% 内 | 4/6 | 4/6 |

**要点**：① 指法一致率在两个后端、修复前后都是 ~0.29-0.30——差距在 L6（我们的 DP）不在 L3/L4。**M21 之后这一条已经变了一半**：把转写摘掉、只问"这些音该放哪根弦"，L6 从 0.611 提到 **0.819**（`experiments/eval_fingering.py`，120 段留出集 / 17597 音）；上表那一列是**端到端**数字，受"匹配上的音"这个子集限制，需要在有 GuitarSet 音频的机器上重测才能更新，本机只有标注没有音频，故先留旧值；② tempo 已从 3/6 修到 **4/6**：网格破损的文件（05_BN3，检出 75、真值 119、丢了一半拍）由 `beats._base_period()` 重建到 120.0，**固定容差下 note F1 0.462→0.619（+15.7）**；③ 04_Jazz1 的整数倍半速**修不了**——它的网格本身是规整的，声学上无从判别，强行判定会误伤两个原本正确的 comp 文件；④ 唯一明显回退是 03_Rock2（0.470 vs basic-pitch 0.647），密集摇滚复调是 MuScriptor 已知弱点。

**容差为什么按 GT tempo 定**：按预测 tempo 定的话，把速度听成一半的系统会得到粗一倍的网格、宽一倍的容差，于是**因为错而得分更高**——实测这会让同一文件的前后对比结论反转。

合格的《Melody》基线（分离开启）：1160 音 / 104 小节、同时最多 **4** 音（=拨弦上限）、
品位跨度平均 **3.8**、超 5 品占比 19%、0 空拍、0 同弦冲突；GP5 与 MusicXML 两条
通路读出的攻击数一致（1160）。

**M21 之后的《Melody》（MuScriptor，`--no-separate`）**：1997 音 / 123 小节、
同时最多 4 音、品位跨度平均 **2.1**、超 5 品 **2%**、12 品以上 0.3%、GP5 回读与
alphaTab 两个 reader 给出一致数字。

这里有个必须先纠正的事：**之前的"超 5 品 8%"是校验器自己算错的。** 它把空弦
（f=0）也算进 `max-min`，而空弦不占手指——空弦 E 底下弹 6、7 品是普通指弹手型，
不是八度跨距。改成只算按弦音之后，同一个文件从 8% 变成 **2%**，虚报了 3.7 倍。
`enforce_playability` 内部一直是排除空弦的，错的只是外面这个报告工具。

残余的 12 处（占 1.4%）是真按不出来，全是同一类：**一串"卷奏"音簇叠在一个还在响的长音上**，
例如 2:21.6 处 3 弦 1 品 / 4 弦 4 品 / 5 弦 2 品同时占着，A3 只能落到 6 弦 17 品。
这些不自动删音——删哪个是音乐决定——而是列进 `--report` 让人自己改。

---

## 6. 已知坑（交接必读）

1. **GP5 一拍内同弦双音 = 文件损坏**（Guitar Pro 打不开）。修好后只剩**一道**防线：`arrange._resolve_string_collisions` 在唯一的出口处把冲突解决干净——能挪弦的挪，挪不了的（低于 5 弦空弦的音只有一根弦能按）直接丢，旋律优先于低音。`gp_export._emit_beat` 保留为最后一道保险，但**不能再依赖它**：以前"两道防线"的实际含义是两个导出器各按各的规则去重（GP5 留每拍第一个、MusicXML 的按弦字典留最后一个），于是同一份编配导出的 .gp5 与 .musicxml 会差一个半音，而两份各自看都自洽、可弹性校验也各报 0 冲突。新指法/导出逻辑不得破坏这条。
2. **`PlacedNote.pitch` 必须 = `OPEN_MIDI[string] + fret`**。两次栽在夹具音高不自洽上。
3. **`setuptools` 必须 <81**（basic_pitch 的 resampy 依赖 pkg_resources）。
4. **音频解码不要用 `torchaudio.load`**：2.9+ 已移到独立 torchcodec 包。`separate._load_audio()` 用 soundfile 优先，保留 torchaudio 作兜底。
5. **超出吉他音域的音**（分离后的贝斯低于 E2）：`_in_guitar_range()` 八度折叠。place_harmony 曾钳到 0 品静默破坏音高，已修。
6. **可弹性要按「正在发声」的音算**，不是同时起的音——延音低音照样占手。见 `enforce_playability`（注意：它 move 之后必须重算手位，曾因此死循环）。
7. **LLM 不可全信**：`_sanitize_edits()` 是确定性护栏（如 density=full 时抑制 drop harmony）。加新破坏性 op 要同步加护栏。
8. **密钥只在 `.env`**（已 gitignore）。提交前 `git diff --cached | grep -i key` 自查。
9. **`fixtures/` 整体 gitignore**：真实谱子有版权，绝不进公开仓库。
10. 沙箱/CI 环境：后台跑 basic_pitch 可能被杀（沙箱删除钩子无法确认），**长任务用前台**；exit 137 既可能是内存也可能是死循环，先查循环。
11. **MusicXML 多声部必须配 `<backup>`，且纯休止的声部不写。** MusicXML 的 voice 是**同时**的不是顺序的：不写 `<backup>` 时第二个 voice 从第一个结束的地方开始，一个小节时长变成 N 倍（非法，实测 43-50 而非 8）。而**为纯休止声部补的那个 `<backup>` 本身也是坑**——MuseScore 会对「最后一小节只有 voice 1、前面小节有多个声部」的文件**静默产出空白那一小节**（PDF 生成了、退出码 0、无报错）。规则：① 有声部内容的 voice 之间写 `<backup><duration>8</duration></backup>`；② 整个小节都静音的 voice 直接不写（MusicXML 里静音就是静音，无需读者猜测）。alphaTab 对 `<backup>` 支持有限，但我们产品路径读 GP5/PDF，只有 `experiments/verify_musicxml.mjs` 走 MusicXML。
12. **`<duration>` 与 `<type>` 必须自洽**：5 个八分音符不是一个符值，得写成「二分 + 连八分」。读者按 `<type>` 排版、按 `<duration>` 计时，两者不一致时该声部后续全部漂移。小节线处同理——用 `<tie>`/`<tied>` 续写，别切断（切断=把持续音重新拨响）。
13. **`--pdf` 从 MusicXML 排版，不从 GP5。** 两者描述同一份编配，但只有 MusicXML 用 MuseScore 认的方式声明了谱表类型（`<clef><sign>TAB</sign>` + `<staff-lines>6</staff-lines>` + 6 条 `<staff-tuning>`）。喂 GP5 会得到一份**完全正确的五线谱**——pyguitarpro 确实写了 `TrackSettings.tablature`，而 MuseScore 的 GP5 导入器忽略它——**没有任何报错，但出来的不是六线谱**。这是 2026-10-25 用户「还是没有六线谱 PDF」的根因。
14. **一根弦被长音占住的时间是整段时值，不是一拍。** Viterbi 里"这条弦还在响"只能看到上一步，而一个 3.5 秒的和弦音会占满整小节：模型在第 6 拍仍以为 3 弦是空的，把旋律放上去，收尾的 `_resolve_string_collisions` 再"就近换弦"把它挪到 4 弦 12 品——音高对、文件合法、没人弹得出来。规则：**冲突时按角色让路，旋律 > 低音 > 和声**；换弦要按**品距**挑（`_step_aside`），并检查新位置和同时发声的其它音**同在一只手内**；够不着的装饰音**减掉**，不发配到 15 品。测试见 `test_m17.py::test_a_sustained_decoration_never_pushes_the_melody_away`。
15. **`_chord_step` 的 relax 分支不是"随便放"。** 当一组同时音没有任何把位能全部够到时（转写出来的"卷奏"音簇，不是和弦），`_build_steps` 会退回 relax。relax 只能放弃**够得着**这条硬规则，**不能放弃距离**：一旦放弃，搜索就只剩"哪根弦最便宜"，而 6 弦权重最低，于是音被扔到 6 弦 17 品。`_out_of_reach()` 给超出窗口的每个品格一个压过所有拟合权重的代价，音就落到**最近的**可弹位置。同弦重复也按"先要全不同弦，实在没有才允许"两遍搜，不留一个拍脑袋的常数。
16. **技法标记的密度要看着产物调，不是看着测试调。** 第一版规则在《Melody》上标了 239 个（12%），其中 162 个滑音——测试全绿，因为测试只断言"该标的标了"，没有断言"不该标的不标"。两个过松的条件：2 品级进被当成滑音（那只是换指），以及"间隔一个八分"被当成连奏（那是独立拨弦，弦早就不响了）。收紧到 **3-5 品 + 前后必须紧接（≤5 ms）** 之后是 124 个（6.2%），大约每 16 个音一个。判断标准：密度突然翻倍，是条件漂了，不是音乐变了。
17. **PDF 上的技法符号，画的是 `slur`/`glissando`，不是 `hammer-on`/`slide`。** MuseScore 没有击勾弦的字形——它自己的手册写着「hammer-ons and pull-offs **are notated by slurs**」——所以 `<hammer-on>` 写对了也一个符号都不出（我们试过单标记、start/stop 成对、`<technical>` 内、`<notations>` 内、tab 谱表、五线谱，六种组合，渲染结果一模一样且不报错）。真正让 PDF 出现符号的是：击勾弦配一对 `<slur type="start"/"stop">`，滑音配一对 `<glissando>`（`<slide>` 它也不认）。两套都写：语义元素给读得懂它的 reader（alphaTab 等），slur/glissando 给排版器。另：`<right-hand>` 完全不画；`<wavy-line>`（揉弦）和 `<bend>` 也不画；`<harmonic>` 画成小圆圈；`<words>P.M.</words>` 这类文字标注正常显示。

---

## 7. 目录说明

```
main.py           CLI 入口
pipeline.py       管线编排（run / run_import）
transcribe.py     L3 转写（MIDI / basic-pitch ONNX / MuScriptor；YourMT3+ 已死路，见 §8 P5）
separate.py       L2 分离（demucs；soundfile 读音频）
analysis.py       L4 乐理（和弦/调性/段落 + 拍点兜底检测）
beats.py          L4 拍点/重拍：beat_this 从波形取网格（不再从自己的转写反推）
technique.py      L6.5 技法推断（击勾弦/滑音，保守规则）
arrangement.py    L5 编曲 + 判断层（rules/llm/file 三后端）+ load_env_file
fingering.py      L6 指法：Viterbi over (手位, 弦)，权重在 GuitarSet 上拟合
arrange.py        L6 收尾：可弹性收窄 + 同弦冲突消解（按角色让路）+ 旧 DP（finger_melody，留作基线）
quantize.py       L7 量化
gp_export.py      L8 GP5 导出（含技法 NoteEffect）
musicxml_export.py L8 MusicXML 导出（含 <technical> 技法；多声部 <backup>）
midi_export.py    L8 MIDI/WAV（MuseScore → FluidSynth → Karplus-Strong 三级降级）
engraving.py      L8 调用 MuseScore 无头排版（出版级 PDF/SVG）
tab_pdf.py        L8 简易 PDF（没装排版器时的兜底；技法写成 7h9 / 7/9）
preview.py        ASCII/HTML 预览
report.py         出谱报告：按不出的地方 / 高把位 / 技法逐条（--report）
importers.py      GP3/4/5 + ASCII 文本谱导入
models.py         Note / PlacedNote / Technique / STANDARD_TUNING / tuning_labels
web_server.py     Web 后端
web/              前端（自写 SVG 六线谱渲染器 tablature.js）
tests/            261 个测试（test_m1..m20 编号按里程碑）
experiments/      OMR 原型 / GP7 转换 / 可弹性核验 / 节拍对照 bench_beats.py /
                  **eval_guitarset.py（Ground Truth 评分器）+ guitarset_baseline.json** /
                  **fingering_data.py + train_fingering.py + eval_fingering.py（L6 数据集/训练/打分）
                  + fingering_weights.json（出厂权重的实测记录）** /
                  两进程分离流程 / zip_range_fetch.py（按区间取远端 ZIP 成员）
tools/alphatab/   alphaTab 独立校验器（node，npm install 后直接用，见 §5）
samples/          自造示例谱（可提交）
fixtures/         真实谱子/音频测试集（gitignore，版权原因，仅本地）
runs/             每次跑出来的产物按日期归档（gitignore），仓库根目录只放源码
```

---

## 8. 当前状态与待办

**已完成里程碑**：M1-M25（详见 tests/ 编号）。最近：**M25 小节线读重拍**（`analysis._build_bars` 接上 `downbeats`：小节线画在真实重拍之间、弱起小节前置；`pipeline.measure_anchor` 把第一重拍传给三个导出器——.gp5/MusicXML/PDF 的小节线不再锚在"第一个音"上；重拍轨缺失/丢拍时保守回退按 4 拍切块，15 测试）、**M24 转写缓存**（`--notes-cache`，L3 只付一次）、**M23 阶段进度**（`transcribing 3:41` 原地刷新）、**M22 出谱报告**（`--report` 列出按不出来的小节）、**M21 指法换代**（`fingering.py`：Viterbi over (手位, 弦)，权重用结构化感知机在 GuitarSet 240 段上拟合，留出集 string 一致率 **0.611 → 0.819**；`arrange.py` 收尾改为按角色让路的同弦消解 + 就近品距换弦）、**M20 拍点网格修复**（`beats._base_period` 从 IBI 整数倍结构恢复周期，破损网格重建，12 测试）、**M19 PDF 改为从 MusicXML 排版**（修掉「PDF 是五线谱不是六线谱」：`main._musicxml_for_engraving()` + `musicxml_export` 补 `<backup>` + 纯休止声部不写）、**M18 指弹技法渲染通路**（`technique.py` + GP5 `NoteEffect` + MusicXML `<technical>`）、**MuseScore 兼做试听渲染器**（PDF/WAV 一个工具）、**GuitarSet Ground Truth eval**（`experiments/eval_guitarset.py`）。

**本机已装好的外部工具**（都不经 brew：brew 6.0.9 比 tap/bottle 元数据旧）：

| 工具 | 位置 | 用途 | 已验证 |
|---|---|---|---|
| MuseScore Studio 4.7.5 | mac `/Applications/MuseScore 4.app/...`；**Windows `C:/Program Files/MuseScore 4/bin/MuseScore4.exe`（winget 装）** | **出版级 PDF + 试听 WAV**，`--pdf`/`--wav` 自动使用 | ✅ 无头出图/出声可用；`-s` 不存在；退出码不可信 |
| LilyPond 2.26.0 | `~/.local/bin/lilypond` | 和弦框页 / Nashville 格谱 | ✅ `-b` 不支持 |
| FluidSynth 2.6.1 | mac `/opt/homebrew/bin/fluidsynth` | 试听备选渲染器（Windows 端未装，代理挡了 GitHub release 下载） | ✅ 主增益默认 0.1，必须 `-g 1.0` |
| beat-this 1.1.0 | `.venv` | **L4 拍点/重拍，已接入 `beats.py`** | ⚠️ 见下方 tempo bug：6 个 eval 文件里错 2 个 |
| muscriptor 0.3.0 | `.venv`（**权重 gated，未接入**） | L3 转写换代 | ❌ 权重需 HF 账号接受许可，见 §8 P5 |
| alphaTab 1.8.4 | `tools/alphatab/node_modules` | 独立校验器（不做印刷：无分页） | ✅ |

> **MuseScore 一个工具同时出 PDF 和试听**：它自带 SoundFont、原生读我们的 .gp5/.musicxml，
> 所以「能打印谱的机器就能放谱」，不需要第二个工具。输出是 32-bit float WAV，
> `midi_export._normalise_wav()` 统一转成 16-bit PCM——否则 stdlib `wave` 会以
> "unknown format: 3" 拒绝，而这条只在装了 MuseScore 的机器上才暴露。

**brew 现在可用**（之前不行）：`~/.gitconfig` 里 `http.proxy=http://127.0.0.1:1087` 指向一个已经不存在的端口——代理改成了 TUN/VPN 模式（6 个 `utun` 接口，`github.com:443` 直连可达），git 却仍被要求走那个死端口，于是 `brew update` 和 `git push` 一起失败，而 curl 因为不读 git 配置所以一直好使。清掉即可：

```bash
git config --global --unset http.proxy && git config --global --unset https.proxy
```

在那之前用逐次覆盖绕过，不改全局配置：`GIT_CONFIG_PARAMETERS="'http.proxy=' 'https.proxy='" brew update`

**待办（2026-10-26 复核后重排；完整证据见 `docs/tech-route-2026-10.md`）**：

> 那次复核的结论是**架构不变**：能装得上、有版本号的东西我们一个都没落后（全部 pip 依赖都是 PyPI 最新）。
> 真正卡住路线的是三件事——**许可、延迟、和弦**，都比"换个更准的模型"更硬。

| 优先级 | 事项 | 说明 |
|---|---|---|
| **P0** | **延迟：CPU 上 2.35× 实时** | 实测 30 s 片段纯推理 70.5 s，全曲 269 s 约 **10.5 分钟**（24 核 / 无 CUDA）。这是产品化的硬门槛，比精度严重。路线：GPU 化（首选，同模型 10-30×）→ 异步任务队列 → 换小模型（需先有数字）。**不为了速度换模型。** |
| **P0** | **许可：MuScriptor 权重 CC BY-NC-4.0** | 代码 MIT、权重禁商用（2026-10-26 核实）。已落成 `BACKEND_LICENSE` + `RESONOTE_COMMERCIAL=1`：auto 自动退回 basic-pitch，显式指定则报错。**缺的是 E2：商用档到底掉多少分**（GuitarSet overall 0.640 vs 0.722） |
| **P0** | **eval 集已建（GuitarSet）** | ✅ `experiments/eval_guitarset.py` + `guitarset_baseline.json`。**基线：旋律 F1 0.744 / 指法 string 一致率 0.307 / 和弦 0.303 / tempo 6 错 2**（指法一列是 M21 之前的端到端旧值，见 §5 要点①）。仍缺中文流行曲的权威谱（版权原因拿不到），GuitarSet 是古典/爵士/放克风格的练习曲，风格覆盖不全 |
| **P1** | ✅ **tempo：网格破损已修，整数倍半速判定为不可修** | 6 错 2 → **4/6 正确**。`05_BN3` 根因是 beat_this **丢了一半拍**（IBI 0.26-2.34，IQR/中位 0.60），`beats._base_period()` 按自身 IBI 的整数倍结构重建到 120.0（真值 119），固定容差下 note F1 0.462→0.619。**`04_Jazz1` 的 2× 半速判定为不可修**：网格规整 ⇒ 无内部证据；中点 onset 强度判据会误伤两个本来正确的 comp 文件（比值 1.00/0.81）。它音符落点其实很好（中位误差 19.9ms），错的只是记谱（小节长度翻倍） |
| **P2** | ✅ **指法选弦已换代（M21）** | 旧 DP 只最小化"相邻两音移动距离"，没有"手位"这个概念，所以在 GuitarSet 自己的音符上也只有 0.611 落对弦。换成 Viterbi over (手位 p∈0..19, 弦) 后 **0.819**（120 段留出集 / 17597 音），最大权重是 `shift`——"待在一个把位"比其他所有考虑加起来都重要。剩下 18% 主要在：**同一音符的多弦选择本身无解**（GT 里同一 pitch 在不同段落用不同弦，靠的是乐句/习惯，特征里没有乐句），以及端到端数字尚未重测（缺 GuitarSet 音频） |
| P3 | ✅ **L3 已升级 MuScriptor medium** | 旋律 F1 0.744→0.769，overall 0.695→0.722，和弦 0.303→0.326；乐器标签让 L5 角色分配在真实歌曲上生效。`auto` 现在优先 MuScriptor，未安装/未授权时打印提示并降级 basic-pitch。注意：CC BY-NC-4.0 非商业、tokenizer 丢 velocity（固定 100） |
| P4 | **L4 和弦改走音频侧模型**（先试 ChordSync） | madmom 已死（见下）。和弦一致率 0.303 是**信息缺失**不是算法差：时间线是从转写音符反推的，单音旋律给不了它信息。候选里唯一"立刻能试"的是 ChordSync（SMC 2024，MIT，仓库内带 `chordsync_v.0.1.0.ckpt`）；ChordFormer（2025）更晚但没放代码。验收线：GuitarSet 和弦一致率 **0.303 → >0.45** |
| P5 | 五线谱+六线谱同页 | `build_musicxml(staves=2)` 编码已写但 MuseScore 渲成空五线谱 + 浮空数字，需要「staff 1 → 整小节 `<backup>` → staff 2」布局 |
| P6 | `place_bass` 选八度参考旋律把位 | 消掉剩余超 5 品段落 |
| P7 | ✅ 技法记号渲染通路 | **已做（M18）**：`Technique` 字段 + GP5 `NoteEffect` + MusicXML `<technical>`，`--no-techniques` 可关。**音频侧推断（哪些音其实是滑音）仍未做**—— GuitarSet 的 `pitch_contour` 里有连续滑音，可作将来 ground truth |
| P8 | 单乐器改走 f0 | `rmvpe-onnx` 0.2.3 在 PyPI（MIT） |

**已核实为死路 / 不要碰**：madmom（PyPI 停在 2018，3.10+ 装不上，许可证暧昧）、YourMT3+（`yourmt3-plus` 在 PyPI 404，上游仓库 2024-11 冻结）、MR-MT3（无官方实现）、TuxGuitar（无头 CLI 不存在，PDF 只在 GUI 里）、alphaTab 做印刷（**没有分页**，官方文档自己写着 "no strict print-page display yet"）、**TART（ISMIR 2026）**（架构与我们同构、数字也好看，但**论文页无代码无权重**，且它做的是"把吉他录音转成谱"不是"把一首歌编成一把吉他"——后者才是产品，分道扬镳在 L5）、**端到端 audio→tab 替代整条管线**（同前一条：L5 的减法编配无处安放）。

**未解决**：`transcribe.py` 的 YourMT3 后端（38 处引用、被 test_m1 断言）与 `analysis.py` 的 madmom 后端（34 处引用）都是**不可能被满足的扩展点**——前者上游冻结且 PyPI 无此包，后者装不上 3.10+。它们目前能优雅失败，所以没在其它改动里顺手删；清理需要单独一次，连测试一起改。另：整曲混音转写 F1≈0.43（2026 年流行多轨的客观基线只有 onset F1≈29%，所以天花板在 L3 不在编曲），但 **solo 吉他录音上实测 F1≈0.74**（GuitarSet eval）——这两个数字不矛盾，是不同输入难度；Web 无鉴权。~~downbeat 已检测到但还没被用上~~ → **M25 已接上**：小节线画在真实重拍之间（`_build_bars` + `pipeline.measure_anchor`），三个导出器共用这个锚点，弱起音符有独立的前置小节而不是被钳到第 1 拍。


---

## 9. 定位（前负责人拍板，勿轻易改）

对外发行的产品 · 开源 · 死磕**全自动直出** · 「能弹」= 音准对 + 节奏密度合理 + 指法舒服 + 和声对，**四条全要** · 架构本地优先。
