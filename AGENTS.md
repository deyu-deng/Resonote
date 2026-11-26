# Resonote — Agent 导航索引

给接手这个仓库的 agent（含千问 GO）看的入口。先读这里，再动文件。

## 项目一句话
音频或现成谱 → 可弹的指弹吉他谱（GP5 / PDF / 试听 / Web）。产品目标是全自动直出，
不接受"AI 出草稿 + 人工精修"。9 层管线，`pipeline.py` 是唯一编排入口。

## 改网页界面：只认一个权威源

| 作用 | 文件 | 状态 |
|---|---|---|
| **对外展示页（比赛/路演静态站）** | `showcase/index.html` | **权威源，在 git 中，改这里** |
| 部署产物（别直接编辑） | `output/showcase/` | 由生成脚本覆盖 |
| 组装脚本 | `experiments/make_competition_pages.py` | 从权威源复制 + 放资源 |
| 简谱 / 弹唱谱内容 | `scores.py`（`build_jianpu` / `build_chordsheet`） | 产物生成器 |
| 产品内嵌 Web UI | `web/index.html` + `web_server.py` | 另一条线，见下 |

**流程**：编辑 `showcase/index.html` → 跑 `python experiments/make_competition_pages.py`
→ 发布 `output/showcase/`。展示页是纯静态单文件（内联 CSS/JS，零 CDN、零后端），
直接改 HTML 即可，不需要构建步骤。谱面 PNG/PDF/WAV/GP5 与简谱/弹唱谱 HTML 是
管线生成的资产，不要手改 `output/` 里的副本。

**风格约定**：瑞士网格（严格对齐、超大无衬线、硬边、细线）+ 多巴胺高饱和色块
（品红 `#e5007d` / 电蓝 `#2b50ff` / 柠檬黄 `#ffd500` / 青绿 `#00c2a8` / 橙 `#ff5a1f`）。
颜色只用在结构性锚点（数字块、章节 chip、选中态、色标），黑白是骨架。**禁止**渐变、圆角卡片、
阴影、玻璃拟态、emoji——那正是要避开的"AI 塑料感"。

## 不要碰
- `web/style.css`、`web/tablature.js`：他人未提交的进行中改动，全程避开。
- `.env`：密钥，永不提交；任何提交前 `git diff --cached --name-only | grep .env` 确认为空。
- `fixtures/`：版权/本地测试集，不进仓库。
- `output/`：生成产物，不提交。

## 提交习惯
- 本地提交即可，**不要主动 push**（用户明确说推才推）。
- 不要 `git add -A`；只按 pathspec `git add <具体文件>`。
- 长提交信息用 `git commit -F <file>`（heredoc 里的转义引号会崩 shell）。

## 验证
- `python -m pytest -q`：当前 **426 passed / 1 failed**。那 1 个失败是
  `tests/test_m29_legato_design.py` 的既有 order-dependent flake（隔离跑 pass、stash
  后 baseline 同样失败），不是回归——看到它不必修。

## 详细资料
项目全貌、环境坑、L6 指法模型、各里程碑见 `README.md` 与 `.workbuddy/memory/MEMORY.md`。
