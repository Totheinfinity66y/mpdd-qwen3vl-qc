# collab · 组内学习包

选题 4「多模态质检大模型微调」的分发版：6 页静态 HTML 手册 + Markdown 源文件 + 分级文献清单 + marimo 教程 + GRPO 奖励工作纸。

## 目录

```
collab/
├── site/                 # 唯一事实源（6 页 Markdown）
├── templates/page.html   # 共享导航 / 布局
├── assets/
│   ├── css/manual.css    # 离线样式（无 CDN）
│   ├── js/data.js        # 构建生成：window.MANUAL_DATA
│   ├── js/interactive.js # 纯前端交互
│   ├── data/*.json       # 准确率、样例回答、显存、LoRA 锚点
│   └── img/              # 3 张结果图 + 2 张示意图
├── build.py              # Markdown -> 6 页 HTML + 数据 + 泄漏扫描
├── dist/                 # 生成物（可直接发群）
├── tutorial/             # marimo 教程与 best-of-G 脚本
├── team/                 # 贡献记录、可选三问笔记
└── methodology/          # 6 篇方法学说明（Markdown + 26 张原论文图表 + 复算脚本）
```

`dist/` 与 `assets/` 必须保持同级：页面里的图片与脚本用 `../assets/...` 引用，双击 `dist/index.html` 即可离线打开。

## 构建

```powershell
$PY = '<conda 环境>\python.exe'
& $PY -I collab\build.py
```

要求：

- `pandoc 3.14` 在 `PATH` 上（公式用 `--mathml`，不依赖 MathJax）。
- 只读取 `../deliverables/`，只写 `collab/` 内；不会修改实验结果。
- 构建结束会扫描 `dist/*.html` 与 `assets/`：发现本地 `file:` 绝对路径或 token 字样会直接失败。需要额外扫描姓名、学号或本机路径时，用环境变量补充：`MANUAL_PRIVATE_NEEDLES="值1;值2"`。

`build.py` 会：

1. 从 `../deliverables/results/*/accuracy.csv`、`answers.json` 生成 `assets/data/*.json` 与 `assets/js/data.js`；
2. 复制 3 张结果图到 `assets/img/`；
3. 用 pandoc 渲染 6 页（含 TOC、MathML）；
4. 做泄漏扫描；
5. 可选 `--bundle` 生成 `collab/bundle.zip`（内含 `dist/`、`assets/`、`tutorial/` 源文件、`team/` 模板与 README）。

## 交互

| 页面 | 交互 | 数据来源 |
|---|---|---|
| index | 5 个关键数字、三条路线 | 静态 |
| handbook | 准确率矩阵筛选 / 宏平均·strict·逐类切换 / LoRA 参数估算 | `accuracy.json`、`lora.json` |
| reproduce | 显存阶梯（两个实测点，其余线性插值） | `vram.json` |
| grpo | 组内优势计算器 / 奖励权重试算与 best-of-8 | 手输 / `samples.json` |
| team | 20 题折叠式答辩库 | 静态 |

所有交互是纯 JS，无后端、无 CDN；`file://` 下也能用（未使用 `fetch`）。

## marimo 教程

两个 notebook 自带演示数据（类别计数、mask 缩略图、8 组评估），不依赖本地原始数据即可离线运行：

```powershell
& $PY -m marimo run collab\tutorial\01_data_and_split.py
& $PY -m marimo run collab\tutorial\03_eval_and_error.py
```

导出为 WASM 单文件（需要 `uv` 在 PATH 上；`--single-file` 从 CDN 加载 Pyodide，打开时需联网）：

```powershell
& $PY -I -m marimo export html-wasm collab\tutorial\01_data_and_split.py `
  -o collab\dist\tutorial_01.html --mode run --single-file -f
& $PY -I -m marimo export html-wasm collab\tutorial\03_eval_and_error.py `
  -o collab\dist\tutorial_03.html --mode run --single-file -f
```

若需要完全离线，改用 `--offline` 导出目录（会打包 Pyodide 运行时，体积较大，不建议进 Git）。

`tutorial/make_demo_assets.py` 从 `../deliverables/` 重新生成 notebook 里嵌入的演示数据（需要 Pillow；用 `sjtu` 环境运行）。

## GRPO / best-of-G

- `tutorial/reward.py`：纯标准库的规则奖励（格式 / 正确 / 推理关键词 / 长度），带自检。
- `tutorial/best_of_g.py`：用已合并模型逐题采样 G 条、重排、汇总；需要 GPU，输出 `best_of_g.json`、`summary.csv`、`metrics.json`。
- `tutorial/04_grpo_reward.md`：一页纸奖励设计工作纸 + 实验步骤 + 报告模板。

**best-of-G 不是 GRPO。** 它是推理时重排，不更新策略；真实 GRPO 因 16 GB 显存未执行。

## 分发

- 直接发 `dist/`、`assets/`、`tutorial/` 三个同级目录，或运行 `build.py --bundle` 生成 `bundle.zip`。`dist/tutorial_04.html` 里的脚本链接指向 `../tutorial/`。
- 若走 GitHub：只提交 `collab/` 源文件、`dist/*.html`、图与 10–20 题样例；模型权重、原始数据、`runs/`、`LlamaFactory/`、训练日志中的隐私路径不进 Git。
- 公开前检查 `dist/` 与 `assets/data/`：不应出现学号、姓名、盘符绝对路径或 token。`build.py` 已做基础扫描。

## 已验证 / 待核对

已验证：

- `build.py` 在 `sjtu` 环境可构建 6 页 + `tutorial_04.html`；pandoc 3.14 TOC 与 MathML 正常。
- 浏览器打开 `dist/index.html`、`handbook.html`、`grpo.html`、`reproduce.html`、`team.html`、`tutorial_04.html`：导航、图、交互均可用。
- 全部 9 个 HTML 页面的本地链接与锚点检查通过（0 处缺失）。
- 准确率工具 8 组数字与 `deliverables/results/*/accuracy.csv` 一致；LoRA 估算在 r=16/all 时精确得到 33,030,144。
- 奖励试算的长度惩罚只作用于超出 128 token 的部分，与 `reward.py` 一致。
- 两个 marimo 教程在 WASM 单文件下可运行；01 的类别计数 / 全局统计 / mask 缩略图与 03 的复算/FP-FN 均正常。
- `bundle.zip` 含 31 个条目；构建时泄漏扫描覆盖 `dist/`、`assets/`、`README.md`、`tutorial/`、`team/` 共 24 个文件。

待核对（环境/网络相关）：

- `best_of_g.py` 未在本机 GPU 上实跑（需要合并模型与 16 GB 显存）；`--help` 与语法已检查。
- 真实 GRPO 未执行；升级路径见 `dist/grpo.html` 第 8 节。
- WASM 教程用 `--single-file`（CDN），完全离线版需 `--offline` 打包，体积较大，未纳入 Git。
