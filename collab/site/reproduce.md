# 2 小时复现

<p class="lead">这一页是操作页：环境检查 → 数据构建 → 5 步冒烟 → 训练 → 合并 → 评估。每一步都写清“命令 / 预期 / 失败排查”。没有 GPU 的人也能完成只读检查、评估复算和结果解读；训练步骤标为“可选”。</p>

::: {.callout .note}
<span class="callout-title">先选你的路线</span>

- **只验证结果（30–40 min，CPU 可做）**：第 0 步环境只读检查 → 读 <code>results/*/accuracy.csv</code> → 用第 5 步的复算命令核对宏平均。
- **跑通评估（60–90 min，需要 GPU）**：第 0–2 步 → 用已有合并模型跑 20 题评估。
- **从零训练（半天以上，需要 16 GB GPU）**：第 0–4 步全做。训练约 2.5 小时/变体，建议只挑 `direct` 一个变体。
:::

## 0. 环境检查（只读）

在 PowerShell 里先设三个变量。路径按自己的机器改；下面用占位符，避免把本机用户名写进文档。

```powershell
$P  = '<项目根目录>'                          # 含 work/ 与 deliverables/
$W  = "$P\work"
$PY = '<conda 环境 qwen3vl>\python.exe'       # 训练/评估环境
$SJ  = '<conda 环境 sjtu>\python.exe'         # 构建手册与只读脚本
$CLI = '<conda 环境 qwen3vl>\Scripts\llamafactory-cli.exe'
```

核对解释器与依赖：

```powershell
& $PY -c "import torch, transformers, peft, accelerate; print(torch.__version__, transformers.__version__, peft.__version__, accelerate.__version__)"
& $PY -c "import torch; p=torch.cuda.get_device_properties(0); print(torch.cuda.get_device_name(0), round(p.total_memory/2**30, 1), 'GiB')"
```

**预期**：`2.11.0+cu126`、`5.2.0`、`0.18.1`、`1.11.0`；显卡为 RTX 3080 Ti Laptop，约 15.9 GiB。若 `torch.cuda.is_available()` 为 False，先修驱动 / CUDA，不要继续。

| 失败现象 | 可能原因 | 处理 |
|---|---|---|
| `ModuleNotFoundError: peft` | 用了 base 环境 | 确认 `$PY` 指向 `qwen3vl`，不要 `python` 直接跑 |
| TensorBoard 初始化报 protobuf 版本 | 课程版 LlamaFactory 依赖 | `pip install "protobuf>=6.33.6,<7"` |
| `torch.cuda.is_available() == False` | 驱动 / CUDA 12.6 运行库 | 先修环境，不要带病训练 |

## 1. 数据构建（只读输入，写新目录）

数据来源与 SHA-256 见 `deliverables/README.md`。三个脚本都**拒绝覆盖已有目标目录**，这是刻意的。

```powershell
# 1) 解压到全新目录
& $PY -I "$W\setup\extract_mpdd.py" '<mpdd.zip 的绝对路径>' "$W\data\new-source"

# 2) 划分 + VQA + 三种 SFT 数据
& $PY -I "$W\tools\build_mpdd.py" --data-root "$W\data\new-source\mpdd" --output-dir "$W\data\new-prepared"

# 3) 训练参考图另存 512 像素副本
& $PY -I "$W\setup\resize_references.py" --dataset "$W\data\new-prepared" --output "$W\data\new-prepared512"
```

**预期**：`new-prepared512/` 含 `dataset_info.json`、三个 `mpdd_sft_*.json`、`mpdd_test_holdout.json`、`mpdd_test_full.json`、`splits.json`。每种格式 1,389 条；留出 291 题；888 / 176 / 282 的类别统计与手册一致。

| 失败现象 | 处理 |
|---|---|
| `FileExistsError` | 换一个全新的 `new-*` 目录名；不要删旧结果 |
| zip SHA-256 不符 | 重新下载，核对 `deliverables/README.md` 里的完整值 |
| JSON 路径是绝对路径 | 正常；分享前必须脱敏，见文末 |

## 2. 5 步冒烟（需要 GPU）

先生成 9 份 YAML（3 变体 × smoke / train / export），每个 `run-id` 只能生成一次：

```powershell
& $PY -I "$W\training\configs.py" generate --run-id experiment19 --dataset-dir "$W\data\new-prepared512" --image-max-pixels 262144
```

**预期**：`work/runs/experiment19/configs/` 下有 `smoke_*.yaml`、`train_*.yaml`、`export_*.yaml` 各 3 份。检查生成的 YAML：`image_max_pixels: 262144`、`lora_target: all`、`freeze_vision_tower: true`、`overwrite_output_dir: false`。

```powershell
& $CLI train "$W\runs\experiment19\configs\smoke_direct.yaml"
```

**预期**：5 步结束，loss 有限（不是 NaN），无 OOM；整卡峰值约 14.6 GB。先跑 `smoke_direct`，再按需跑另外两个。

## 3. 显存阶梯：为什么是 262144

<div class="tool" id="vram-tool">
<div class="tool-head"><h3>按 image_max_pixels 看显存</h3><span class="tool-note">16 GB 卡 · 两个实测点</span></div>
<div class="tool-body">
<div class="controls">
<div class="control"><label for="vram-pixels">image_max_pixels：<span class="range-value" id="vram-pixels-value">262144 px</span></label><input type="range" id="vram-pixels" min="131072" max="600000" step="1024" value="262144"></div>
</div>
<div class="readout">
<div class="cell"><span class="k">整卡峰值 / MiB</span><span class="v" id="vram-total">—</span></div>
<div class="cell"><span class="k">PyTorch 分配峰值</span><span class="v" id="vram-alloc">—</span></div>
<div class="cell"><span class="k">PyTorch 保留峰值</span><span class="v" id="vram-reserved">—</span></div>
<div class="cell"><span class="k">剩余 / MiB</span><span class="v" id="vram-headroom">—</span></div>
</div>
<p class="status-line" id="vram-status">—</p>
<p class="small muted">只有 262144 与 501760 两个点是实测；滑到其他位置是线性插值，仅用于理解趋势，不是测量结果。</p>
</div>
</div>

| `image_max_pixels` | 整卡峰值 | PyTorch 分配峰值 | PyTorch 保留峰值 | 结论 |
|---:|---:|---:|---:|---|
| 501760 | 16027 MiB | 11143 MiB | 15438 MiB | 超过 15 GiB 计划线 |
| 262144 | 14627 MiB | 10687 MiB | 14038 MiB | 留约 1.7 GB，正式采用 |

**为什么整卡读数比 PyTorch 分配峰值高约 4 GB？** Windows 缓存分配器会预留显存；`expandable_segments` 与 `garbage_collection_threshold` 在本机都没有改变峰值。报告同时给两个口径，不要只挑好看的那个。

## 4. 训练、合并、评估（可选，需要 GPU）

### 4.1 正式训练（约 2.5–3.5 小时 / 变体）

长任务不要直接挂在当前终端：用 `detach.py` 脱离进程，用 `keep_awake.py` 防止 Modern Standby。

```powershell
& $PY -I "$W\training\detach.py" --log "$W\runs\experiment19\logs\detach_direct.log" -- `
  $CLI train "$W\runs\experiment19\configs\train_direct.yaml"
```

**预期**：522 步；`trainer_log.jsonl` 里 loss 从约 5.9 降到末段约 0.01；整卡峰值 14.6–16.2 GB。三个变体只差 `dataset`。

| 失败现象 | 排查 |
|---|---|
| 90 步左右进程消失 | 被会话时限或睡眠中断；用 `detach.py` + `keep_awake.py` 重跑新 run-id |
| OOM | 确认 `image_max_pixels` 是 262144；不要与 501760 混用 |
| loss 变 NaN | 检查 bf16、学习率 1e-4、数据路径；先用 smoke 复现 |

### 4.2 合并

```powershell
& $CLI export "$W\runs\experiment19\configs\export_direct.yaml"
```

**预期**：`runs/experiment19/merged/direct/` 有完整权重与 tokenizer。课程原评估脚本不能直接加载 LoRA adapter，必须先合并。

### 4.3 评估

```powershell
& $PY -I "$W\eval\eval_mpdd.py" `
  --model-path "$W\runs\experiment19\merged\direct" `
  --data-path "$W\data\new-source\mpdd" `
  --json-path "$W\data\new-prepared512\mpdd_test_holdout.json" `
  --prompt-style direct --max-pixels 262144 --similar-template `
  --output-dir "$P\deliverables\results\my-ft-direct-direct"
```

**预期**：291 条 `answers.json`、`accuracy.csv`、`metadata.json`；`training_overlap_count: 0`。`--prompt-style reasoning` 需加 `--max-new-tokens 256`。

| 失败现象 | 排查 |
|---|---|
| `FileExistsError` | `--output-dir` 必须是新目录 |
| 中断后重跑 | 加 `--resume`；会校验提示、像素、模型与 JSON 校验和 |
| 数字对不上 | `--max-pixels` 必须与训练的 `image_max_pixels` 一致（262144） |

## 5. 从已保存回答复算（无 GPU）

不想重跑模型，也可以从 `answers.json` 核对。下面这段只读、只用标准库：

```python
import json, collections
from pathlib import Path

run = Path('deliverables/results/ft-direct-direct')
rows = json.loads((run / 'answers.json').read_text(encoding='utf-8'))
by_class = collections.defaultdict(lambda: {'normal': [0, 0], 'abnormal': [0, 0]})
for r in rows:
    key = 'normal' if r['normal'] else 'abnormal'
    by_class[r['class']][key][1] += 1
    by_class[r['class']][key][0] += int(r['gpt_answer'] == r['correct_answer'])
scores = []
for cls, d in by_class.items():
    normal = d['normal'][0] / d['normal'][1]
    abnormal = d['abnormal'][0] / d['abnormal'][1]
    scores.append((normal + abnormal) / 2)
    print(f"{cls:14s} normal={normal*100:5.1f} abnormal={abnormal*100:5.1f}")
print('macro:', round(sum(scores) / len(scores) * 100, 2))
```

**预期**：`ft-direct-direct` 输出 `macro: 93.98`；`base-direct-262k` 输出 `71.78`。若不同，先检查是不是拿错了结果目录。

## 6. Agent 提示词库

适合交给 Agent 的是**机械、可核对、不改文件**的任务。每个模板都带：角色 / 输入 / 约束 / 输出格式 / 验证方法。

| 任务 | 为什么适合 Agent | 提示词要点 |
|---|---|---|
| 文献三问笔记 | 结构化压缩、统一格式 | 输入标题 / 摘要 / 你读过的段落；输出“问题 / 方法 / 可用点 / 不确定处”；禁止编造引用 |
| 数据审计 | 机械检查字段、路径、标签、重复 | 只读；输出问题清单 + 修复建议；不改文件 |
| 配置生成 / OOM 诊断 | 组合约束多、需要解释 | 给 GPU / 模型 / 数据规模；输出 3 档配置 + 预估显存 + 风险 |
| 日志分析 | 长 JSONL、找异常步 | 解析 `trainer_log.jsonl`；输出 loss 摘要、异常步、峰值；不改训练 |
| 奖励函数评审 | 找可刷分路径 | 给出 reward 代码 + 任务标签；列出 hack 路径与反例 |
| 报告 / PPT 草稿 | 把表格转叙事 | 只允许用给定数字；逐条标注来源；生成后人工核对 |
| 复现评审 | 对照 README 查路径 / 参数 | 只读运行 `--help`；输出“命令-预期-实际”表 |

<details class="qa">
<summary>示例：复现评审提示词（可直接复制）</summary>
<div class="qa-body">

```text
角色：你是实验复现审阅者，只读，不修改文件。
输入：README 命令、当前目录、Python/GPU 版本。
任务：逐条核对命令的路径、参数、输出目录是否存在；标出会覆盖或会 OOM 的步骤。
输出：Markdown 表格（命令 | 预期 | 实际 | 风险 | 建议）。
验证：每条“实际”必须来自你实际执行的只读命令；没有执行的写“未执行”。
```

</div>
</details>

<details class="qa">
<summary>示例：奖励函数评审提示词</summary>
<div class="qa-body">

```text
角色：你是强化学习奖励函数审阅者，只读。
输入：reward 函数代码、题目选项、标签定义、当前模型准确率。
任务：列出模型可以不看图的刷分路径；指出零方差组、长度偏差、格式误判的具体位置。
输出：按严重度排序的风险表（风险 | 触发方式 | 反例 | 建议）。
约束：不评价“GRPO 是否可行”这种无法从代码判断的结论；不确定的标“待核对”。
```

</div>
</details>

## 7. 可以直接发给组员的结果

| 资产 | 位置 | 说明 |
|---|---|---|
| 模型 / adapter | 本机 `work/runs/experiment18/merged/` | 权重大，不进 Git；提供 SHA-256 与复现命令 |
| 逐题结果 | `deliverables/results/*/answers.json`、`accuracy.csv`、`metadata.json` | 8 组主评估 + 1 组基座留档 |
| 图表 | `deliverables/figures/` | loss 曲线、准确率矩阵、逐类柱状图 |
| 日志 | `deliverables/logs/` | 训练 / 合并日志、`trainer_log.jsonl`、显存采样 |
| 数据 | `deliverables/vqa_v2/*.json` | 1,389 条 / 格式，291 题留出；图片是本机绝对路径 |
| Demo | 本手册 + 3 张图 | 3 分钟讲清“基座 vs 微调”的对照 |

::: {.callout .warn}
<span class="callout-title">分享前必须脱敏</span>

`vqa_v2/*.json` 与 `answers.json` 里的 `images`、`templates` 是本机绝对路径，可能含学号 / 姓名。公开到 GitHub 前：

- 删除 `templates` 字段，或改成相对路径；
- 只保留 10–20 题样例，不要整份题库；
- 扫描学号、姓名、盘符绝对路径、用户目录路径、token / cookie。

`collab/build.py` 会在构建时扫描生成物；发现这些字符串会直接失败。
:::

<p class="small muted">下一步：<a href="grpo.html">GRPO Bonus</a>，或回 <a href="handbook.html">深读手册</a> 对照结果。</p>
