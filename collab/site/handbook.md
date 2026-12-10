# 深读手册

<p class="lead">这一页给“要讲清楚”的人。前半是任务、数据与方法，后半是结果、错误分析和诚实边界。所有数字都能在 <code>deliverables/</code> 里找到对应文件；交互组件只是把同一批数字换一种读法。</p>

## 1. 任务：把检测变成问答

传统工业异常检测通常只输出一个异常分数：这张图像不像正常样本。它能排序、能画热力图，但说不出“哪里不对、属于哪类缺陷”。课程选题 4 要求换一种形式：让多模态大模型看图回答选择题。

每道题给两组图：

- **图 1**：同类的正常参考图（模板）。训练时用 512 像素副本，评估时同样处理。
- **图 2**：待检查图，按 `image_max_pixels = 262144` 缩放。
- **文字**：该类正常样本描述、两类缺陷描述，以及问题 `Is there any defect in the object?`，选项 `A. Yes.` / `B. No.`。

模型只需输出选项字母。这样“准确率”是可解析、可复算的：取回答中最后一个独立大写 A–E，且必须属于该题选项；不采用课程脚本里无条件的模糊匹配回退。

**为什么用 VQA 而不是分类头？** 分类头只能给标签，VQA 形式还能要求模型给出理由（CoT）、支持换问法、支持后续接入 GRPO 的规则奖励。代价是评估要处理格式解析，且“答对”不等于“看懂了”。

## 2. 数据：六类、291 张留出

MPDD 共 1,346 张图：888 张训练正常图、176 张测试正常图、282 张异常图及 282 张对应 mask，图像与 mask 均为 1024×1024。六个类别：

| 类别 | 训练正常 | 留出正常 | 留出异常 |
|---|---:|---:|---:|
| bracket_black | 289 | 32 | 19 |
| bracket_brown | 185 | 26 | 21 |
| bracket_white | 110 | 30 | 12 |
| connector | 128 | 30 | 6 |
| metal_plate | 54 | 26 | 29 |
| tubes | 122 | 32 | 28 |
| **合计** | **888** | **176** | **115** |

想自己核对：打开 [数据与划分教程](tutorial_01.html)，按类别筛选，看训练/留出计数与 mask 缩略图。

<p class="small muted">表：本项目实际使用的划分。课程说明里“282 正常 + 176 异常”的顺序与磁盘目录相反；总数 1,346 一致，本文以实际目录与 <code>splits.json</code> 为准。</p>

### 2.1 划分方式

- seed 42，按**类别 × 缺陷子类型**分层。
- 282 张异常图按 60% / 40% 切成 167 张训练、115 张留出。
- 176 张测试正常图**全部留出**；888 张训练正常图用于训练与正常参考。
- 缺陷图按 3 倍重复生成训练样本，每种答案格式 **1,389 条**。
- 留出评估集 = 176 正常 + 115 异常 = **291 张**。

异常训练样本来自原测试集的一部分，所以留出集与官方测试集**不是同一分布**。这一点必须写进报告和答辩，不能把 93.98% 和论文的全测试集数字直接比。

按文件内容 SHA-256 检查，训练图与留出图没有字节完全相同的跨集合副本；但这种方法不能排除重编码或视觉上近似重复的图。

### 2.2 mask 怎么变成 VQA

mask 不直接喂给模型，而是用来**生成监督信号**：

1. 由 mask 的连通区域得到缺陷位置（用“左上 / 中间 / 右下”等粗略方位描述）。
2. 由类别与子类型目录名得到缺陷类型（如 `hole`、`bend_and_parts_mismatch`、`scratches`）。
3. 把“比较参考图 → 观察差异 → 指向缺陷类型 → 给选项”写成固定模板，得到 CoT 答案。

因此 CoT 文本是**程序化生成的合成监督**，不是人工逐图标注，也不代表模型真实观察。它控制的是答案格式与行为，不是“可解释推理”的证据。

![从原始图像与 mask 到 VQA、LoRA 微调和留出集评估](../assets/img/pipeline.svg)

### 2.3 图像与 token 预算

训练参考图另存为 512 像素副本；查询图按 262144 像素上限缩放。该设置下最长双图样本 **897 token**，低于 2048 的截断长度，训练无截断。评估必须使用同一个 `--max-pixels 262144`，否则对比不公平。

## 3. 方法：LoRA SFT 与三种答案格式

### 3.1 为什么是 LoRA，不是 full fine-tuning

本机只有一块 16 GB 的 RTX 3080 Ti Laptop。4B 模型做 bf16 全量微调，仅权重、梯度和优化器状态就远超显存；LoRA 只训练低秩旁路，冻结原权重，显存与存储都可控。代价是容量有限，且视觉塔没有适配——本项目也刻意冻结了视觉塔与多模态投影层。

LoRA 配置：

| 项 | 值 | 说明 |
|---|---|---|
| rank `r` | 16 | 低秩旁路的秩 |
| `alpha` | 32 | 缩放，常取 2r |
| `dropout` | 0.05 | 旁路 dropout |
| `lora_target` | `all` | 线性层全部挂 LoRA |
| 冻结 | 视觉塔 + 投影层 | 只适配语言侧 |
| 可训练参数 | **33,030,144** | 占总量 **0.74%** |
| 精度 | bf16 | 梯度检查点开启 |
| batch | 1 × 梯度累积 8 | 有效批大小 8 |
| 学习率 | 1e-4，cosine，warmup 0.1 | |
| epoch / 步数 | 3 / **522** | cutoff 2048 |

<p class="small muted">参数量核对：Qwen3-VL-4B 的 hidden=2560、intermediate=9728、36 层；<code>all</code> 目标下每层 LoRA 参数为 <code>r(11H+3I)</code>，r=16 时每层 917,504，36 层正好 33,030,144。下面的估算器用同一个公式，你可以改 rank 或目标模块看变化。</p>

<div class="tool" id="lora-tool">
<div class="tool-head"><h3>LoRA 可训练参数估算</h3><span class="tool-note">锚点：报告实测 33,030,144（0.74%）</span></div>
<div class="tool-body">
<div class="controls">
<div class="control"><label for="lora-rank">rank r = <span id="lora-rank-value">r = 16</span></label><input type="range" id="lora-rank" min="4" max="64" step="2" value="16"></div>
<div class="control"><label for="lora-target">目标模块</label><select id="lora-target"><option value="all">all（q,k,v,o + MLP）</option><option value="attn">仅注意力（q,k,v,o）</option><option value="qv">仅 q,v</option></select></div>
<div class="control"><label for="lora-hidden">hidden size</label><input type="number" id="lora-hidden" value="2560" step="128" min="512"></div>
<div class="control"><label for="lora-inter">intermediate size</label><input type="number" id="lora-inter" value="9728" step="128" min="512"></div>
<div class="control"><label for="lora-layers">层数</label><input type="number" id="lora-layers" value="36" step="1" min="1"></div>
</div>
<div class="readout">
<div class="cell"><span class="k">可训练参数</span><span class="v" id="lora-params">—</span></div>
<div class="cell"><span class="k">占总量比例</span><span class="v" id="lora-ratio">—</span></div>
<div class="cell"><span class="k">每层参数</span><span class="v" id="lora-perlayer">—</span></div>
</div>
<p class="status-line" id="lora-check">—</p>
<p class="small muted">总量按报告 0.74% 反推约 4.46B；估算只计 LoRA 旁路，不含 bias / norm。视觉塔与投影层冻结，不计入。</p>
</div>
</div>

### 3.2 三种答案格式

三个 SFT 变体**只有训练数据不同**，训练配置、步数、数据量完全一致。这样比较的是“答案格式”，不是“训练预算”。

| 变体 | 训练答案格式 | 一句话例子 |
|---|---|---|
| `direct` | 只给字母 | `Answer: B.` |
| `cot_generic` | 先写与参考图的比较，再给字母 | `Compare the query with the normal reference. No clear defect is apparent in the comparison. Answer: B.` |
| `cot_prior` | 比较后点明与哪类缺陷描述一致，再给字母 | `Consider the possible defects in the supplied class description ... This is consistent with hole. Answer: A.` |

`cot_prior` 与 `cot_generic` 的差别在“是否显式引用缺陷类别先验”。前者在推理提示下略高（88.89 vs 87.74），但只差约 1 个百分点，单次划分不足以断言优劣。

### 3.3 训练设置与显存

显存按降级阶梯实测（512 像素参考图、2048 token、5 步冒烟）：

| `image_max_pixels` | 整卡峰值 | PyTorch 分配峰值 | PyTorch 保留峰值 | 结论 |
|---:|---:|---:|---:|---|
| 501760 | 16027 MiB | 11143 MiB | 15438 MiB | 超过 15 GiB 计划线 |
| 262144 | 14627 MiB | 10687 MiB | 14038 MiB | 留约 1.7 GB，采用 |

<figure>
<img src="../assets/img/loss_curves.png" alt="三种训练格式的 loss 曲线">
<figcaption>三种变体的训练 loss 都在数十步内降到 1 以下，之后缓慢下降，末段接近 0.01。数据量小、格式单一，模型很快拟合答题模式。</figcaption>
</figure>

| 变体 | 步数 | 用时 | train loss | 整卡显存峰值 |
|---|---:|---|---:|---:|
| direct | 522 | 2 h 31 min | 0.197（5.89 → 末步 0.013） | 14627 MiB |
| cot_generic | 522 | 3 h 38 min（含睡眠拖慢） | 0.195（末步 0.011） | 15237 MiB |
| cot_prior | 522 | 3 h 04 min | 0.200 | 16154 MiB |

后两次整卡峰值偏高，是因为为防系统睡眠让显示器常亮，桌面进程额外占用显存；训练本身没有 OOM。Windows 缓存分配器的预留使整卡读数比 PyTorch 分配峰值高约 4 GB，报告同时给出两个口径。

## 4. 结果：8 组评估

### 4.1 主结果

四个模型 × 两种评估提示，六类均衡准确率的宏平均（单位 %）：

| 模型 | 直接作答提示 | 先思考再作答提示 |
|---|---:|---:|
| 基座 Qwen3-VL-4B-Instruct | 71.78 | 60.73 |
| 微调 · 直接答案 | **93.98** | 74.87 |
| 微调 · 通用 CoT | 80.27 | 87.74 |
| 微调 · 缺陷先验 CoT | 78.46 | **88.89** |

<p class="small muted">主表基座直接提示用 262144 像素设置（<code>base-direct-262k</code>）。另有一组 1003520 像素的留档 <code>base-direct</code>，宏平均 71.46%，不在主表内。</p>

![准确率矩阵：8 组主评估的宏平均](../assets/img/accuracy_matrix.png)

读法：

- **直接提示下，直接答案变体最强（93.98）**。训练和评估的格式一致，模型只需输出字母。
- **推理提示下，CoT 变体反超（87.74 / 88.89）**，而直接答案变体掉到 74.87。让一个只学过“输出字母”的模型先写推理，格式与训练分布不一致，反而更容易乱。
- 基座在推理提示下只有 60.73，几乎贴验收线；微调后的 CoT 变体把这一列拉到 87 以上。

### 4.2 交互：准确率矩阵 {#interactive-accuracy}

<div class="tool" id="accuracy-tool">
<div class="tool-head"><h3>筛选模型与提示，切换读数口径</h3><span class="tool-note">数据：8 组主评估</span></div>
<div class="tool-body">
<div class="controls">
<div class="control"><label for="acc-model">模型</label><select id="acc-model"><option value="all">全部</option></select></div>
<div class="control"><label for="acc-prompt">提示</label><select id="acc-prompt"><option value="all">全部</option><option value="direct">直接提示</option><option value="reasoning">推理提示</option></select></div>
</div>
<div class="metric-row">
<button type="button" class="chip is-active" data-metric="macro">宏平均</button>
<button type="button" class="chip" data-metric="strict">strict 格式</button>
<button type="button" class="chip" data-metric="class">逐类</button>
</div>
<div id="acc-table"></div>
<div id="acc-detail"></div>
<p class="small muted">点击宏平均单元格可看该设置的逐类明细。strict 口径只在格式不合格的回答上与主指标不同；逐类单元格是该类的均衡准确率。</p>
</div>
</div>

### 4.3 逐类结果

| 模型 / 提示 | black | brown | white | connector | plate | tubes |
|---|---|---|---|---|---|---|
| 基座 / 直接 | 50 / 95 | 58 / 52 | 77 / 58 | 17 / 100 | 62 / 100 | 97 / 96 |
| 基座 / 推理 | 88 / 5 | 85 / 5 | 77 / 25 | 33 / 67 | 77 / 97 | 100 / 71 |
| 直接答案 / 直接 | 100 / 79 | 96 / 76 | 100 / 83 | 97 / 100 | 100 / 100 | 100 / 96 |
| 直接答案 / 推理 | 94 / 63 | 77 / 19 | 90 / 42 | 87 / 67 | 92 / 90 | 100 / 79 |
| 通用 CoT / 直接 | 100 / 74 | 100 / 0 | 100 / 50 | 97 / 50 | 100 / 100 | 100 / 93 |
| 通用 CoT / 推理 | 97 / 79 | 88 / 24 | 97 / 75 | 97 / 100 | 100 / 100 | 100 / 96 |
| 缺陷先验 CoT / 直接 | 100 / 74 | 100 / 0 | 100 / 58 | 100 / 17 | 100 / 100 | 100 / 93 |
| 缺陷先验 CoT / 推理 | 97 / 74 | 88 / 38 | 97 / 83 | 97 / 100 | 100 / 100 | 100 / 93 |

<p class="small muted">单元格为“正常准确率 / 异常准确率”（%）。black / brown / white 指三个 bracket_* 类别，plate 指 metal_plate。每类留出异常只有 6–29 张，一两个错误就会明显改变百分比。</p>

![直接答案变体的逐类准确率](../assets/img/per_class_direct.png)

直接答案变体的强项是绝大多数类别接近满分；短板集中在 bracket_black（79）与 bracket_brown（76）的异常召回。这两类也是后续 GRPO / best-of-G 最值得挑题的来源。

## 5. 错误分析：FP 与 FN 讲的故事

对 291 张留出图，把“正常图被判缺陷”记为 FP，把“缺陷图被判正常”记为 FN：

| 模型 / 提示 | FP | FN | 未解析 |
|---|---:|---:|---:|
| 基座 / 直接 | 70 | 17 | 0 |
| 基座 / 推理 | 15 | 47 | 37 |
| 直接答案 / 直接 | 2 | 12 | 0 |
| 直接答案 / 推理 | 4 | 27 | 28 |
| 通用 CoT / 直接 | 1 | 37 | 0 |
| 通用 CoT / 推理 | 6 | 24 | 0 |
| 缺陷先验 CoT / 直接 | 0 | 38 | 0 |
| 缺陷先验 CoT / 推理 | 6 | 22 | 0 |

三个现象：

1. **基座严重偏向“有缺陷”**：直接提示下把 176 张正常图里的 70 张判成缺陷。微调后这一偏向基本消失（直接答案变体 FP=2）。
2. **CoT 变体在直接提示下转向另一侧**：几乎不误报（FP 0–1），但漏掉 37–38 张缺陷图，bracket_brown 的异常准确率掉到 0。它们学到的是“先比较再作答”的行为，不是“更会判别”。
3. **同一模型换提示，错误结构完全改变**。CoT 变体用推理提示时 FP/FN 都降下来，说明训练格式与评估提示对齐，比“有没有 CoT”更重要。

### 5.1 一个具体例子

留出图 `bracket_brown/test/bend_and_parts_mismatch/013.png`，标签是“有缺陷”（A）。8 个设置的回答分成三派：

- 基座直接提示：`A`（对）。
- 直接答案变体：直接提示 `Answer: A.`（对）；推理提示写了一大段“螺丝缺失是缺陷”，最后 `Answer: A.`（对）。
- 两个 CoT 变体：直接提示只输出 `B`；推理提示写“No clear defect ... Answer: B.”（错）。

这个例子说明：**CoT 训练不等于推理能力提升**。`cot_*` 模型在推理提示下能生成通顺的比较，但面对 bracket_brown 的细微缺陷仍会给出错误结论；而直接答案模型在推理提示下反而因为格式不熟而掉点。

想复算：打开 [评估与错误教程](tutorial_03.html)，切换模型 / 提示，核对宏平均与 FP/FN 计数。

## 6. 讨论：CoT 到底起了什么作用

把结果放在一起，最稳的解释是**行为约束 / 正则化**，而不是“判别能力提升”：

- 训练时 CoT 把“先比较、再作答”写进答案分布，模型学会了这个格式。
- 当评估提示也要求“先思考再作答”时，格式对齐，CoT 变体表现好（87–89）。
- 当评估只要求直接作答时，CoT 变体要么只输出字母（丢失训练时的比较行为），要么输出与提示不匹配的长文本，表现掉到 78–80。
- 直接答案变体相反：训练与评估都只要求字母，93.98 最高；一旦要求推理，格式不熟，掉到 74.87。

所以“哪种方法更好”没有单一答案，取决于**评估协议**。课程评分最可能采用直接提示，因此 93.98 是最值得强调的数字；但这不意味着 CoT 没有价值——它在推理提示下确实把基座从 60.73 拉到 88 以上。

## 7. 诚实边界

::: {.callout .danger}
<span class="callout-title">写进报告与 PPT 的限定</span>

- **GRPO 未真实训练**：16 GB 本机不可行；best-of-G 只是推理时重排，不是策略优化。
- **GRPO 信号可能不足**：SFT 已 94%，G=8 时约 61% 的组全对、优势为 0；必须先选难题 / 弱模型 / 动态采样。
- **CoT 是合成监督**：按标签与 mask 程序化生成，不代表模型真实观察或推理。
- **留出集非官方测试集**：异常训练样本来自原测试集的一部分，分布不同；93.98% 不能与论文数字直接比。
- **单 seed / 小样本**：每类留出缺陷 6–29 张，connector 仅 6 张；1 个百分点不显著。
- **Windows 显存读数**：整卡比 PyTorch 分配峰值高约 4 GB；报告用两个口径并说明。
- **课程框架限制**：LlamaFactory 0.9.5.dev0（commit `436d26b`）不带 GRPO；TRL 版本与课程版不同，复现需固定版本。
:::

## 术语表

<dl class="terms">
<div class="term"><dt>SFT</dt><dd>Supervised Fine-Tuning，用“输入 → 目标输出”配对数据做监督微调。</dd></div>
<div class="term"><dt>LoRA</dt><dd>Low-Rank Adaptation，冻结原权重，只训练低秩旁路矩阵；显存与存储开销小。</dd></div>
<div class="term"><dt>CoT</dt><dd>Chain of Thought，让模型先写中间推理再给答案；本项目的 CoT 是模板生成的合成文本。</dd></div>
<div class="term"><dt>VQA</dt><dd>Visual Question Answering，图像 + 问题 → 答案；本项目是二选一的是否缺陷题。</dd></div>
<div class="term"><dt>宏平均</dt><dd>先算每类 <code>(正常准确率 + 异常准确率) / 2</code>，再对六类取平均；避免正常图多导致虚高。</dd></div>
<div class="term"><dt>strict</dt><dd>更严格的格式判定：回答必须完全符合该提示要求的格式，否则记为不合格。</dd></div>
<div class="term"><dt>FP / FN</dt><dd>假阳性（正常判缺陷）/ 假阴性（缺陷判正常）。</dd></div>
<div class="term"><dt>best-of-G</dt><dd>同一问题采样 G 条回答，用奖励函数选一条；是推理时重排，不更新模型。</dd></div>
<div class="term"><dt>GRPO</dt><dd>Group Relative Policy Optimization，用组内相对奖励代替 critic 的强化学习算法。</dd></div>
<div class="term"><dt>RLVR</dt><dd>Reinforcement Learning with Verifiable Rewards，用可规则验证的奖励做强化学习。</dd></div>
</dl>

<p class="small muted">下一站：<a href="reproduce.html">2 小时复现</a>，或 <a href="grpo.html">GRPO Bonus</a>。原始报告与逐题记录在项目 <code>deliverables/</code>。</p>
