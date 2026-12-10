# 分级文献清单

<p class="lead">只给清单，不组织 journal club。按“先能听懂 → 再能复现 → 最后能设计奖励”排序；每篇标清为什么读、读哪节、预计多久、对应项目哪一步、读完能回答什么。愿意深入的人自取，不强制写笔记。</p>

::: {.callout .note}
<span class="callout-title">使用规则（组内约定）</span>

- **清单本身是主产物。** 不设固定主讲、不单独安排文献讨论会、不强制每人写笔记。
- 想深入的人：第 0/1 层各选 1 篇、第 2 层至少 1 篇，在 <code>team/notes/</code> 写一页“三问笔记”。不写也不影响进度。
- 组会上有人主动分享，最多 3 分钟；讲不清的段落标“待核对”，不展开成正式讨论。
- 每篇都标了“对应项目哪一步”，避免读完不知道用在哪。
:::

## 第 0 层：30 分钟建立直觉 {#layer0}

不读原文也能听懂汇报。先建立“模型长什么样、微调在做什么”的图景。

| 资源 | 为什么读 | 读哪节 | 时间 | 对应项目 | 读完能回答 |
|---|---|---|---:|---|---|
| Jay Alammar, *The Illustrated Transformer* | 注意力与 Transformer 的可视化直觉，比公式好入口 | 全文 | 20 min | 0 选题 | 为什么模型能“看图 + 读问题” |
| HuggingFace LLM Course / smol-course | 预训练 → SFT → 偏好对齐的全景 | SFT / 微调两章 | 30 min | 1 环境、5 配置 | SFT 与预训练差在哪 |
| LLaMA-Factory 文档（SFT、LoRA、多模态） | 我们实际用的工具：YAML 字段、LoRA 配置、多模态模板 | 快速开始 + LoRA 配置 | 20 min | 5 配置、6 训练 | 一份训练 YAML 每个字段在干什么 |
| 课程作业说明 `reference/大作业选题-多模态质检大模型微调_2026.md` | 任务边界、提交物、Bonus 要求 | 全文 | 10 min | 0 选题 | 60% 验收线、要交哪四样东西 |

## 第 1 层：微调主线（必读 4 篇） {#layer1}

| 论文 | 为什么读 | 读哪节 | 时间 | 对应项目 | 读完能回答 |
|---|---|---|---:|---|---|
| Vaswani et al., *Attention Is All You Need* (2017), [arXiv:1706.03762](https://arxiv.org/abs/1706.03762) | 模型结构的最小共识 | §3–4，其余跳过 | 30 min | 1 环境 | 注意力、残差、位置编码各解决什么 |
| Brown et al., *Language Models are Few-Shot Learners* (2020), [arXiv:2005.14165](https://arxiv.org/abs/2005.14165) | 为什么“预训练 + 提示”不够，需要微调 | §1–2 | 20 min | 4 基线 | 基座 71.78% 的能力边界从哪来 |
| Ouyang et al., *Training language models to follow instructions with human feedback* (2022), [arXiv:2203.02155](https://arxiv.org/abs/2203.02155) | SFT → RM → PPO 的标准三段式；GRPO 的前身语境 | §2–3 | 40 min | 6 训练、9 GRPO | SFT 在整条对齐流水线里的位置 |
| Hu et al., *LoRA: Low-Rank Adaptation of Large Language Models* (2021), [arXiv:2106.09685](https://arxiv.org/abs/2106.09685) | 我们为什么选 LoRA、rank / alpha 在做什么 | §1–4 | 40 min | 5 配置、6 训练 | 为什么 0.74% 参数也能改变行为 |

**可选（按需）**

- Dettmers et al., *QLoRA* (2023), [arXiv:2305.14314](https://arxiv.org/abs/2305.14314)：§3 的 4-bit NormalFloat / 双量化 / paged optimizer，看显存极限还能怎么压。
- Han et al., *Parameter-Efficient Fine-Tuning for Large Models: A Comprehensive Survey* (2024), [arXiv:2403.14608](https://arxiv.org/abs/2403.14608)：PEFT 全景，适合写“算法选型”对比表。

## 第 2 层：GRPO / RLVR（必读 3–4 篇 + 1 个工程教程） {#layer2}

| 论文 / 资源 | 为什么读 | 读哪节 | 时间 | 对应项目 | 读完能回答 |
|---|---|---|---:|---|---|
| Shao et al., *DeepSeekMath* (2024), [arXiv:2402.03300](https://arxiv.org/abs/2402.03300) | GRPO 的出处：去掉 critic、组内相对优势 | §4.1–4.2 | 45 min | 9 GRPO | 为什么不用 value model 也能算优势 |
| DeepSeek-AI, *DeepSeek-R1* (2025), [arXiv:2501.12948](https://arxiv.org/abs/2501.12948) | RLVR 的工程配方：规则奖励、R1-Zero、aha moment | §2.1–2.3 + §3 | 45 min | 9 GRPO | 规则奖励能做什么、什么时候会“训歪” |
| Yu et al., *DAPO* (2025), [arXiv:2503.14476](https://arxiv.org/abs/2503.14476) | 动态采样、clip-higher、token-level loss；解释“全对/全错组无梯度” | §3.1–3.4 | 40 min | 9 GRPO | 零方差组为什么要过滤或重采样 |
| Liu et al., *Dr. GRPO* (2025), [arXiv:2503.20783](https://arxiv.org/abs/2503.20783) | 长度偏差与难度偏差；为什么不能无脑除以 std | §2–3 | 30 min | 9 GRPO、10 报告 | 我们的奖励函数哪里可能“推长错误答案” |
| 工程教程（三选一）：TRL `GRPOTrainer` 文档 / Unsloth GRPO 指南 / `open-r1` / `TinyZero` | 把公式落到代码；看最小可复现实验 | 快速开始 + 一个 notebook | 60–90 min | 9 GRPO | 一次 GRPO step 的输入、输出、显存各是什么 |

**可选（按需）**

- RLVR 综述 [arXiv:2507.04136](https://arxiv.org/abs/2507.04136)：把“可验证奖励”的边界与失败模式串起来。
- *RL for LLM Post-Training* 综述 [arXiv:2407.16216](https://arxiv.org/abs/2407.16216)：PPO / DPO / GRPO 的关系与取舍。
- Lightman et al., *Let's Verify Step by Step* (2023), [arXiv:2305.20050](https://arxiv.org/abs/2305.20050)：过程奖励与结果奖励的差别；对应我们 `r_reason` 的讨论。

## 第 3 层：任务与应用（按需） {#layer3}

| 资源 | 用途 | 读完能回答 |
|---|---|---|
| Jezek et al., *Deep learning-based defect detection of metal parts* (ICUMT 2021), [doi:10.1109/ICUMT54235.2021.9631567](https://doi.org/10.1109/ICUMT54235.2021.9631567) | MPDD 数据集出处与任务背景 | 六个类别、缺陷子类型、原始任务定义 |
| Qwen3-VL-4B-Instruct 模型卡 / Qwen 技术报告（以官方发布为准） | 基座能力、输入分辨率、视觉 token | 为什么 262144 像素是显存与分辨率的折中 |
| LLaVA ([arXiv:2304.08485](https://arxiv.org/abs/2304.08485))、LLaVA-Med ([arXiv:2306.00890](https://arxiv.org/abs/2306.00890))、Med-Flamingo ([arXiv:2307.15189](https://arxiv.org/abs/2307.15189)) | 把 VQA 缺陷检测迁移到生物医学影像的参照 | “图像 + 问题 + 可验证答案”在医学影像怎么落地 |
| PatchCore ([arXiv:2106.08265](https://arxiv.org/abs/2106.08265))、MVTec AD ([arXiv:1901.07042](https://arxiv.org/abs/1901.07042)) | 传统“分数型”异常检测与 VQA 的对比 | 为什么“给分数”与“给诊断”是两种产品形态 |

## 工程教程：媒介特色与可借鉴点

这一节不是必读论文，而是**做法**的来源。我们不做完整课程，只借四件事：一个 notebook 一个实验、结果先于理论、每步有产物、显式写算力。

| 资源 | 媒介特色 | 我们可以借鉴什么 |
|---|---|---|
| Unsloth GRPO 指南 / Colab notebooks | 一个 notebook 一个实验；低显存；直接展示训练前后输出；显式写 VRAM | 把“数据 → 训练 → 评估”拆成可独立运行的 notebook；每个实验标注显存与耗时；先给 before/after 样例 |
| TRL `GRPOTrainer` 文档、Alignment Handbook | 配置驱动、脚本化、可复现；训练与评估分离 | 用 YAML / JSON 固定超参；训练、合并、评估各自一条命令；结果目录带 metadata |
| `open-r1` | 分阶段流水线（蒸馏 → 纯 RL → SFT + RL）；每阶段有明确产物与 leaderboard | 用“阶段门”组织教程：每步有输入 / 输出 / 验收；结果表统一口径；失败可回退 |
| `TinyZero` | 极小代码库、单一任务、reward 曲线 | 做一个“最小 GRPO 教学单元”（文本-only 或 20 题子集），先跑通机制再谈规模 |
| Karpathy nanoGPT / LLM101n | 从零构建、渐进式、边写边讲 | 教程按“先跑通最小例子，再逐层加组件”组织；不一次讲完所有理论 |
| fast.ai | 先给能跑的结果，再拆原理（top-down） | 手册第 1 节先展示 93.98% 与三张图，再解释 LoRA / CoT；降低畏难 |
| 3Blue1Brown / 可视化解释 | 用一个动画讲清一个概念 | GRPO 页用“组内奖励 → 均值 → 优势”的条形图；比公式更易记 |
| DeepSeek-R1 论文 / 博客 | “aha moment”叙事 + reward 曲线 + 样例输出 | 汇报开场用“基座误报 70 张正常图 → 微调后 2 张”的对比，而不是先讲公式 |

::: {.callout .tip}
<span class="callout-title">取舍</span>

我们只借四件事：**一个 notebook 一个实验、结果先于理论、每步有产物、显式写算力。** 不做完整课程，也不要求每个人把论文从头读到尾。
:::

## 阅读与项目的映射

| 项目步骤 | 最该读 | 读到什么程度 |
|---|---|---|
| 0 选题与评分对齐 | 课程说明、第 0 层 | 能复述 60% 线、提交物、Bonus |
| 1 环境 / 模型 / 数据 | Transformer 图解、LLaMA-Factory 快速开始 | 能解释模型输入是什么 |
| 2 数据理解与划分 | MPDD 论文、mask 可视化 notebook | 能说清 888 / 176 / 282 与 291 |
| 3 VQA 构建 | LLaVA 系列（选读）、数据 schema | 能画出“图 + 问题 + 选项”的样本 |
| 4 基线评估 | GPT-3 论文 §1–2 | 能解释基座为什么只有 71.78 |
| 5 SFT / LoRA 配置 | LoRA §1–4、QLoRA（选读） | 能解释 rank / alpha / target |
| 6 训练与日志 | LLaMA-Factory 文档、loss 曲线 | 能判断 loss 是否正常 |
| 7 CoT 变体 | InstructGPT §2–3、课程 CoT 段 | 能解释三种答案格式的差别 |
| 8 评估与错误分析 | 本手册 §4–5 | 能复算宏平均、解释 FP / FN |
| 9 GRPO 奖励 + best-of-G | DeepSeekMath §4、R1 §2–3、DAPO §3、Dr. GRPO §2–3 | 能写出一页奖励设计并指出刷分路径 |
| 10 报告 / PPT / Demo | 全部 | 能 3 分钟讲清方法与结果 |

## “三问笔记”模板（可选，不强制）

如果有人愿意写，一页就够，放在 `team/notes/<姓名>-<论文简称>.md`：

```markdown
# <论文标题> · 三问笔记

1. 它解决什么问题？（一句话，不用术语）
2. 方法核心是什么？（一张图或三行伪代码）
3. 我们能用什么？（对应项目哪一步；不能用的地方也写）

不确定 / 待核对的段落：
- ...
```

::: {.callout .warn}
<span class="callout-title">不要编造引用</span>

如果让 Agent 帮忙压缩论文，只给它标题、摘要或你实际读过的段落，并要求它把“没读到 / 不确定”的地方标出来。没有原文支撑的结论不要写进报告。
:::

<p class="small muted">阅读顺序建议：第 0 层 → LoRA 论文 → DeepSeekMath §4 → DAPO §3。其余按角色取用。</p>
