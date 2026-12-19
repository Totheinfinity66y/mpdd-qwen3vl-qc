# MPDD Qwen3-VL 质检大模型微调

在单卡 16 GB 笔记本上，用 **Qwen3-VL-4B-Instruct + LoRA SFT** 把通用多模态模型微调成工业缺陷 VQA 质检助手。数据为 MPDD 六类金属件，留出集 291 张，六类均衡准确率最高 **93.98%**（基座 71.78%）。

本仓库同时包含**实验结果、模型架构/训练配置、训练标注与划分、12 张样例图、6 页离线手册、3 份 marimo 教程与 6 篇方法学说明**。LoRA adapter 权重已在 [Release lora-v1.0](https://github.com/Totheinfinity66y/mpdd-qwen3vl-qc/releases/tag/lora-v1.0) 发布；MPDD 原始图像与合并后的完整模型权重因体积和再分发许可不在此仓库。

![准确率矩阵](deliverables/figures/accuracy_matrix.png)

## 结果

| 设置 | 模型 / 提示 | 宏平均 |
|---|---|---:|
| `base-direct-262k` | 基座 / 直接 | 71.78 |
| `base-reasoning` | 基座 / 推理 | 60.73 |
| `ft-direct-direct` | 微调·直接答案 / 直接 | **93.98** |
| `ft-direct-reasoning` | 微调·直接答案 / 推理 | 74.87 |
| `ft-cot-generic-direct` | 微调·通用 CoT / 直接 | 80.27 |
| `ft-cot-generic-reasoning` | 微调·通用 CoT / 推理 | 87.74 |
| `ft-cot-prior-direct` | 微调·缺陷先验 CoT / 直接 | 78.46 |
| `ft-cot-prior-reasoning` | 微调·缺陷先验 CoT / 推理 | 88.89 |

指标为六类均衡准确率：每类 `(正常准确率 + 异常准确率) / 2`，再对六类取宏平均。另有 `base-direct`（1,003,520 像素留档）71.46。逐题回答、分类准确率与元数据在 [`deliverables/results/`](deliverables/results/)，汇总见 [`deliverables/summary.csv`](deliverables/summary.csv)。

Bonus 阶段在同一 291 张留出集上、**组员配对 NF4/512² 协议**下对 SFT adapter 做真实 GRPO：Direct 90.99%→92.18%（269→272 题，McNemar p=0.453）、CoT 85.44%→83.05%（256→255 题，p=1.0）；加入位置奖励不改变二元决策，只把非零梯度步数 13→20。该协议与本仓库 bf16 成绩**不可跨协议相减**，详见 [`docs/report.md`](docs/report.md) 第 8 节与 [`bonus/`](bonus/)。

## 仓库内容

| 路径 | 内容 |
|---|---|
| [`collab/`](collab/) | 6 页离线手册（`dist/index.html`）、共享 CSS/JS、3 份 marimo 教程与 GRPO 奖励工作纸 |
| [`collab/methodology/`](collab/methodology/) | 6 篇面向研究者与工程师的方法学说明：任务建模、基座与视觉输入、LoRA、SFT 数据与训练、评测与统计、GRPO；38 条原文引文、26 张原论文图表截图；导读见 [`collab/methodology/README.md`](collab/methodology/README.md) |
| [`bonus/`](bonus/) | 组员 GRPO Bonus 材料归档：结果 CSV、复现代码（notebooks/scripts）、实验日志（experiment/verification/sft/grpo/updates、groups.jsonl、summary）、24 张短测说明，以及 `MPDD_GRPO阶段报告.docx`；无权重 |
| [`deliverables/`](deliverables/) | 9 组评估的 `accuracy.csv`、逐题 `answers.json`、`metadata.json`、4 张图（含 `grpo_overview.png`），以及 [`logs/`](deliverables/logs/) 训练日志与 loss |
| [`data/`](data/) | MPDD 训练标注、划分、291 题留出题库、12 张样例图；数据卡见 [`data/README.md`](data/README.md) |
| [`configs/`](configs/) | 三种 LoRA 训练 YAML、实际 adapter 配置、模型结构配置 |
| [`scripts/`](scripts/) | 数据构建与划分、训练/合并配置生成、评估、重算与绘图脚本 |
| [`docs/`](docs/) | [实验报告](docs/report.md)、[模型架构与训练设置](docs/architecture.md) |

## 快速开始

```bash
git clone <this-repo>
cd mpdd-qwen3vl-qc
# 直接双击打开
collab/dist/index.html
```

- 30 分钟读懂：`collab/dist/index.html` → `handbook.html`
- 方法学说明：从 [`collab/methodology/README.md`](collab/methodology/README.md) 开始，按 01 → 06 阅读
- 2 小时复现：`collab/dist/reproduce.html`
- 数据/评估教程：`collab/dist/tutorial_01.html`、`tutorial_03.html`
- GRPO 奖励设计：`collab/dist/grpo.html`、`tutorial_04.html`

手册是纯静态 HTML，`file://` 下可用；WASM 教程首次打开需要联网加载 Pyodide。

## 加载 LoRA

从 [Release lora-v1.0](https://github.com/Totheinfinity66y/mpdd-qwen3vl-qc/releases/tag/lora-v1.0) 下载并解压对应变体的压缩包（`lora-direct.zip`、`lora-cot_generic.zip`、`lora-cot_prior.zip`），然后用 `peft` 加载到基座上：

```python
import torch
from peft import PeftModel
from transformers import AutoModelForImageTextToText, AutoProcessor

base_id = "Qwen/Qwen3-VL-4B-Instruct"
revision = "ebb281ec70b05090aa6165b016eac8ec08e71b17"
base = AutoModelForImageTextToText.from_pretrained(
    base_id, revision=revision, dtype=torch.bfloat16, device_map="auto"
)
model = PeftModel.from_pretrained(base, "lora-direct")
processor = AutoProcessor.from_pretrained(base_id, revision=revision)
```

`adapter_config.json` 中的 `base_model_name_or_path` 已改写为 `Qwen/Qwen3-VL-4B-Instruct`。课程评估脚本不能直接加载 LoRA adapter，需要先用 `llamafactory-cli export` 合并为完整模型，步骤见 `collab/dist/reproduce.html` 的“合并”一节。

## 数据与权重

- **训练标注**：`data/sft/` 三种答案格式各 1,389 条，路径使用 `mpdd/` 与 `references512/` 相对前缀。
- **获取原图**：MPDD（`xcyao00/MMR-AD`，`mpdd.zip`，SHA-256 `017f808398011a01bd9c559cda9f3d9d572e270b210512b48f1f062cd02a7b8c`）。
- **未发布**：MPDD 原始图像/mask/参考图（约 1.8 GB）、合并权重（每个约 8.8 GB）。
- **训练日志与 loss**：[`deliverables/logs/`](deliverables/logs/) 含三个变体的训练与合并日志、`trainer_log_*.jsonl`（每 5 步 loss/lr）、`trainer_state_*.json`、`train_results_*.json`、GPU 采样 CSV 与 `training_loss_*.png`；汇总见 [`deliverables/logs/README.md`](deliverables/logs/README.md)，loss 曲线见 [`deliverables/figures/loss_curves.png`](deliverables/figures/loss_curves.png)。训练日志中的本机绝对路径已替换为 `<PROJECT_ROOT>/`。
- **方法相关**：实验报告与设置见 [`docs/`](docs/)，6 篇方法学说明见 [`collab/methodology/`](collab/methodology/README.md)，实现脚本见 [`scripts/`](scripts/)。
- **LoRA adapter**：[Release lora-v1.0](https://github.com/Totheinfinity66y/mpdd-qwen3vl-qc/releases/tag/lora-v1.0) 发布三个最终 adapter：`lora-direct.zip`（`direct`）、`lora-cot_generic.zip`（`cot_generic`）、`lora-cot_prior.zip`（`cot_prior`），每个约 132 MB 权重；校验和见同一 Release 的 [`SHA256SUMS.txt`](https://github.com/Totheinfinity66y/mpdd-qwen3vl-qc/releases/download/lora-v1.0/SHA256SUMS.txt)。
- **样例**：`data/samples/` 含 6 类 × 正常/异常共 12 张图与标注清单。

## 方法与诚实边界

- 基座 Qwen3-VL-4B-Instruct；LoRA r=16、alpha=32、dropout=0.05、`target=all`，冻结视觉塔与投影层；bf16；522 步。
- 留出集是**内部划分**，不是 MPDD 官方测试集；异常训练图来自原测试集的一部分。
- 单 seed、单次分层划分；`connector` 留出异常仅 6 张，百分比方差大；八组结果的 95% 置信区间见 [05 篇评测方法学说明](collab/methodology/05_evaluation.md)。
- CoT 是按标签与 mask 程序化生成的**合成监督**，不代表模型真实推理。
- Bonus 的**真实 GRPO 已执行**（TRL 0.26.2 `GRPOTrainer`，Tesla T4/NF4/512² 配对协议）：Direct 宏平均 90.99%→92.18%、CoT 85.44%→83.05%；结果、复现代码与日志在 [`bonus/`](bonus/)，报告见 [`docs/report.md`](docs/report.md) 第 8 节。注意其 SFT 基线来自 NF4/512² 协议，与本仓库 bf16 成绩不可跨协议相减。

## 方法学说明

`collab/methodology/` 的六篇说明面向熟悉 Transformer、LoRA、SFT 与强化学习的读者，每一节写清本实验的做法、文献依据、配置值与代价：

| 篇 | 主题 |
|---|---|
| [01 任务与问题建模](collab/methodology/01_task_and_problem.md) | AnomalyGPT / WinCLIP / MMAD 的位置、MPDD、提示模板来源、有监督重划分 |
| [02 基座与视觉输入](collab/methodology/02_backbone_and_vision_input.md) | Qwen3-VL-4B 结构、516 个视觉位置、262144 像素与显存、冻结范围 |
| [03 LoRA](collab/methodology/03_lora.md) | `lora_target: all` 的实际边界、r=16 配置、33,030,144 参数复算、合并 |
| [04 SFT 数据与训练](collab/methodology/04_sft_data_and_training.md) | 三种答案格式的生成规则、合成 CoT 与文献的距离、损失屏蔽、提示对齐 |
| [05 评测与统计](collab/methodology/05_evaluation.md) | 均衡准确率与 60% 验收线、与 AUROC 的口径差别、误报漏报、bootstrap 区间 |
| [06 GRPO](collab/methodology/06_grpo.md) | DeepSeekMath / R1 / DAPO / Dr. GRPO、零奖励方差组估计、本地奖励契约、16 GB 最小设置 |

## 许可

- 代码（`collab/assets/js`、`collab/build.py` 等）：MIT，见 [`LICENSE`](LICENSE)。
- 文档、报告、教材与方法学说明：CC BY 4.0，见 [`LICENSE-docs`](LICENSE-docs)。方法学说明中的截图与表格版权归各原论文作者。
- 数据标注与样例图遵循 MPDD 原始数据集条款；如不允许再分发样例图，请删除 `data/samples/*.png`。

## 作者

GitHub：[@Totheinfinity66y](https://github.com/Totheinfinity66y)
