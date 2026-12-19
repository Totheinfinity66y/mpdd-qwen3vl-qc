# GRPO for Visual Defect Detection on MPDD

How does group relative policy optimization (GRPO) affect direct answers and chain-of-thought (CoT) responses in industrial inspection? We compare supervised fine-tuning (SFT) and GRPO for **Qwen3-VL-4B-Instruct** using paired reference and query images from the Metal Parts Defect Detection (MPDD) dataset.

## Main results

Direct GRPO detected three additional defects while keeping seven false alarms. Both CoT GRPO policies corrected four false alarms and missed five additional defects. Adding a location reward increased the number of CoT steps with nonzero gradients from 13 to 20 out of 96. The two CoT policies agreed on every binary decision.

| Response and method | Macro balanced accuracy | Macro recall | Macro F1 | Missed defects | False alarms |
|:---|---:|---:|---:|---:|---:|
| Direct SFT | 90.99% | 86.17% | 88.30% | 15 | 7 |
| Direct GRPO | **92.18%** | **88.64%** | **90.21%** | **12** | 7 |
| CoT SFT | 85.44% | 73.79% | 77.19% | 30 | 5 |
| CoT GRPO | 83.05% | 66.65% | 71.86% | 35 | **1** |
| CoT GRPO with location reward | 83.05% | 66.65% | 71.86% | 35 | **1** |

All runs used the same 115 defective and 176 normal images across six categories. These are single-seed observations. Only seven decisions changed within Direct (five corrections and two regressions, exact two-sided McNemar p = 0.453). The results do not establish a general improvement.

[Methods and analysis](docs/study.md) · [Reproduction guide](docs/reproduction.md) · [Overall scores](results/format_comparison.csv) · [Category scores](results/format_categories.csv) · [Training diagnostics](results/format_training.csv)

## Experiments

The notebooks run independently in a fresh Kaggle session with internet access and one CUDA GPU. Each downloads a pinned revision of the training code. The full experiment can run without the pilot or temperature study.

| Notebook | Purpose | Evaluation |
|---|---|---|
| [01 · Pilot](notebooks/01_grpo_pilot.ipynb) | Check both reward functions over 8 steps each | 24 images |
| [02 · Temperature ablation](notebooks/02_temperature_ablation.ipynb) | Compare 1.2 and 1.4 over 24 steps each | Training diagnostics only |
| [03 · Training and evaluation](notebooks/03_grpo_training_and_evaluation.ipynb) | Train both policies for 96 steps each | 291 images |
| [04 · Direct-answer comparison](notebooks/04_direct_grpo.ipynb) | Train the direct adapter for 96 steps with the combined reward and compare with the archived CoT results | 291 images |

Notebook 04 exports `direct_vs_cot.csv` with separate SFT and GRPO rows for each response format. The tables above include the additional CoT location-reward condition. Direct answers contain no location text, so the two reward functions coincide for that format.

## CPU checks

From the repository root, use Python 3.10 or later. The first command downloads and verifies the annotation files. Neither model weights nor raw images are needed for the tests.

```bash
python scripts/prepare.py
python -m unittest discover -s tests -v
```

To regenerate the three original CoT tables from notebook 03, run the following command with the compact log archive produced by notebook 03.

```bash
python scripts/summarize.py path/to/full-run-logs.zip --out runs/recomputed
```

## Data and attribution

- [MPDD annotations and split](https://github.com/Totheinfinity66y/mpdd-qwen3vl-qc/tree/9129612fce17a9a671e2a570eb9d22baf3b3497d/data) and [SFT adapters](https://github.com/Totheinfinity66y/mpdd-qwen3vl-qc/releases/tag/lora-v1.0) come from the upstream MPDD Qwen3-VL project. This repository extends its evaluation setup and existing pilot code.
- [MPDD image distribution](https://huggingface.co/datasets/xcyao00/MMR-AD) and [Qwen3-VL-4B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct) are obtained from their respective sources. Refer to the upstream terms before redistributing data or weights.
- The implementation uses [TRL GRPOTrainer 0.26.2](https://huggingface.co/docs/trl/v0.26.2/en/grpo_trainer). GRPO was introduced in [DeepSeekMath](https://arxiv.org/abs/2402.03300).

The repository includes source code, notebooks and aggregate results. Raw images, checkpoints, per-image predictions and training logs are excluded.
