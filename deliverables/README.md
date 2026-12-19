# 结果 · 9 组评估

留出集 291 张（176 正常 + 115 异常）。指标为六类均衡准确率：每类先算 `(正常准确率 + 异常准确率) / 2`，再对六类取宏平均。

## 主结果（8 组）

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

留档设置：`base-direct`（基座 / 直接，`image_max_pixels=1003520`）宏平均 **71.46**。它不计入报告主表。

## 目录

```
deliverables/
├── summary.csv                 # 9 个设置的宏平均
├── figures/                    # 3 张结果图（含 loss_curves.png）
├── logs/                       # 训练/合并日志、loss、GPU 采样、trainer_state 与单变体 loss 图
└── results/<setting>/
    ├── accuracy.csv            # 六类正常/异常准确率、宏平均
    ├── accuracy_with_strict.csv# 仅 base-direct 有
    ├── answers.json            # 291 条逐题回答
    └── metadata.json           # 模型/数据路径、校验和、重叠计数
```

`answers.json` 的路径字段已改为相对路径；`metadata.json` 中仍保留 `work/...` 形式的实验相对路径，表示原始实验目录，不指向本仓库文件。

## 读法

- 主指标列名为 `Anomaly Detection`；`strict_format_accuracy` 只在格式不合格时与主指标不同。
- 逐题记录含 `response`、`gpt_answer`、`correct_answer`、`format_valid`，可直接重算宏平均或做 FP/FN 分析。
- 8 组主评估的训练/留出重叠数均为 0（见 `metadata.json` 的 `training_overlap_count`）。
- 图 `accuracy_matrix.png` 为 8 组宏平均；`loss_curves.png` 为三种训练格式；`per_class_direct.png` 为直接答案变体逐类结果。
- 训练日志的文件说明、loss 汇总与脱敏方式见 [`logs/README.md`](logs/README.md)；数据构建、配置生成、评估与绘图脚本见 [`../scripts/`](../scripts/)。

## 诚实边界

- 291 张是内部留出集，不是 MPDD 官方测试集；异常训练样本来自原测试集的一部分。
- 单 seed、单次分层划分；`connector` 留出异常仅 6 张，百分比方差大。
- CoT 文本为程序化合成监督，不代表模型真实推理。
- Bonus 的真实 GRPO 由组员在 Tesla T4 上按 NF4/512² 配对协议执行（Direct 90.99→92.18、CoT 85.44→83.05），结果与日志见 [`bonus/`](../bonus/)，报告见 [`docs/report.md`](../docs/report.md) 第 8 节。该协议的 SFT 基线与本仓库 bf16 成绩不可跨协议相减。
