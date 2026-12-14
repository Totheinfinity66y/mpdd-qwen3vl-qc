# experiment18 训练日志与 loss

三个变体（`direct` / `cot_generic` / `cot_prior`）各训练 522 步（3 epoch）；每个变体的 LoRA 配置与数据集见 [`configs/`](../../configs/) 和 [`data/`](../../data/)。

## 文件

| 文件 | 内容 |
|---|---|
| `train_<变体>.log` | LlamaFactory 训练控制台日志（含每一步/每 5 步的 loss、学习率、checkpoint 保存、最终训练汇总） |
| `export_<变体>.log` | LlamaFactory 合并（`export`）控制台日志 |
| `trainer_log_<变体>.jsonl` | 训练框架的逐条日志 JSONL：`current_steps`、`loss`、`lr`、`epoch`、`elapsed_time`、`remaining_time`（前 522 步中每 5 步一条） |
| `trainer_state_<变体>.json` | Trainer 状态：`global_step`、`log_history`、`num_train_tokens_seen` 等 |
| `train_results_<变体>.json` | 训练结果汇总：`train_loss`、`train_runtime`、`train_samples_per_second`、`train_steps_per_second` |
| `training_loss_<变体>.png` | 训练框架根据 `trainer_log` 自动绘制的单变体 loss 曲线 |
| `gpu_<变体>.csv` | 训练期间约 1 Hz 的整卡显存与利用率采样：`timestamp, memory.used [MiB], utilization.gpu [%]` |

合并后的 loss 对比图见 [`../figures/loss_curves.png`](../figures/loss_curves.png)（移动平均后按 log 纵轴绘制）。

## loss 汇总

`trainer_log_<变体>.jsonl` 中带 `loss` 字段的记录共 104 条（步 5, 10, …, 520；步 522 为训练结束记录，不含 loss）。

| 变体 | 首条 loss（step 5） | 末条 loss（step 520） | 最低 loss（step） | 训练耗时（日志） | `train_results.train_loss` | `train_results.train_runtime` |
|---|---:|---:|---:|---:|---:|---:|
| `direct` | 5.8885 | 0.0126 | 0.0034（375） | 2:31:11 | 0.197243 | 9071.4 s（2.52 h） |
| `cot_generic` | 4.5910 | 0.0106 | 0.0045（490） | 3:38:10 | 0.194756 | 13090.2 s（3.64 h） |
| `cot_prior` | 4.4859 | 0.0062 | 0.0032（425） | 3:04:07 | 0.199787 | 11047.1 s（3.07 h） |

## 脱敏说明

- `train_*.log` 与 `export_*.log` 中的本机项目目录绝对路径已统一替换为 `<PROJECT_ROOT>/`，其余文本和换行保持原样；三个训练日志各 59 处、三个合并日志各 23 处。
- `trainer_log_*.jsonl`、`trainer_state_*.json`、`train_results_*.json`、`gpu_*.csv` 与 `training_loss_*.png` 未含本机路径，按实验结果原样保存。
- 原始未脱敏日志保留在本地实验目录，未修改。
