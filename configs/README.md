# 配置

## 训练

| 文件 | 数据 | 输出 |
|---|---|---|
| `train_direct.yaml` | `mpdd_sft_direct` | `runs/experiment18/train/direct` |
| `train_cot_generic.yaml` | `mpdd_sft_cot_generic` | `runs/experiment18/train/cot_generic` |
| `train_cot_prior.yaml` | `mpdd_sft_cot_prior` | `runs/experiment18/train/cot_prior` |

路径已改为仓库相对路径：`models/Qwen3-VL-4B-Instruct`、`data`、`runs/`。把 `models/` 放好基座、把 `data/sft/` 配好后即可用 LlamaFactory 运行。

## LoRA

`adapter_config_{direct,cot_generic,cot_prior}.json` 是训练结束时的实际 PEFT 配置（r=16、alpha=32、dropout=0.05、target modules 为 q/k/v/o/gate/up/down）。`base_model_name_or_path` 已改为 `models/Qwen3-VL-4B-Instruct`。

## 模型与生成

- `model_config.json`：合并后模型的官方结构配置（Qwen3-VL-4B）。
- `generation_config.json`：合并时保存的生成参数。

## 未包含

- `adapter_model.safetensors`（每个约 132 MB）与合并权重（每个约 8.8 GB）。
- checkpoint、tensorboard。

训练日志与 loss 位于 [`deliverables/logs/`](../deliverables/logs/README.md)；配置生成与运行脚本见 [`scripts/configs.py`](../scripts/configs.py)。
