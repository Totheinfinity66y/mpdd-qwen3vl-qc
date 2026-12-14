# 模型架构与训练设置

![pipeline](../collab/assets/img/pipeline.svg)

## 基座

`Qwen3-VL-4B-Instruct`，架构类 `Qwen3VLForConditionalGeneration`。公开版不包含权重，只保留官方 `config.json`：

| 部分 | 关键参数 |
|---|---|
| 文本塔 | 36 层，hidden 2,560，32 heads / 8 KV heads，FFN 9,728，vocab 151,936 |
| 位置编码 | mRoPE，`mrope_section=[24,20,20]`，`rope_theta=5,000,000` |
| 视觉塔 | depth 24，hidden 1,024，patch 16，spatial merge 2，deepstack 索引 5/11/17 |
| 连接 | 视觉输出 1,024 → 文本 2,560；图像 token 151655，视频 token 151656 |
| 精度 | bf16 |

完整配置见 [`configs/model_config.json`](../configs/model_config.json)。

## LoRA

三种答案格式使用完全相同的 LoRA 结构，只更换训练标注：

| 项 | 值 |
|---|---|
| `r` / `alpha` / `dropout` | 16 / 32 / 0.05 |
| `lora_target` | `all`（q/k/v/o + gate/up/down projection） |
| 冻结 | 视觉塔、视觉-语言投影层 |
| 可训练参数 | **33,030,144**（约 0.74%） |
| 总参数（约） | 4.46 B |

实际 adapter 配置见 [`adapter_config_direct.json`](../configs/adapter_config_direct.json)、`adapter_config_cot_generic.json`、`adapter_config_cot_prior.json`。

## 训练

- `stage: sft`，LlamaFactory 0.9.5.dev0，`template: qwen3_vl_nothink`
- `image_max_pixels: 262144`，`cutoff_len: 2048`
- 每设备批大小 1，梯度累积 8，学习率 1e-4，cosine，warmup 0.1
- 3 epoch，522 步；bf16；梯度检查点
- 单卡 RTX 3080 Ti Laptop 16 GB

三种配置：[`train_direct.yaml`](../configs/train_direct.yaml)、[`train_cot_generic.yaml`](../configs/train_cot_generic.yaml)、[`train_cot_prior.yaml`](../configs/train_cot_prior.yaml)。

## 数据流

1. MPDD 六类图像按类别内缺陷子类型分层：异常图 60% 训练 / 40% 留出，测试正常图全部留出。
2. 训练样本 = 888 张训练正常图 + 167 张异常图 × 3 次重复 = 1,389 条/格式。
3. 每题提供 1 张同类正常参考图（512 px）与 1 张待检查图，模型输出 `A`/`B`。
4. LoRA SFT 后合并 adapter，得到三个独立评估模型。

数据文件见 [`data/`](../data/)，划分与数量见 [`data/README.md`](../data/README.md)。

## 显存实测

| `image_max_pixels` | 整卡峰值 | PyTorch 分配峰值 | PyTorch 保留峰值 |
|---|---:|---:|---:|
| 501,760 | 16,027 MiB | 11,143 MiB | 15,438 MiB |
| 262,144 | 14,627 MiB | 10,687 MiB | 14,038 MiB |

501,760 超过计划的 15 GiB 线，正式训练与评估统一采用 262,144。交互式阶梯见 [`collab/dist/reproduce.html`](../collab/dist/reproduce.html)。

训练日志、loss 记录与 GPU 采样见 [`deliverables/logs/`](../deliverables/logs/README.md)；数据构建、配置生成、评估与绘图脚本见 [`scripts/`](../scripts/README.md)。

## 不在本仓库

- 基座与合并后的模型权重（单个变体约 8.8 GB）。
- MPDD 原始图像、mask、512 px 参考图（约 1.8 GB）。
- 本机未脱敏日志与绝对路径（仓库内的训练日志已将项目绝对路径替换为 `<PROJECT_ROOT>/`）。
