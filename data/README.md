# 数据卡 · MPDD 缺陷 VQA

本目录发布**标注、划分与 12 张样例图**，不发布 MPDD 原始图像与 512 像素参考图。原始数据体积约 1.8 GB，且再分发需遵循数据集原始许可。

## 来源

- 数据集：MPDD（Metal Parts Defect Detection），来自 `xcyao00/MMR-AD`。
- 下载：<https://hf-mirror.com/datasets/xcyao00/MMR-AD/resolve/main/mpdd.zip>
- SHA-256：`017f808398011a01bd9c559cda9f3d9d572e270b210512b48f1f062cd02a7b8c`
- 六个类别：`bracket_black`、`bracket_brown`、`bracket_white`、`connector`、`metal_plate`、`tubes`。

## 数量

| 项 | 数量 |
|---|---:|
| 训练正常图 | 888 |
| 测试正常图（全部留出） | 176 |
| 异常图（含 mask） | 282 |
| 异常图：训练 / 留出 | 167 / 115 |
| 留出评估集 | 291 |
| 每种答案格式的 SFT 样本 | 1,389 |

SFT 样本 = 888 张训练正常图 + 167 张异常图 × 3 次重复。三种答案格式（`direct`、`cot_generic`、`cot_prior`）使用同一划分，只有监督文本不同。

## 文件

| 路径 | 内容 |
|---|---|
| `sft/mpdd_sft_direct.json` | 直接答案格式，1,389 条 ShareGPT 样本 |
| `sft/mpdd_sft_cot_generic.json` | 通用 CoT 格式 |
| `sft/mpdd_sft_cot_prior.json` | 缺陷先验 CoT 格式 |
| `dataset_info.json` | LlamaFactory 数据集注册 |
| `splits.json` | seed 42 的类别内分层划分与文件清单 |
| `mpdd_test_holdout.json` | 291 张留出题库（相对路径） |
| `mpdd_test_full.json` | 原始测试题库清单 |
| `samples/` | 12 张样例图（6 类 × 正常/异常）与 `samples.json` |

## 路径约定

SFT JSON 的 `images` 字段使用两个相对前缀：

- `mpdd/`：MPDD 根目录，例如 `mpdd/bracket_black/train_good/000.png`
- `references512/`：由训练正常图缩放得到的 512 像素参考图，文件名是源文件的 SHA-1

下载并解压 MPDD 后，把这两个前缀替换成本地路径（或建立同名目录/符号链接）即可训练。样例图位于 `samples/`，可直接对照 `samples.json` 中的问题、选项、标签与 mask 路径。

## 划分

- 按类别内缺陷子类型分层，`seed=42`，异常图 60% 训练 / 40% 留出。
- 176 张测试正常图全部留出；888 张训练正常图既用于训练，也作为正常参考图来源。
- 训练图与留出图做过 SHA-256 跨集合检查，未发现字节完全相同的副本；该检查不能排除重编码或近似图。

## 许可与隐私

- 标注由课程提供的 MPDD 数据与缺陷描述生成；原始图像与 mask 的版权/许可遵循 MPDD 与 `xcyao00/MMR-AD` 的条款。
- 本仓库只再分发 12 张样例图，用于展示任务格式；如原始数据集许可不允许再分发，请删除 `samples/*.png`，仅保留标注与清单。
- 所有路径均已改为相对路径，不含姓名、学号、本机用户目录或 Token。
