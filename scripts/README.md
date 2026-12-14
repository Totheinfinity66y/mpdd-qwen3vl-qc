# 方法与复现代码

这里是实验实际使用的脚本（从本地 `work/` 目录整理到仓库）；相对路径已按仓库根目录调整，未改动算法逻辑。

| 文件 | 作用 |
|---|---|
| `extract_mpdd.py` | 校验 SHA-256 并把 `mpdd.zip` 解压到新目录（拒绝覆盖、拒绝不安全路径） |
| `build_mpdd.py` | 类别内分层划分、生成 291 题留出 VQA JSON 与三种答案格式的 SFT JSON |
| `resize_references.py` | 为训练参考图生成 512 px 副本并写回 SFT JSON |
| `configs.py` | 为 `direct` / `cot_generic` / `cot_prior` 生成 smoke / train / export 三类 YAML，并在运行前检查输出目录不被复用 |
| `measure.py` | 运行训练/合并命令的同时，以约 1 Hz 记录整卡显存与利用率 CSV（`deliverables/logs/gpu_*.csv`） |
| `probe_train.py` | 记录训练结束时 PyTorch 侧的分配峰值与保留峰值 |
| `eval_mpdd.py` | 留出集评估：六类均衡准确率、逐题回答与 metadata；要求传入合并后的完整模型（adapter 需先 `llamafactory-cli export`） |
| `recompute_strict.py` | 只从已保存的 `answers.json` 重算格式判定与 `accuracy.csv` 的 strict 列 |
| `make_figures.py` | 从 `deliverables/logs/trainer_log_*.jsonl` 与 `deliverables/results/*/accuracy.csv` 重绘三张结果图 |
| `test_build_mpdd.py`、`test_eval_mpdd.py` | 数据构建与评估解析的单元测试 |

## 与实验流程的对应

1. 数据：`extract_mpdd.py` → `build_mpdd.py` → `resize_references.py`。
2. 训练：`configs.py generate --run-id <新 run-id> --dataset-dir <数据目录> --image-max-pixels 262144`，先跑 smoke 再训练；再用 `llamafactory-cli export` 合并。
3. 评估：`eval_mpdd.py --model-path <合并模型> --data-path <mpdd> --json-path <holdout.json> --prompt-style {direct,reasoning} --max-pixels 262144 --similar-template --output-dir <新目录>`；`reasoning` 需加 `--max-new-tokens 256`。
4. 图表：`make_figures.py`。

## 说明

- `build_mpdd.py` 与 `eval_mpdd.py` 从课程版 LlamaFactory 的 `eval_anomaly_qwen.py` 中以 AST 只读 `defect_descriptions`；默认在仓库根目录下寻找 `LlamaFactory/eval_anomaly_qwen.py`（`build_mpdd.py` 可用 `--course-eval` 指定路径）。课程版 LlamaFactory 不在本仓库内。
- 训练、评估环境：Python 3.12、torch 2.11.0+cu126、transformers 5.2.0、peft 0.18.1、accelerate 1.11.0、datasets 4.0.0、Pillow（数据脚本）以及课程版 LlamaFactory 0.9.5.dev0（commit `436d26bc28b7c6422c89b63064c5a87e258ed73e`）。
- 训练配置说明见 [`configs/README.md`](../configs/README.md)，训练日志与 loss 见 [`deliverables/logs/README.md`](../deliverables/logs/README.md)。
