# 4 · GRPO 奖励设计工作纸

<p class="lead">这一页是一份可以直接打印/填写的工作纸：先写清奖励函数，再用 best-of-G 验证它是否在正确方向上。它不是 GRPO 训练教程；真实 GRPO 需要 ≥24 GB 显存或云 GPU。</p>

::: {.callout .warn}
<span class="callout-title">先写结论，再写代码</span>

在动手写 reward 之前，先用一句话回答：**这个奖励函数最容易被什么方式刷分？** 写不出来，说明还没想清楚。
:::

## 1. 任务与标签

| 项 | 填什么 |
|---|---|
| 任务 | 工业金属件缺陷 VQA：图像 + 问题 → 选项字母 |
| 类别 | bracket_black / bracket_brown / bracket_white / connector / metal_plate / tubes |
| 选项 | `A. Yes.` / `B. No.`（本项目二选一） |
| 标签来源 | MPDD 目录结构 + 缺陷子类型 |
| 训练/评估格式 | `direct` 只输出字母；`reasoning` 以 `Answer: X.` 结尾 |
| 已知短板 | bracket_brown 异常召回、connector 留出异常只有 6 张 |

## 2. 奖励分量（填写后用于实现）

| 分量 | 规则（写具体） | 权重 | 启用条件 | 可能的刷分方式 |
|---|---|---:|---|---|
| `r_format` | 回答可解析为该题选项 | 0.2 | 所有 | 只输出字母 |
| `r_correct` | 字母 == 标签 | ±1.0 | 所有 | 猜多数类 |
| `r_reason` | 提到缺陷类型 / 区域且与标签一致 | +0.2 / −0.3 | 仅 CoT | 堆关键词 |
| `r_length` | 超过 128 token 每 token −0.001 | −0.001 | 所有 | 越短越好，可能牺牲推理 |
| `r_ref`（可选） | 与参考图比较的关键词 / 结构 | +0.1 | 仅 CoT | 复述模板 |

实现见 [`reward.py`](../tutorial/reward.py)：`score()` 返回 `format / correct / reason / length` 四个分量与总分。它是**教学版启发式**，不是语义评判器。

## 3. 组内优势

对每题采样 G 条，计算：

```text
mean = sum(r_i) / G
std  = sqrt(sum((r_i - mean)^2) / G)     # 总体标准差
A_i  = (r_i - mean) / (std + 1e-6)
```

- 全对 / 全错 → `std = 0` → 所有 `A_i = 0` → 无梯度。
- 有方差才有学习信号；G=4–8，先在小规模上验证。

## 4. best-of-G 实验步骤

### 4.1 准备

- 已合并的 SFT 模型（不是 LoRA adapter）。
- `mpdd_test_holdout.json`（291 题）与 MPDD 图片根目录。
- 建议 20–30 题，覆盖六类、正常/异常均衡；脚本默认按 `(class, normal)` 轮询抽样。

### 4.2 运行

```powershell
$PY = '<conda 环境 qwen3vl>\python.exe'
& $PY -I collab\tutorial\best_of_g.py `
  --model-path '<merged-direct>' `
  --data-path '<mpdd 根目录>' `
  --json-path '<mpdd_test_holdout.json>' `
  --output-dir '<新的输出目录>' `
  --limit 30 --G 4 --max-pixels 262144 --max-new-tokens 32 `
  --prompt-style direct --temperature 0.8 --top-p 0.95
```

脚本逐题、逐条生成（batch=1），16 GB 显存最稳；输出 `best_of_g.json`、`summary.csv`、`metrics.json`。

### 4.3 记录

| 指标 | 含义 | 期望 |
|---|---|---|
| `g1_accuracy` | 每题第 1 条回答的准确率 | 接近原评估（单样本） |
| `best_accuracy` | 奖励最高那条的准确率 | ≥ G1 才有重排收益 |
| `oracle_pass_at_G` | G 条里至少一条正确 | 上限，不是模型能力 |
| `format_rate` | 格式合格比例 | 接近 1 |
| `mean_reward` | 平均奖励 | 与准确率正相关 |
| `reward_correct_pearson` | 奖励与正确的相关性 | > 0 且越高越好 |

::: {.callout .danger}
<span class="callout-title">报告里必须写</span>

**best-of-G 是推理时重排，不是策略优化；真实 GRPO 因 16 GB 显存未执行。** oracle pass@G 是上限，不能当作模型提升。
:::

## 5. 反例检查

跑完后至少回答这五个问题：

1. 奖励最高的回答，是不是真的正确？如果不是，哪个分量给错了分？
2. 全对组占多少？如果 >50%，换更难的题或更弱的基座。
3. 长度惩罚是否让短而错的回答胜出？把 `--w-length` 设为 0 对比一次。
4. 把 `--w-correct` 降到 0.2，排序是否被格式/长度主导？
5. 抽 20 条回答人工看：解析、同义表述、模板复述各有多少误判？

## 6. 一页纸交付模板

```markdown
# 奖励设计（一页）

## 目标
用规则奖励让模型在 MPDD VQA 上优先答对，同时保持格式可解析、抑制啰嗦。

## 分量
- r_format = 0.2 × [可解析]
- r_correct = +1.0 / −1.0
- r_reason = +0.2（一致）/ −0.3（矛盾）
- r_length = −0.001 × max(0, tokens − 128)

## 防刷分
- 正确项主导；格式分只占 0.2
- 反事实题 + 留出集评估，防止语言先验
- 动态采样过滤零方差组
- 抽查 50 条，记录误判率

## best-of-G 结果（20–30 题）
- G1 = __%；best-of-G = __%；oracle pass@G = __%
- 格式合格率 = __%；奖励-正确相关 = __
- 结论：奖励是否在正确方向；下一步是换题、换模型还是调权重

## 诚实边界
best-of-G 不是 GRPO；真实 GRPO 未执行；oracle pass@G 是上限。
```

## 7. 升级为真实 GRPO 的门槛

- 显存 ≥24 GB 或云 GPU。
- TRL 0.24 `GRPOTrainer` + LoRA；先确认多模态输入支持。
- 1 步冒烟峰值 < 可用显存 90% 才继续。
- 记录 config / seed / G / beta / reward 版本 / 峰值 / 曲线 / 样例。
- 不满足就回退 best-of-G，并在报告里写清原因。

<p class="small muted">配套页面：<a href="../dist/grpo.html">GRPO Bonus</a>（优势计算器、奖励权重试算）、<a href="../dist/reading.html#layer2">文献清单第 2 层</a>。</p>
