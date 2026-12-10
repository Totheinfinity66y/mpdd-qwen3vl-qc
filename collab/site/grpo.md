# GRPO Bonus

<p class="lead">课程 Bonus 要求“设计奖励函数、对 SFT 模型做 GRPO、分析 SFT 与 GRPO 的作用”。本机 16 GB 显存跑不动真实 GRPO，所以这一页做三件事：讲清机制、把奖励设计写实、用 best-of-G 做推理时演示，并保留拿到更大显存后的升级路径。</p>

::: {.callout .warn}
<span class="callout-title">一句话结论</span>

**best-of-G 不是 GRPO。** best-of-G 是推理时对 G 条回答重排，不更新模型参数；GRPO 是策略优化。报告里必须写清“真实 GRPO 因 16 GB 显存未执行”，否则就是夸大。
:::

## 1. 一张图看懂 GRPO

![GRPO 的四步循环：组采样、奖励打分、组内优势、策略更新](../assets/img/grpo_loop.svg)

对同一个问题 $q$，用当前策略采样 $G$ 条回答 $o_1,\ldots,o_G$，每条得到一个标量奖励 $r_i$。GRPO 不训练 critic，而是用**组内均值**当 baseline：

$$
A_i = \frac{r_i - \operatorname{mean}(r_1,\ldots,r_G)}{\operatorname{std}(r_1,\ldots,r_G) + \epsilon}
$$

然后用带 KL 约束的目标更新策略（简化版，省略 clip 与 per-token 细节）：

$$
\mathcal{J}_{\text{GRPO}}(\theta) =
\mathbb{E}_{q,\;o_i \sim \pi_{\theta_{\text{old}}}}
\left[
\frac{1}{G}\sum_{i=1}^{G}
\frac{\pi_\theta(o_i \mid q)}{\pi_{\theta_{\text{old}}}(o_i \mid q)}\, A_i
\;-\; \beta \, D_{\mathrm{KL}}\!\left(\pi_\theta \,\|\, \pi_{\text{ref}}\right)
\right]
$$

三个关键点：

1. **组内相对**：奖励高不高不重要，比同组其他回答高多少才重要。
2. **没有 critic**：省掉一个与策略同规模的 value model，显存与工程复杂度都下降。
3. **on-policy**：采样和更新用同一个策略；KL 项防止偏离参考模型太远。

### 与 PPO / DPO 的区别

| 方法 | 需要什么模型 | 数据 | 奖励从哪来 | 典型用途 |
|---|---|---|---|---|
| PPO | 策略 + critic + 参考模型 | on-policy 采样 | 奖励模型 | RLHF |
| DPO | 策略 + 参考模型 | 偏好对（chosen / rejected） | 不需要在线采样 | 偏好对齐 |
| **GRPO** | 策略 + 参考模型 | on-policy 组采样 | 规则或奖励模型 | 可验证奖励（数学、代码、选择题） |

我们的任务有明确标签，天然适合规则奖励，所以 GRPO 比 PPO 更匹配；但前提是**组内有方差**，见第 4 节。

## 2. 奖励函数设计

对每题采样 $G$ 个回答，按分量加权：

| 分量 | 规则 | 建议权重 | 目的 |
|---|---|---:|---|
| `r_format` | 回答可解析为选项字母；`direct` 要求整条回答是字母，`reasoning` 要求以 `Answer: X.` 结尾 | +0.2 | 保证可解析 |
| `r_correct` | 字母等于标签 | 对 +1.0 / 错 −1.0 | 主信号 |
| `r_reason` | CoT 提到的缺陷类型 / 区域与标签、mask 一致 | 一致 +0.2 / 矛盾 −0.3 | 鼓励有依据 |
| `r_length` | 超过 128 token 后每 token 扣分 | −0.001 / token | 抑制啰嗦 |
| `r_ref` | 与参考正常图比较的关键词 / 结构 | 可选 +0.1 | 鼓励看图，而非语言先验 |

**按输出格式启用**：`direct` 回答只看格式 / 正确 / 长度；`cot_*` 回答才启用 `r_reason`。否则直接答案会被“没有推理”无端扣分。

**KL 系数** $\beta$ 从 0.01–0.04 起调；没有参考模型时可设 $\beta=0$，但报告里要说明这是简化，不是标准 GRPO。

这张表的一页纸版本、反例检查清单与实现见 [GRPO 奖励设计工作纸](tutorial_04.html)。

## 3. 交互：组内优势计算器

<div class="tool" id="grpo-tool">
<div class="tool-head"><h3>输入 G 个奖励，看均值和优势</h3><span class="tool-note">总体标准差 · eps=1e-6</span></div>
<div class="tool-body">
<div class="controls">
<div class="control" style="flex:1 1 320px"><label for="grpo-rewards">组内奖励（逗号分隔）</label><input type="text" id="grpo-rewards" value="1, 1, 0, 1, 0, 1, 0, 0" style="font:14px var(--mono); padding:7px 9px; border:1px solid var(--line-strong); border-radius:7px; background:var(--surface); color:var(--text)"></div>
<div class="control"><label>预设</label><div class="chip-row"><button type="button" class="chip" data-preset="1, 1, 1, 1, 1, 1, 1, 1">全对</button><button type="button" class="chip" data-preset="1, 1, 0, 1, 0, 1, 0, 0">混合</button><button type="button" class="chip" data-preset="0, 0, 0, 0, 0, 0, 0, 0">全错</button></div></div>
</div>
<p class="status-line bad" id="grpo-error"></p>
<div id="grpo-output"></div>
</div>
</div>

试试“全对”：标准差为 0，所有优势为 0，这一组不产生梯度。再试“混合”：正确回答得到正优势，错误回答得到负优势。

## 4. 关键现实：94% 的 SFT 模型信号很弱

假设某题单样本正确率约 94%，$G=8$：

- 8 条全对的概率：$0.94^8 \approx 0.61$。这些组如果奖励只看正确率，$\operatorname{std}(r)=0$，优势全为 0，**不产生梯度**。
- 剩下约 39% 的组并非“全错”，而是多数为 7 对 1 错（概率约 0.31）；有方差，但奖励差异小，更新信号弱。
- 真正全错的组概率极低（$0.06^8 \approx 1.7\times10^{-10}$）。

所以更准确的说法不是“94% 的模型完全没有信号”，而是：**大部分组被全对组吃掉，剩余组的奖励差异很小，训练效率低、曲线可能几乎不动。** 如果奖励里还含长度 / 推理项，全对组也可能有方差——但优化的是长度和措辞，不是判别能力。

### 应对顺序

1. **换难题**：从 `bracket_brown`、`bracket_black` 的异常子类型，或基座答错的题里抽 20–30 题。不要用模型已经全对的题。
2. **换弱模型**：对基座（71.78%）做 GRPO，信号比 94% 的 SFT 模型多；把 SFT 模型当“已经很强”的对照。基座 $G=8$ 全对概率约 $0.7178^8 \approx 0.07$，方差组占多数。
3. **动态采样**：$G=4\text{–}8$，过滤全对 / 全错组，直到凑够有方差的 batch（DAPO 做法）。
4. **换指标**：除准确率外，报告格式合格率、平均 reward、组内方差、有效组比例。这些能解释“为什么没提升”。
5. **诚实结论**：如果在 94% 模型上不涨，不一定实现失败，可能是任务接近 ceiling；这本身是可写进报告的发现。

## 5. 可刷分路径与防护

| 路径 | 怎么刷 | 防护 |
|---|---|---|
| 格式刷分 | 只输出 `Answer: A.`，拿 `r_format` | `r_correct` 主导权重；格式分只占 0.2 |
| 语言先验 | 不看图，按类别 / 选项频率猜 | 平衡类别；反事实题（同图换问法）；留出集评估 |
| 全对 / 全错组 | 零方差 → 无梯度 | 动态采样或过滤 |
| 长度偏差 | 除以 `std`、按长度归一化会推长错误答案（Dr. GRPO） | token-level loss；长度惩罚；对比消融 |
| 推理关键词刷分 | 无论对错都写 “defect”，骗 `r_reason` | 区域 / 类型与 mask 对齐；人工抽查 50 条 |
| 奖励噪声 | 选项解析、同义表述误判 | 固定解析规则；记录误判率；抽查 |

::: {.callout .note}
<span class="callout-title">一个反例</span>

留出图 `bracket_brown/test/bend_and_parts_mismatch/013.png` 的标签是“有缺陷”。直接答案变体用推理提示时写了“螺丝缺失是缺陷”，最后答 A（对）；而两个 CoT 变体写“No clear defect”，答 B（错）。如果 `r_reason` 只做关键词匹配，“No clear defect” 会被判为矛盾，“missing screws” 会被判为一致——方向大致对，但仍可能被“无论对错都堆关键词”刷分。这就是为什么奖励函数要配人工抽查。
:::

## 6. 交互：奖励权重试算

下面的 8 条回答来自同一道题的 8 个评估设置（4 模型 × 2 提示），**不是同一策略的 G 次采样**。拖动权重，看奖励如何改变排序与 best-of-8 选择。

<div class="tool" id="reward-tool">
<div class="tool-head"><h3>奖励权重 → 8 条样例排序</h3><span class="tool-note">教学演示，不是 GRPO 结果</span></div>
<div class="tool-body">
<p class="small"><strong>题目</strong>：<code>bracket_brown/test/bend_and_parts_mismatch/013.png</code>　This is a image of bracket_brown. Is there any defect in the object?　A. Yes.　B. No.　<strong>标签：A（有缺陷）</strong></p>
<div class="slider-grid">
<div class="slider"><div class="slider-top"><strong>格式权重</strong><span id="w-format-value">0.200</span></div><input type="range" id="w-format" min="0" max="1" step="0.05" value="0.2"></div>
<div class="slider"><div class="slider-top"><strong>正确权重（±）</strong><span id="w-correct-value">1.000</span></div><input type="range" id="w-correct" min="0" max="2" step="0.1" value="1"></div>
<div class="slider"><div class="slider-top"><strong>推理权重</strong><span id="w-reason-value">0.200</span></div><input type="range" id="w-reason" min="-0.5" max="0.5" step="0.05" value="0.2"></div>
<div class="slider"><div class="slider-top"><strong>长度惩罚（/token）</strong><span id="w-length-value">-0.001</span></div><input type="range" id="w-length" min="-0.004" max="0" step="0.0005" value="-0.001"></div>
</div>
<div class="readout">
<div class="cell" style="grid-column:1/-1"><span class="k">best-of-8</span><span class="v" style="font-size:1rem" id="reward-summary">—</span></div>
</div>
<p class="status-line" id="reward-agreement">—</p>
<p class="small muted" id="reward-oracle">—</p>
<div class="answer-list" id="reward-list"></div>
</div>
</div>

把“正确权重”拖到 0，再看排序：格式分和长度分会决定胜者，可能选到错误回答。这就是“奖励设计会改变选择”的最小演示。

## 7. best-of-G 演示（16 GB 可做）

这不是 GRPO，但能在本机完成，且能回答“奖励函数是否在正确的方向上”。

**协议**

1. 从 291 题留出集取 20–30 题，覆盖六类，正常 / 异常均衡。
2. 用已合并的 SFT 模型，每题**逐条生成**（batch=1）$G=4$，`max_new_tokens=32`（direct 提示）；记录 G 条回答。16 GB 最稳。
3. 用第 2 节的奖励函数打分，取 `argmax`。
4. 报告：单样本准确率（G=1）、best-of-G 准确率、oracle pass@G（G 条里至少一条正确）、奖励与正确率的相关性、格式合格率。

**关键指标**：oracle pass@G 是上限，不是模型能力；如果 best-of-G 不高于 G=1，说明奖励函数没有选出更好的答案，而不是“模型没潜力”。

**脚本**：[`tutorial/reward.py`](../tutorial/reward.py) 是纯函数奖励实现，[`tutorial/best_of_g.py`](../tutorial/best_of_g.py) 用 transformers 加载合并模型逐题采样并汇总。两者都需要 GPU 才能跑完整流程；奖励函数本身可在 CPU 上用样例回答测试。完整工作纸（分量表、反例检查、一页纸模板）见 [GRPO 奖励设计](tutorial_04.html)。

## 8. 升级路径（≥24 GB 或云 GPU）

::: {.callout .danger}
<span class="callout-title">先做冒烟，再谈训练</span>

1. 用 **TRL 0.24 `GRPOTrainer` + LoRA**（不是课程版 LlamaFactory，它不带 GRPO），Qwen3-VL-4B，$G=2\text{–}4$，20–50 题，1 epoch，先 1 步冒烟。
2. **先核对 TRL 0.24 对多模态输入的 GRPO 支持**；不支持就升级 TRL，或用文本-only 代理。
3. 决策门：冒烟峰值 < 可用显存的 90% 才继续；否则回退 best-of-G。
4. 备选：文本-only 小模型（Qwen3-0.6B / 1.7B）做“缺陷描述 → 选项”的 GRPO 机制演示，成本低，能画出真实 reward 曲线。
5. 记录：config、seed、$G$、$\beta$、reward 版本、显存峰值、训练曲线、样例输出。
:::

## 9. 报告里怎么写

| 问题 | 写法 |
|---|---|
| 有没有做 GRPO？ | 明确写“未执行真实 GRPO；做了奖励设计、组内优势计算与 best-of-G 推理时重排” |
| 为什么没做？ | 16 GB 显存 + 课程版框架不带 GRPO；给出冒烟门槛与升级路径 |
| best-of-G 的结果怎么解释？ | 只是推理时重排，不更新策略；oracle pass@G 是上限 |
| 奖励设计有什么风险？ | 格式刷分、语言先验、零方差、长度偏差、关键词刷分；逐条给防护 |
| SFT 与 GRPO 各起什么作用？ | SFT 学格式与判别；GRPO 在可验证奖励下做策略优化；两者不是替代关系 |

<p class="small muted">延伸阅读：<a href="reading.html">文献清单第 2 层</a>（DeepSeekMath §4、R1 §2–3、DAPO §3、Dr. GRPO §2–3）。</p>
