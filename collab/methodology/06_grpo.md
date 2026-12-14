# GRPO 与可验证奖励：文献中的方法及其在本实验中的边界

本文说明组相对策略优化（Group Relative Policy Optimization, GRPO）如何借助可验证奖励构造组内优势，以及把这一方法用于本实验的二选一缺陷视觉问答时，高准确率与 16 GB 显存会带来什么约束。正文先分析 DeepSeekMath 的目标函数，再比较 DeepSeek-R1、DAPO 与 Dr. GRPO 对奖励、采样和归一化的修改，然后用本实验留出集估计零奖励方差组的比例，核对 `work/grpo/` 已实现的代码契约与数据审计，最后给出尚未执行的最小真实训练设置。

## GRPO 的目标函数：以组内均值替代价值网络

Shao 等（2024）在第 4 节把近端策略优化（Proximal Policy Optimization, PPO）改造为 GRPO。对问题 $q$，旧策略 $\pi_{\theta_{\mathrm{old}}}$ 采样 $G$ 个回答 $o_1,\ldots,o_G$ 并获得奖励 $r_i$；结果监督将组内标准化后的奖励赋给回答中的每个 token：

$$
\widehat A_{i,t}=\widetilde r_i=\frac{r_i-\operatorname{mean}(\mathbf r)}{\operatorname{std}(\mathbf r)},\qquad \mathbf r=(r_1,\ldots,r_G).
$$

组内均值成为随提示变化的基线，方差估计绑定到当前的一组 rollout，训练过程不再拟合价值网络 $V_\psi$。省去的是可训练的价值网络；旧策略、当前策略、参考策略及多次生成仍然参与训练。

> To address this, as shown in Figure 4, we propose Group Relative Policy Optimization (GRPO), which obviates the need for additional value function approximation as in PPO, and instead uses the average reward of multiple sampled outputs, produced in response to the same question, as the baseline.
>
> ——Shao 等（2024），第 4.1.1 节，PDF 第 13 页。

![PPO 与 GRPO 的结构对比](figures/06/math_fig4_ppo_grpo.png)

图 1（Shao 等，2024，PDF 第 13 页；原图 4）。上方 PPO 的 Value Model 与 GAE 通路在下方 GRPO 中消失；GRPO 一侧沿多个 $o_i$、$r_i$ 经 Group Computation 得到 $A_i$，Reference Model 与 KL 连线仍然保留。

> Subsequently, these rewards are normalized by subtracting the group average and dividing by the group standard deviation.
>
> ——Shao 等（2024），第 4.1.2 节，PDF 第 14 页。

标准差归一化统一了不同问题的优势尺度，同时使低方差问题在存在少量差异时获得较大权重；零方差组的优势则全部为零。完整目标为

$$
\mathcal J_{\mathrm{GRPO}}(\theta)=\mathbb E_{q\sim P(Q),\{o_i\}_{i=1}^{G}\sim\pi_{\theta_{\mathrm{old}}}}
\left[\frac1G\sum_{i=1}^{G}\frac1{|o_i|}\sum_{t=1}^{|o_i|}
\left\{\min\!\left(\rho_{i,t}\widehat A_{i,t},
\operatorname{clip}(\rho_{i,t},1-\varepsilon,1+\varepsilon)\widehat A_{i,t}\right)
-\beta D_{\mathrm{KL}}(\pi_\theta\Vert\pi_{\mathrm{ref}})\right\}\right],
$$

其中 $\rho_{i,t}=\pi_\theta(o_{i,t}\mid q,o_{i,<t})/\pi_{\theta_{\mathrm{old}}}(o_{i,t}\mid q,o_{i,<t})$。损失先在回答内对 $|o_i|$ 个 token 求均值，再对 $G$ 个回答求均值，$1/|o_i|$ 影响不同长度回答的梯度贡献。

![GRPO 目标函数](figures/06/math_eq3_objective.png)

图 2（Shao 等，2024，PDF 第 13 页；原公式 3）。最内层括号内是 min–clip 项，其外是组平均 $1/G$ 与回答内平均 $1/|o_i|$，最后单独列出 $-\beta D_{\mathrm{KL}}$；这四部分分别决定裁剪、组基线、长度偏差与 KL 开销。

KL 项直接进入损失，不经奖励标准化。原文采用 Schulman 的无偏采样估计：

> And different from the KL penalty term used in (2), we estimate the KL divergence with the following unbiased estimator (Schulman, 2020):
>
> ——Shao 等（2024），第 4.1.1 节，PDF 第 14 页。

令 $x_{i,t}=\pi_{\mathrm{ref}}(o_{i,t}\mid q,o_{i,<t})/\pi_\theta(o_{i,t}\mid q,o_{i,<t})$，逐 token 估计为 $\widehat D_{\mathrm{KL}}=x_{i,t}-\log x_{i,t}-1$。在旧策略采样分布下 $\mathbb E[x-1]=0$，余项给出前向 KL，且单个样本值非负。保留此项需要在训练中取得参考策略 logits，或将参考前向分批执行。

DeepSeekMath-Instruct 7B 的 RL 使用约 144K 道 GSM8K/MATH 问题，策略学习率 $10^{-6}$、KL 系数 0.04、每题 64 个回答、最大长度 1024、批大小 1024，每次探索后更新一次策略（Shao 等，2024，第 4.2 节，PDF 第 15 页）。链式推理下，RL 将 GSM8K 从 82.9% 提至 88.2%，MATH 从 46.8% 提至 51.7%。

这组目标适用于同一提示可重复采样、回答可比较的任务。本实验借用组内基线、裁剪与可选 KL 正则，数学基准的提升幅度不直接决定 MPDD 的收益。

## 可验证奖励的后续演变与归一化偏差

### DeepSeek-R1：准确性奖励与格式奖励

DeepSeek-R1-Zero 用规则奖励提供结果监督：准确性奖励检查最终答案或运行测试，格式奖励约束回答结构，避免再训练容易遭到奖励攻击的神经奖励模型。

> Accuracy rewards evaluate whether the response is correct. For example, in the case of math problems with deterministic results, the model is required to provide the final answer in a specified format (e.g., within a box), enabling reliable rule-based verification of correctness.
>
> ——DeepSeek-AI（2025），第 2.2 节，PDF 第 3 页。

本实验的 A/B 标签使选项解析后与正确答案精确比较即可得到同类信号，无须额外判断模型对缺陷的文字解释。可验证的是选项与标签的一致性，标签与图像的匹配质量仍决定奖励本身是否正确。

> Format rewards complement the accuracy reward model by enforcing specific formatting requirements. In particular, the model is incentivized to encapsulate its reasoning process within designated tags, specifically ‘<think> ’ and ‘</think> ’. This ensures that the model’s thought process is explicitly delineated, enhancing interpretability and facilitating subsequent analysis.
>
> ——DeepSeek-AI（2025），第 2.2 节，PDF 第 4 页。

R1-Zero 将两部分等权相加，$R_{\mathrm{rule}}=R_{\mathrm{acc}}+R_{\mathrm{format}}$：

> The accuracy, reward and format reward are combined with the same weight.
>
> ——DeepSeek-AI（2025），第 2.2 节，PDF 第 4 页。

本实验保留正确性与格式分开计分的接口，但 direct 模式检查单个选项或 `Answer: A.`，不要求 `<think>`；`work/grpo/configs/base.yaml` 的 1.0 与 0.2 权重也不同于等权设置。

![DeepSeek-R1 的格式奖励与相加公式](figures/06/r1_format_reward_eq4.png)

图 3（DeepSeek-AI，2025，PDF 第 4 页；原公式 4）。公式右侧只把准确性奖励与格式奖励相加，格式奖励约束的是 `<think>` 标签结构；具体解析规则与权重由各任务自行定义。

R1-Zero 的 AIME pass@1 从 15.6% 升至 77.9%，Cons@16 达到 86.7%，平均回答长度同时显著增加（DeepSeek-AI，2025，第 2.3 节，PDF 第 4–5 页）。规则奖励支持长链推理训练，而长度上升还可包含目标函数的归一化效应。

![DeepSeek-R1-Zero 的训练曲线](figures/06/r1_fig1_training.png)

图 4（DeepSeek-AI，2025，PDF 第 4 页；原图 1）。左图区分蓝色 pass@1、红色 Cons@16 与绿色人类基线，右图在约 8.2k 步附近出现回答长度与准确率的共同跃升。

### DAPO：有效组、探索与长度治理

DAPO 仍采用 $\pm1$ 的可验证结果奖励和组内标准化优势，并针对长链推理修改样本筛选、裁剪范围、损失归约与截断惩罚。动态采样直接回应高准确率问题：

> To this end, we propose to over-sample and filter out prompts with the accuracy equal to 1 and 0 as illustrated in Equation 11, leaving all prompts in the batch with effective gradients and keeping a consistent number of prompts. The sampling cost for each batch is dynamic. Before training, we keep sampling until the batch is fully filled with samples whose accuracy is neither 0 nor 1.
>
> ——Yu 等（2025），第 3.2 节，PDF 第 5 页。

当 $G$ 个回答全对或全错时优势为零；DAPO 以额外采样凑够有效组，使更新批量稳定。该机制适合配合有效组比例监控，某类题被持续过滤时还需调整训练题难度或类别采样。

Clip-Higher 将裁剪界拆成 $1-\varepsilon_{\mathrm{low}}$ 与 $1+\varepsilon_{\mathrm{high}}$，原论文取 0.2 与 0.28（Yu 等，2025，第 4.1 节，PDF 第 8 页）。

> As shown in Figure 2, this adjustment effectively enhances the policy’s entropy and facilitates the generation of more diverse samples.
>
> ——Yu 等（2025），第 3.1 节，PDF 第 5 页。

非对称上界给低概率 token 更多正向增长空间，缓解熵快速下降与组内回答趋同。direct 输出仅含少量选项 token，是否采用应由采样熵和答案多样性决定。

![DAPO 的 Clip-Higher 与动态采样](figures/06/dapo_fig3_clip_dynamic.png)

图 5（Yu 等，2025，PDF 第 5 页；原图 3）。左上为被上裁剪 token 的平均概率，右上为准确率为 1 的提示占比随训练上升；下方公式的约束 $0<|\{o_i\mid\mathrm{is\_equivalent}(a,o_i)\}|<G$ 排除全对与全错组。

Token-Level Policy Gradient Loss 改变归约分母。GRPO 先在每条回答内平均、再跨回答平均；DAPO 改除以组内总 token 数 $\sum_i|o_i|$，每个 token 获得相同权重。

> The original GRPO algorithm employs a sample-level loss calculation, which involves first averaging the losses by token within each sample and then aggregating the losses across samples. In this approach, each sample is assigned an equal weight in the final loss computation.
>
> ——Yu 等（2025），第 3.3 节，PDF 第 6 页。

长回答因此在总梯度中占比更大，长推理中的有效模式不被长度稀释，重复或乱码也受到相应惩罚。这与 Dr. GRPO 使用固定常数分母不同，DAPO 的分母随本批长度变化。

![DAPO 的 token 级损失与训练动态](figures/06/dapo_fig4_token_loss.png)

图 6（Yu 等，2025，PDF 第 6 页；原图 4）。左右两图对比使用与不使用 token-level loss 时的熵和平均长度；下方公式的分母由逐样本的 $1/|o_i|$ 变为整组的 $\sum_i|o_i|$。

超长回答先由 Overlong Filtering 屏蔽截断样本损失，再由 Soft Overlong Punishment 在缓冲区 $L_{\mathrm{cache}}$ 内线性处罚。论文取 $L_{\max}=20{,}480$，其中期望长度 16,384、缓存 4,096：

$$
R_{\mathrm{length}}(y)=
\begin{cases}
0, & |y|\leq L_{\max}-L_{\mathrm{cache}},\\
(L_{\max}-L_{\mathrm{cache}}-|y|)/L_{\mathrm{cache}}, & L_{\max}-L_{\mathrm{cache}}<|y|\leq L_{\max},\\
-1, & L_{\max}<|y|.
\end{cases}
$$

> By default, we assign a punitive reward to truncated samples. This approach may introduce noise into the training process, as a sound reasoning process can be penalized solely due to its excessive length.
>
> ——Yu 等（2025），第 3.4 节，PDF 第 7 页。

> Furthermore, we propose Soft Overlong Punishment (Equation 13), a length-aware penalty mechanism designed to shape the reward for truncated samples.
>
> ——Yu 等（2025），第 3.4 节，PDF 第 7 页。

该机制处理“推理正确却被截断”的奖励噪声。本实验 direct 回答以 128 token 为上限，`work/grpo/grpo/rewards.py` 在超出 128 个估计 token 后按 $-0.001$ 计费，属于轻量启发式，非该分段惩罚的复现。

DAPO 的 AIME24 avg@32 从 Naive GRPO 的 30 提升到完整设置的 50（Yu 等，2025，第 4.2 节，PDF 第 9 页）。该表逐行叠加技术，相邻行差异反映了在此前所有改动之上的联合作用。

### Dr. GRPO：去除组标准差与回答长度归一化

Liu 等（2025）把有效优势写成 $\widetilde A_{i,t}/(\operatorname{std}(\mathbf R)|o_i|)$，其中 $\widetilde A_{i,t}=R(q,o_i)-\operatorname{mean}(\mathbf R)$。两个除法分别引入题目级与回答级权重。对二值结果奖励，若组内有 $k$ 个正确回答，则 $\operatorname{std}(\mathbf R)=\sqrt{(k/G)(1-k/G)}$；$k$ 接近 0 或 $G$ 时，少数异类回答被标准化放大。

> Question-level difficulty bias: This is caused by dividing the centered outcome reward by std({R(q, o1), . . . , R(q, oG)}). Questions with lower standard deviations (e.g., those that are too easy or too hard, with the outcome rewards being almost all 1 or 0) are given higher weights during policy updates.
>
> ——Liu 等（2025），第 3.1 节，PDF 第 6 页。

这补足了全对组过滤之后的另一半现象：近全对组与普通混合组并不同权。`scale: none` 只减组均值，保留 $k/G$ 对应的原始奖励差，可直接与默认 `scale: std` 对照。

长度偏差来自回答内的 $1/|o_i|$。正确回答具有正优势，较短回答的每个 token 权重更大；错误回答具有负优势，较长回答因除数增大而受到较轻的逐 token 惩罚。

> Response-level length bias: This arises from dividing by |oi|. For positive advantages ( ˆAi,t > 0, indicating a correct response), this bias results in greater gradient updates for shorter responses, leading the policy to favor brevity in correct answers. Conversely, for negative advantages ( ˆAi,t < 0, indicating an incorrect response), longer responses are penalized less due to their larger |oi|, causing the policy to prefer lengthier responses among incorrect ones.
>
> ——Liu 等（2025），第 3.1 节，PDF 第 6 页。

因此，回答变长可同时包含推理行为与归约偏好。direct 回答很短，该偏差影响较小；改用 `cot_generic` 或 `cot_prior` 时，应分别统计正确与错误回答的长度分布。

> To address this, we introduce Dr. GRPO, an unbiased optimization method that improves token efficiency while maintaining reasoning performance.
>
> ——Liu 等（2025），摘要，PDF 第 1 页。

Dr. GRPO 去掉 $1/|o_i|$ 与组标准差归一化，采用 $\widetilde A_{i,t}=R(q,o_i)-\operatorname{mean}(\mathbf R)$；实现上以固定生成预算代替变化的 `mask.sum()`。权重由此不再依赖问题难度与回答长度，目标仍不需要价值网络。

![GRPO 与 Dr. GRPO 的目标及 token 效率](figures/06/drgrpo_fig1_objective_efficiency.png)

图 7（Liu 等，2025，PDF 第 1 页；原图 1）。左侧逐一标出从 GRPO 目标中移除的 $1/|o_i|$ 与 std 分母；右侧为相同训练进程下 Dr. GRPO 以较短输出达到较高奖励的轨迹。

![GRPO 两类归一化偏差的示意](figures/06/drgrpo_fig4_biases.png)

图 8（Liu 等，2025，PDF 第 6 页；原图 4）。蓝色圆点大小表示 $1/\operatorname{std}(\mathbf R)$ 带来的题目权重，橙色箭头长度表示 $1/|o_i|$ 带来的回答权重；灰色点正确、红色点错误，箭头方向对应优势符号。

Qwen2.5-1.5B 数学实验中，两种方法训练奖励接近，GRPO 的总输出长度与错误回答长度增长更明显；三次独立运行也显示 Dr. GRPO 的 token 效率与最终准确率优势（Liu 等，2025，第 3.2 节及附录 C，PDF 第 7、15 页）。

这些结果支持把归一化方式列为实验变量。长 CoT 的熵、长度与截断在本实验中作为设计参照，direct VQA 优先观测有效组比例、类别均衡准确率与格式合格率。

## 从二选一正确性到组内奖励方差

异常检测 VQA 为 A/B 二选一，`work/eval/eval_mpdd.py` 比较解析字母与真实标签，天然给出离散正确性奖励。`deliverables/results/ft-direct-direct/accuracy.csv` 上直接答案变体的六类均衡准确率为 93.9767%，291 条样本的总体正确率为 95.1890%。以下按“类别 × 正常/异常”分层估计，以保留类别均衡视角。

设分层 $s$ 有 $n_s$ 条样本、观测正确率 $\hat p_s$。若同一提示的 $G$ 条回答为独立同分布 Bernoulli 试验，全对组概率为 $\hat p_s^G$，零奖励方差组还包括全错，概率为 $\hat p_s^G+(1-\hat p_s)^G$。取 $G=4$：

| 类别 | 正常 $n$ / 准确率 | 正常全对组 | 异常 $n$ / 准确率 | 异常全对组 |
|---|---:|---:|---:|---:|
| bracket_black | 32 / 100.00% | 100.00% | 19 / 78.95% | 38.85% |
| bracket_brown | 26 / 96.15% | 85.48% | 21 / 76.19% | 33.70% |
| bracket_white | 30 / 100.00% | 100.00% | 12 / 83.33% | 48.23% |
| connector | 30 / 96.67% | 87.32% | 6 / 100.00% | 100.00% |
| metal_plate | 26 / 100.00% | 100.00% | 29 / 100.00% | 100.00% |
| tubes | 32 / 100.00% | 100.00% | 28 / 96.43% | 86.46% |

加权全对组比例为 $\widehat P_{\mathrm{all\ correct}}(G)=\sum_s n_s\hat p_s^G/\sum_s n_s$，$G=4$ 时为 85.18%，$G=8$ 时为 77.61%。12 个分层等权时，$G=4$ 的全对组比例为 81.67%。$G=4$ 时全错组约占 0.039%，样本加权零方差组约 85.22%，分层等权零方差组约 81.72%。默认 GRPO 的大多数组只产生零优势；动态采样平均需约 $1/(1-0.8522)\approx6.77$ 倍原始组数才能得到有效组。

独立性指同一策略、同一解码参数下多次采样的条件独立，同分层共用 $\hat p_s$ 则是更强的同质性近似。`deliverables/results/ft-direct-direct/metadata.json` 记录 `do_sample: false` 的确定性评估，这些正确率是规划先验。分层内不同子类型与单图难度使真实 $p_q$ 变化，且 $\mathbb E[p_q^G]$ 通常小于 $(\mathbb E[p_q])^G$；低温近确定性输出也可能推高全对比例。真实实验应在训练划分上保存每组奖励，以 `effective_group_ratio` 更新估计，留出集只用于最终评估。

这组估计用于高准确率 direct 策略的采样规划，确定监控指标与预算，不描述 GRPO 更新后的有效组比例或性能上限。

## 本实验已经实现的奖励、优势与审计契约

`work/grpo/` 当前形成的是 CPU 可测试契约与数据管道。`work/grpo/grpo/rewards.py` 把每条回答的总分分为四项，权重取自 `work/grpo/configs/base.yaml`：

| 分量 | 本地规则 | 配置值 |
|---|---|---|
| format | 请求格式可完整解析为 1，否则为 0 | `w_format: 0.2` |
| correct | 选项匹配为 $+1$，错答或无法解析为 $-1$ | `w_correct: 1.0`，`correct_positive: 1.0`，`correct_negative: -1.0` |
| reason | 缺陷关键词与 A/B 标签一致为 $+0.2$，矛盾为 $-0.3$ | `reason_enabled: true`，`reason_positive: 0.2`，`reason_negative: -0.3` |
| length | 超过 128 个估计 token 后，每个计 $-0.001$ | `free_tokens: 128`，`length_per_token: -0.001` |

direct 模式下 `reason_reward` 固定为 0，得分为 $r=0.2f+c-0.001\max(0,\widehat n-128)$，其中 $f\in\{0,1\}$、$c\in\{-1,1\}$，$\widehat n$ 为去空白文本长度除以 4 后四舍五入。reasoning 模式只检查缺陷词与“no clear defect”等短语是否和标签一致，并非视觉推理链验证。这一启发式接口的权重不同于 R1 等权奖励或 DAPO 的截断惩罚。

`work/grpo/grpo/advantage.py` 使用总体标准差（`ddof=0`），默认 `scale: std`、`eps: 1.0e-6`：$[1,1,0,0]$ 映射为 $[1,1,-1,-1]$，全 1 或全 0 组映射为全零；`scale: none` 把同一混合组映射为 $[0.5,0.5,-0.5,-0.5]$，对应 Dr. GRPO 的中心化优势。`is_zero_variance` 以 $10^{-12}$ 的范围容差识别常量组，`summarize_groups` 输出有效组数、零方差组数、有效比例与组标准差。这里只记录过滤诊断量，DAPO 式重采样缓冲区尚未实现。

`work/grpo/grpo/parsing.py` 通过 `importlib` 加载 `work/eval/eval_mpdd.py`，直接再导出其 `parse_answer` 函数对象；解析器取最后一个独立的大写 A–E 并要求它属于实际选项，同时返回 direct 与 reasoning 格式标记。`work/grpo/grpo/metrics.py` 调用评估器的 `metrics`，每类先平均正常、异常准确率，再对六类取宏平均，并补充格式合格率、错误案例与 FP/FN：正常图答 A 为 FP，缺陷图答 B 为 FN。`work/grpo/configs/base.yaml` 以 `ft-direct-direct` 为参考运行，固定 100 条解析一致性样例与期望值 93.9766885161622，使奖励解析、离线结果与 CSV 复算共享同一契约。

`work/grpo/grpo/data.py` 将数据整理为 TRL 形状的 `prompt / images / answer / options / meta`。`work/grpo/runs/data-audit/data_stats.json` 记录训练集 1,389 条、1,055 张唯一图，留出集 291 条；训练与留出的路径交集和 1,346 张图片的 SHA-256 交集均为 0。处理器抽查 10 条，均为两张图、两行 `image_grid_thw`，最长提示 843 token，低于 `work/grpo/configs/data.yaml` 的 2048 上限；该步骤只加载 `AutoProcessor`，记录 `weights_loaded: false` 与 `gpu_used: false`。

现有产出止于奖励数值、零方差处理、解析一致性、指标复算与数据隔离的可执行契约。`work/grpo/README.md` 将 TRL 冒烟、真实采样、4B 显存测试与云端 GRPO 列在后续 M3–M7，当前 CLI 只有契约测试和数据命令；目录中没有 GRPO 训练损失、rollout、优化器更新或 GPU 采样结果。`ft-direct-direct/answers.json` 是既有确定性评估，并非策略生成数据。奖励权重是否改善学习、动态采样是否提高效率以及参数更新是否改变 MPDD 指标，均待真实训练与独立评估回答。

## 面向 16 GB 显存的最小真实 GRPO 设置

最小真实实验检验一条完整链路：从 `work/runs/experiment18/merged/direct` 采样，经规则奖励、组内优势与 LoRA 更新，再比较六类宏平均。`work/grpo/README.md` 中的 TRL 冒烟、采样与显存测试是前置步骤。`work/grpo/configs/base.yaml` 只定义参考运行、reward 与 advantage，`work/grpo/grpo/cli.py` 只提供契约测试与数据命令；以下训练超参数是建议起点，`work/grpo/configs/base.yaml` 尚未包含它们。

在已合并的 direct 权重上新建 LoRA，冻结基座，适配器关闭时得到 $\pi_{\mathrm{ref}}$、开启时得到 $\pi_\theta$，避免同时加载两份 4B bf16 权重。LoRA 结构可与 `work/runs/experiment18/configs/train_direct.yaml` 的 $r=16$、$\alpha=32$、dropout 0.05、仅训练语言侧投影一致，视觉塔与投影层继续冻结。可先试 $\beta=0$ 省去参考前向；若保留 KL，则按 token 分块计算 $\pi_{\mathrm{ref}}$ 对数概率并累加，或把它与 $\pi_\theta$ 的 log 概率在 rollout 中保存。

训练使用 `work/data/prepared_v3/` 的 `mpdd_sft_direct` 划分（1,389 条、1,055 张唯一图），`work/grpo/grpo/data.py` 已用与 `eval_mpdd.py` 相同的提示构造器生成双图输入。扩展至 reasoning 模式前，需确认 `reason_reward` 词表对 MPDD 缺陷描述足够。

| 项目 | 建议起点 | 依据 |
|---|---|---|
| 起点 | `merged/direct` 上新建 `r=16`、`alpha=32`、`dropout=0.05` 的 LoRA | 与既有 SFT 的可训练结构可比 |
| 组与批 | 每组 $G=4$，每步放入 16 个有效组 | 与前文零方差组估计对应，首轮小批量更新 |
| 采样 | `do_sample=True`、`temperature=1.0`、`top_p=1.0`，最多 128 token | 保留探索并沿用既有评估长度上限 |
| 过滤 | 记录全对与全错组，只更新混合组，按类记录有效组比例 | 对应 DAPO 动态采样与 `advantage.py` 诊断 |
| 目标 | 比较 `scale: std` 与 `scale: none`，裁剪 0.2，首轮不用 Clip-Higher | 先测归一化偏差是否存在，再决定熵与裁剪调整 |
| 优化 | 4–8 次策略更新，学习率 $10^{-6}$ 量级，监控熵、长度与有效组比例 | 足以检查流程与监控，短跑不用于宣称收敛 |

收益判断同时记录三条对照：既有 `merged/direct` 的确定性结果、不更新参数的相同预算采样、仅保留正确性与完整奖励的版本。每组采样统计输入 `summarize_groups`，`ft-direct-direct/answers.json` 不参与训练优势计算。

16 GB 显存的瓶颈是常驻的 4B bf16 权重、LoRA 推理与双图视觉 token。`work/runs/experiment18/merged/direct/config.json` 给出 36 层、隐藏维度 2560、bf16；根 `deliverables/README.md` 记录的既有 SFT 在 262,144 像素下占整卡 14,627–16,154 MiB，后两次包含常亮桌面，PyTorch 分配峰值比整卡低约 4 GB。`cutoff_len` 2048 下视觉 token 与文本拼接会增加激活占用，把 $G$ 条回答同时送入生成会进一步推高显存。

rollout 因而逐条生成：采样阶段每条只保存输入、回答 token id 与规则奖励；混合组再按批重编码上下文，或用已保存 log 概率计算损失。更新阶段批大小为 1，梯度和优化器状态只驻留 LoRA，视觉塔冻结并使用梯度检查点；整卡峰值按包含 Windows/WDDM 缓存预留的口径测量。若逐条采样仍紧张，优先缩短生成上限或降低 `cutoff_len`，其次尝试 4-bit 基座并单独比较模型质量。

最小真实训练用于验证奖励、优势与 log 概率计算在真实 rollout 上同离线契约一致，并测出显存余量，通常不给出统计稳定的指标提升。扩大预算后需多 seed、按类别和缺陷子类型报告有效组比例，并在留出集分别报告正常图与缺陷图的错误。
