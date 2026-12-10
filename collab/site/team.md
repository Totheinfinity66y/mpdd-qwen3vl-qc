# 团队与提交

<p class="lead">这一页把 rubric 的六个评分项拆成可执行动作：日程、角色、提交清单、PPT 结构、科学价值一页纸、20 题答辩库。组长可以照着开会，汇报人可以直接拿 PPT 结构。</p>

## 1. 2–3 周日程（4 次组会，60–90 分钟）

| 次 | 建议日期 | 主题 | 会前阅读 | 现场动手 | 会后产出 |
|---|---|---|---|---|---|
| M1 | 12/10 | 项目全景 + 评分对齐 | 本页、[速览](index.html)、[文献清单](reading.html) 第 0 层、报告摘要 | 打开 6 页站点；看 3 张图；跑 `eval_mpdd.py --help`；分配角色 | 每人 3 个问题；角色表；提交清单负责人 |
| M2 | 12/14 | 数据 + SFT / LoRA | LoRA 论文 §1–4；LLaMA-Factory LoRA 文档 | mask / 划分 notebook；LoRA 参数估算；读一份 YAML；5 步冒烟（环境允许） | 一页“为什么 LoRA”；配置对照表 |
| M3 | 12/18 | CoT + 评估 + 错误分析 | 课程说明 CoT 段；报告 §5–6 | 准确率矩阵筛选；挑 5 个 FP / FN；复算宏平均 | 3 条写进报告的洞察；2 张备用图 |
| M4 | 12/23 | GRPO + 奖励设计 + 答辩排练 | DeepSeekMath §4；R1 §2–3；DAPO / Dr. GRPO 摘要 | 优势计算器；奖励权重试算；best-of-G 结果解读；Q&A 抽题 | 奖励设计一页纸；答辩分工；PPT 分工 |

<p class="small muted">可按实际进度顺延到 3 周；M3 / M4 之间留 1 周做 PPT 和 best-of-G 更稳。如果只有 1–2 人，第 2、3 次合并，角色合并为“数据 / 训练”和“写作 / 汇报”。</p>

<ul class="timeline">
<li><span class="tl-when">12/10 · M1</span><div class="tl-title">对齐“要交什么、怎么打分”</div><p>不要一上来讲公式。先打开 <a href="index.html">速览页</a> 的 5 个数字，再对照提交清单逐项认领。</p></li>
<li><span class="tl-when">12/14 · M2</span><div class="tl-title">让每个人能解释 0.74%</div><p>用 <a href="handbook.html#lora-tool">LoRA 估算器</a> 现场改 rank，看参数量变化；再打开一份训练 YAML 对字段。</p></li>
<li><span class="tl-when">12/18 · M3</span><div class="tl-title">从“看数字”到“讲错误”</div><p>每人挑一个 FP / FN，说明它属于哪一类、为什么错。目标不是找模型毛病，而是解释 CoT 的行为约束。</p></li>
<li><span class="tl-when">12/23 · M4</span><div class="tl-title">GRPO 只讲设计与边界</div><p>不承诺“我们会跑 GRPO”。讲清奖励分量、零方差、best-of-G 与真实 GRPO 的区别，答辩时才不会被追问倒。</p></li>
</ul>

## 2. 角色与贡献记录

服务 rubric 的“团队分工 0.05”。四个人时按下表；人少时合并，但**每个人必须有可指认的产物**。

| 角色 | 负责 | 关键产物 |
|---|---|---|
| **A 数据与评测** | 数据划分、VQA schema、评估口径、FP / FN | `vqa_v2/`、`results/`、错误分析页 |
| **B 训练与实验** | 配置、冒烟、训练、显存、日志 | `work/training/`、`logs/`、loss 曲线 |
| **C 文献与写作** | 阅读清单、相关工作、报告叙事、局限 | `site/reading.md`、报告 §1 / §7 / §8 |
| **D Demo 与汇报** | HTML 手册、PPT、demo、计时、Q&A | `dist/`、PPT、答辩题库 |

**贡献记录模板**（每次组会结束更新，报告附录放汇总表）：

```markdown
| 日期 | 成员 | 任务 | 产物路径 / commit | 耗时 | 备注 |
|---|---|---|---|---|---|
| 2026-12-14 | 张三 | 复算 8 组宏平均 | deliverables/results/ft-direct-direct/accuracy.csv | 1.5 h | 与报告 93.98 一致 |
```

<p class="small muted">记录放在 <code>collab/team/log.md</code>，不进正文。不要编造“每人 10 小时”；写实际做过的事和路径。</p>

## 3. 提交清单对照

| 要求来源 | 要求 | 现有证据 | 待补 | 负责人 | 验收 |
|---|---|---|---|---|---|
| 课程说明 | 实验报告 | `deliverables/实验报告.md` / `.pdf` | 组员姓名 / 分工附录 | C | 数字与 `results/` 一致 |
| 课程说明 | 微调前后性能 | `results/` 8 组、报告 §5 | 一页对比图 | A | 基座 71.78 vs 微调 93.98 |
| 课程说明 | VQA 数据集 json / jsonl | `vqa_v2/*.json` | 路径改相对 / 附样例 | A | 1,389 条 / 格式；291 题 |
| 课程说明 | 训练日志 | `logs/*.jsonl`、`*.log` | 脱敏检查 | B | 无 token / 隐私路径 |
| Rubric | 汇报效果 0.2 | 报告 + 图 | PPT + 10 分钟讲稿 + demo | D | 3 分钟能讲清方法与结果 |
| Rubric | 科学价值 0.2 | 报告 §7 | 生物医学迁移一页 + 相关工作 | C | 3 个具体任务 + 3 个风险 |
| Rubric | 项目完成度 0.3 | 93.98%、8 组评估、错误分析 | GRPO 设计 / best-of-G | A / B | 主结果可复算 |
| Rubric | 答辩互动 0.05 | — | 20 题题库 + 抽题演练 | D | 每题 30 秒内答 |
| Rubric | 团队分工 0.05 | — | 角色表 + 贡献记录 | 全体 | 每人有可指认产物 |
| Rubric | 算法选型 0.2 | 报告 §1 / §8 | LoRA vs Full FT vs GRPO 对比表 | B | 显存 / 时间 / 效果三列 |
| Rubric | 代码提交 | `work/`、`deliverables/` | 清理绝对路径 / 大文件 | B | 按 README 可复现 |

::: {.callout .warn}
<span class="callout-title">提交前最后三件事</span>

1. 打开 `dist/index.html`，断网双击，确认导航、图、公式、交互都能用。
2. 扫描学号、姓名、盘符绝对路径、用户目录路径、token / cookie；只保留 10–20 题样例。
3. 用 `git status` 确认只提交 `collab/` 源文件、生成的 `dist/*.html`、图与样例；不提交模型权重、原始数据、`runs/`、`LlamaFactory/`。
:::

## 4. PPT 10 页结构

| # | 页面 | 内容 | 时间 |
|---|---|---|---|
| 1 | 标题 | 题目、组员、分工一句话 | 10 s |
| 2 | 问题 | 传统异常检测只给分数；VQA 给诊断；一张 MPDD 示例 | 1 min |
| 3 | 数据 | 六类、888 / 176 / 282、291 留出、mask → VQA | 1 min |
| 4 | 方法 | Qwen3-VL-4B + LoRA SFT；可训练参数 0.74%；为什么不是 full FT | 1.5 min |
| 5 | CoT 变体 | direct / generic / prior 三种答案格式；522 步 | 1 min |
| 6 | 结果 | 准确率矩阵；基座 71.78 → 最高 93.98 | 1.5 min |
| 7 | 错误分析 | FP / FN；CoT 在直接提示下为何反而低 | 1.5 min |
| 8 | GRPO | 组采样 → 奖励 → 优势；奖励设计；best-of-G | 1.5 min |
| 9 | 局限 | 单 seed、划分、合成 CoT、显存、GRPO 未训练 | 0.5 min |
| 10 | 迁移与结论 | 生物医学影像的三个任务与三个风险；“我们学到了什么” | 1 min |

**合计约 11 分钟，另留 3 分钟 demo。** demo 用 3 张正常 + 3 张缺陷，并排展示 base vs FT 回答；不要现场加载模型，用预先跑好的截图或本手册的样例。

**开场建议**：不要先讲公式。用“基座把 70 张正常图误报成缺陷，微调后只剩 2 张”开场，再回到方法。这是 R1 论文 / 博客常用的“先给现象，再给机制”。

## 5. 科学价值：与生物科学背景的结合

这一页直接回应 rubric 的“科学价值 0.2”和课程要求的“与小组专业背景的结合与思考”。不额外跑实验，写一页迁移方案即可。

| 任务 | 输入 | 问题 | 可验证答案 |
|---|---|---|---|
| 病理切片伪影 / 组织缺陷 | 切片图像 + 正常参考 | 是否存在伪影？属于哪类（折叠、气泡、染色不均）？ | 选项字母 + 区域 |
| X 光 / CT 骨折或病灶 | 影像 + 对照 | 是否存在骨折 / 病灶？位于哪个区域？ | 选项 + 方位 |
| 内窥镜图像质量控制 | 单帧 / 序列 | 是否模糊、反光、遮挡？ | 选项 + 质量等级 |

**相同点**：都是“图像 + 问题 + 可验证答案”，都能复用同一条流水线：VQA 构造 → LoRA SFT → CoT 变体 →（可选）GRPO。我们的三种答案格式对照与错误分析可以直接迁移。

**不同点与风险**：

- **标签噪声与专家分歧**：医学标签不是单一 ground truth；同一张片不同医生可能不一致。规则奖励不能只用“答案对错”。
- **类别极度不平衡**：罕见病变样本少，宏平均方差更大；需要分层留出与置信区间。
- **域偏移**：不同医院、设备、扫描协议；留出集必须按机构 / 设备分层。
- **隐私与伦理**：影像含患者信息；脱敏、伦理审批、数据使用协议缺一不可。
- **监管与临床责任**：模型输出只能作为辅助，不能替代医生诊断；要有人工复核与失败回退。

**文献锚点**：LLaVA-Med（医学 VQA 的迁移范式）、Med-Flamingo（少样本医学多模态）、医学 VQA 综述。详见 [文献清单第 3 层](reading.html#layer3)。

<p class="small muted">放在报告“讨论”与 PPT 倒数第二页；不要写成“我们要做一个医疗大模型”，而是“这套方法迁移到医学影像时的三个任务与三个风险”。</p>

## 6. 答辩题库（20 题）

每题目标 30 秒内答完。先给结论，再给一个数字或一个反例。

<details class="qa"><summary>1. 为什么选 LoRA 而不是 full fine-tuning？</summary><div class="qa-body"><p>16 GB 显存装不下 4B 模型的全量权重、梯度和优化器状态；LoRA 只训练 0.74%（33,030,144）参数，522 步、约 2.5 小时完成，效果达到 93.98%。不是断言 LoRA 普遍更好，而是在本机约束下的可行解。</p></div></details>

<details class="qa"><summary>2. 93.98% 是怎么算的？宏平均会不会掩盖类别不平衡？</summary><div class="qa-body"><p>每类先算 <code>(正常准确率 + 异常准确率) / 2</code>，再对六类取平均。用宏平均正是为了避免 176 张正常图压过 115 张异常图；逐类表仍能看到 bracket_brown 86.2、bracket_black 89.5 的短板，没有被平均掉。</p></div></details>

<details class="qa"><summary>3. 为什么 CoT 在直接提示下反而低？</summary><div class="qa-body"><p>训练与评估格式不一致。CoT 变体学的是“先比较再作答”，直接提示只要求字母；模型要么只吐字母丢失训练行为，要么输出与提示不匹配的长文本。推理提示下它们反超到 87–89，说明是行为约束，不是判别力下降。</p></div></details>

<details class="qa"><summary>4. CoT 是模型真实推理吗？</summary><div class="qa-body"><p>不是。CoT 文本按标签与 mask 程序化生成，是合成监督；它控制答案格式与行为，不代表模型真实观察或可解释推理。报告已明确声明。</p></div></details>

<details class="qa"><summary>5. 数据有没有泄漏？</summary><div class="qa-body"><p>按文件内容 SHA-256 检查，训练图与留出图没有字节完全相同的跨集合副本；但方法不能排除重编码或视觉近似重复。另外异常训练样本来自原测试集的一部分，留出集与官方测试集分布不同，必须说明。</p></div></details>

<details class="qa"><summary>6. 为什么只用单 seed？</summary><div class="qa-body"><p>时间与算力限制。每类留出异常只有 6–29 张，connector 仅 6 张，百分比方差大；1 个百分点的差异不显著。我们把它写进局限，不把 93.98 与 88.89 的差距当作定论。</p></div></details>

<details class="qa"><summary>7. GRPO 和 PPO / DPO 的区别？</summary><div class="qa-body"><p>GRPO 去掉 critic，用同一问题 G 条回答的组内均值当 baseline，是 on-policy；PPO 需要 value model；DPO 用偏好对，不做在线采样。我们的任务有规则可验证的标签，更适合 GRPO。</p></div></details>

<details class="qa"><summary>8. 奖励函数怎么设计？怎么防止刷分？</summary><div class="qa-body"><p>格式 0.2 + 正确 ±1.0 + 推理 ±0.2/0.3 + 长度 −0.001/token，正确项主导。防护：正确权重占主导、反事实题、留出集评估、零方差过滤、抽查 50 条记录误判率。</p></div></details>

<details class="qa"><summary>9. 全对 / 全错组怎么办？</summary><div class="qa-body"><p>组内标准差为 0，优势全为 0，不产生梯度。做法是动态采样：过滤全对 / 全错组，或换更难的题、换更弱的基座模型，直到凑够有方差的 batch。</p></div></details>

<details class="qa"><summary>10. 为什么是 262144 像素？</summary><div class="qa-body"><p>显存阶梯实测：501760 像素整卡峰值 16027 MiB，超过 15 GiB 计划线；262144 是 14627 MiB，留约 1.7 GB。训练与评估必须用同一个像素上限，否则对比不公平。</p></div></details>

<details class="qa"><summary>11. Windows 显存读数为什么偏高？</summary><div class="qa-body"><p>Windows 缓存分配器会预留显存，整卡读数比 PyTorch 分配峰值高约 4 GB；<code>expandable_segments</code> 与 <code>garbage_collection_threshold</code> 在本机无效。报告同时给整卡与 PyTorch 两个口径。</p></div></details>

<details class="qa"><summary>12. 如果给你 24 GB，你先做什么？</summary><div class="qa-body"><p>先做 GRPO 1 步冒烟：TRL 0.24 + LoRA、G=2–4、20–50 题、1 epoch，决策门是峰值低于可用显存 90%。冒烟通过再谈更大分辨率、更多 seed，不通过就回退 best-of-G。</p></div></details>

<details class="qa"><summary>13. 迁移到医学影像的最大风险是什么？</summary><div class="qa-body"><p>标签噪声与专家分歧、域偏移、隐私与伦理、监管与临床责任。奖励函数不能只用“答案对错”，必须有人工复核与失败回退；模型只能辅助，不能替代医生。</p></div></details>

<details class="qa"><summary>14. 你们的创新点是什么？</summary><div class="qa-body"><p>不是“发明新算法”，而是：把 MPDD 转成可复算的 VQA 任务；用三种答案格式做控制变量对照；严格留出 + SHA-256 去重；用 FP / FN 解释 CoT 的行为约束。结论克制，不夸大。</p></div></details>

<details class="qa"><summary>15. 为什么能到 93.98%，而论文数字不同？</summary><div class="qa-body"><p>划分、留出集与口径都不同：我们用的是内部 291 张留出集，异常训练样本来自原测试集的一部分，不是官方全测试集。数字不可直接比较；报告已写明。</p></div></details>

<details class="qa"><summary>16. 训练 loss 到 0.01 是不是过拟合？</summary><div class="qa-body"><p>数据小、答案格式单一，模型很快拟合答题模式，loss 低是预期现象。是否过拟合要看留出集与错误分析：93.98% 的留出成绩说明没有完全过拟合，但单 seed 下不能过度解读。</p></div></details>

<details class="qa"><summary>17. 为什么冻结视觉塔？</summary><div class="qa-body"><p>显存与参数效率：视觉塔参数量大，微调它显存不够，且实验表明现有视觉特征已够用。代价是细粒度缺陷可能受限；如果有更多显存，可以解冻顶层做对照。</p></div></details>

<details class="qa"><summary>18. strict 与主指标差在哪？</summary><div class="qa-body"><p>主指标取回答中最后一个独立 A–E，且必须属于该题选项；strict 还要求整条回答完全符合提示格式。两者只在格式不合格的回答上不同，例如 CoT 变体在直接提示下 strict 明显更低。</p></div></details>

<details class="qa"><summary>19. best-of-G 算不算 GRPO？</summary><div class="qa-body"><p>不算。best-of-G 是推理时对 G 条回答重排，不更新策略；GRPO 是 on-policy 策略优化。oracle pass@G 只是上限，不是模型能力。报告明确写“真实 GRPO 未执行”。</p></div></details>

<details class="qa"><summary>20. 如果重做，你会改什么？</summary><div class="qa-body"><p>多 seed + 置信区间；更多异常留出（尤其 connector 只有 6 张）；真实 GRPO 冒烟；跨数据集验证；人工核验一部分 CoT；解冻视觉塔做对照。按成本排序，不会一次全做。</p></div></details>

## 7. 答辩前 24 小时检查

- [ ] PPT 10 页，计时 11 分钟以内；demo 3 分钟，提前录屏防翻车。
- [ ] 每个数字都能在 `deliverables/results/` 找到来源；不背没有出处的数字。
- [ ] 20 题随机抽 5 题，每题 30 秒内答完；答不上来的标“待核对”，不硬编。
- [ ] 打开 `dist/index.html` 断网自测：导航、图、公式、交互。
- [ ] 分工表与贡献记录打印一份；每人能指出自己的产物路径。
- [ ] 明确说“GRPO 未真实训练”，并准备好升级路径；这比假装跑过更加分。

<p class="small muted">最后一页提醒：rubric 里“完成度 0.3”最重，但“科学价值 0.2”和“算法选型 0.2”靠的是解释，不是更多实验。把已有结果讲透，比临时加一个跑不完的实验更稳。</p>
