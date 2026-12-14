# 监督信号的构造：三种答案格式、合成思维链与提示对齐

在没有人工撰写解释、显存预算只支持 LoRA 的条件下（`deliverables/实验报告.md`），本实验考察一个具体问题：把程序生成的比较文本加入监督信号，能否改善 MPDD 缺陷识别，以及收益是否依赖训练与评估指令的匹配。三种训练格式分别为直接答案（`direct`）、通用思维链（chain of thought，CoT；`cot_generic`）和缺陷先验 CoT（`cot_prior`）；直接答案格式使用直接指令，两种 CoT 格式使用推理指令，因此对照对象是“监督文本与指令”的组合。下文依次拆解合成回答的生成规则与相关文献，说明样本重复、损失屏蔽和优化配置，再比较训练格式与评估提示的对应关系及六个留出集结果。实验路径以下均相对项目根目录。

## 三种回答如何从同一个训练样本产生

三种训练格式共享同一图像对与标签，监督文本分别提供短答案、通用比较解释和加入缺陷先验的比较解释。三个 `work/data/prepared_v3/mpdd_sft_<variant>.json` 的第 889 条记录（零起索引 888）使用同一查询图 `work/data/source/mpdd/bracket_black/test/hole/002.png`，第一张图为正常参考，第二张为查询。各记录的 `conversations[1].value` 分别为：

`direct`：

```text
Answer: A.
```

`cot_generic`：

```text
Compare the query with the normal reference. The middle-left region suggests a small difference from the reference. Answer: A.
```

`cot_prior`：

```text
Consider the possible defects in the supplied class description and compare with the normal reference. The middle-left region suggests a small difference from the reference. This is consistent with hole. Answer: A.
```

`work/tools/build_mpdd.py:103–117` 的 `answer()` 先从异常标签确定 A/B，再拼接固定句式。正常样本的两种 CoT 都使用 `No clear defect is apparent in the comparison.`，末尾为 `Answer: B.`；异常样本的通用解释增加位置与大小，先验解释再加入缺陷名。`hole` 来自图像所在的缺陷目录，下划线仅被替换为空格，并非模型或标注者针对这对图片撰写的诊断。

位置与大小由 `mask_facts()`（同文件第 62–85 行）计算：非零 mask 像素的质心落入三乘三网格，生成 `upper/middle/lower` 与 `left/center/right`；面积占整图比例小于 0.01 为 `small`，小于 0.1 为 `medium`，其余为 `large`。该函数读取查询图只为核对尺寸，没有比较查询与参考的像素。多个分离缺陷也会被压成一个质心；面积等级既不表达外观，也不表示严重程度。因此，上例的区域信息有标注依据，而“相对参考图的差异”只是模板化叙述。

与查询视觉内容独立的先验包括 A/B 语义约定、正常／异常标签、缺陷目录名称、固定比较句式，以及从 `LlamaFactory/eval_anomaly_qwen.py` 的 `defect_descriptions` 读取的类别说明。mask 则属于逐图额外标注，应与无图像依据的常识区分。三个训练格式的 human 输入都含类别说明；缺陷先验 CoT 的新增处理是把类别先验提示和真实缺陷名写进回答，其他训练格式也含先验。标签派生解释提供了可学习的监督信号；训练后对这种解释的复述首先反映模板学习，解释是否定位相应视觉证据需要另行核验。

## 提示示范、解释蒸馏与本实验的证据差别

相关文献为这组设计提供了三个不同的参照：Wei 等界定思维链及其提示方式，Hsieh 等把解释转化为小模型的训练信号，Gudibande 等则区分表达风格与事实能力，并报告任务定向模仿的收益。三者共同说明，解释文本的位置、来源和评估方式决定了实验结论的含义。

Wei 等（2022）的 CoT prompting 在推理上下文中提供包含中间步骤的示范。其摘要第一句写道：

> We explore how generating a chain of thought—a series of intermediate reasoning steps—signiﬁcantly improves the ability of large language models to perform complex reasoning.
>
> ——Wei 等，2022，摘要，PDF 第 1 页。[原论文](./_sources/papers/2201.11903.pdf)

这句话把思维链定义为一系列中间推理步骤，并把它与复杂推理能力联系起来。该文的提示方法还在输入中提供同类已解题的示范；本实验把解释作为 SFT 目标，评估时提供正常参考图和任务说明，属于以解释为监督文本的微调，与该文的提示示范设置不同。

![Wei 等原图 1](figures/04/wei2022_fig1_p1.png)

图 1（Wei 等，2022，PDF 第 1 页；原图 1）。右列蓝色部分是输入示范中的计算过程，绿色部分是新问题的模型输出；左列直接输出出现错误。看图时应区分输入示范与本实验训练时被预测的解释文本。

Hsieh 等（2023）把大模型生成的解释引入小模型训练，在第 3 节中定义：

> Rationales are natural language explanations that provide support for the model’s predicted label (see Figure 2).
>
> ——Hsieh 等，2023，第 3 节，PDF 第 3 页。[原论文](./_sources/papers/2305.02301.pdf)

这里的解释（rationale）承担支持标签的功能。该文第 3.2 节进一步把解释作为单独的训练信号：

> In this work, instead of using rationales as additional model inputs, we frame learning with rationales as a multi-task problem.
>
> ——Hsieh 等，2023，第 3.2 节，PDF 第 4 页。[原论文](./_sources/papers/2305.02301.pdf)

在这一多任务设置中，标签预测与解释生成是两个任务，总损失由标签预测损失和带权重的解释生成损失组成。本实验没有教师模型抽取解释，也没有单独的解释损失权重；它将模板解释与选项串接为一个回答。两者共享“丰富监督”的动机，知识来源与优化目标的差别则决定了文献中的数据效率结果需要重新验证。

![Hsieh 等原图 2](figures/04/hsieh2023_fig2_p3.png)

图 2（Hsieh 等，2023，PDF 第 3 页；原图 2）。上半部由 LLM 生成 Rationale 与 Label，下半部的 `[label]`、`[rationale]` 前缀分别驱动输出。看图时可对照图中的两路监督与本实验的单条串接回答。

Gudibande 等（2023）把表达质量与事实准确性分开检查，其摘要指出：

> We show that these performance discrepancies may slip past human raters because imitation models are adept at mimicking ChatGPT’s style but not its factuality.
>
> ——Gudibande 等，2023，摘要，PDF 第 1 页。[原论文](./_sources/papers/2305.15717.pdf)

这句话直接支持将表达风格与事实性分开评估：人类评价较高的回答仍可能在事实能力上保留差距。该文第 4.3 节的 NQ-synthetic 任务定向实验同时显示，局部模仿特定行为可以取得明显收益，并总结道：

> This demonstrates that it is far more feasible to distill a specific behavior from ChatGPT as opposed to broadly matching its capabilities.
>
> ——Gudibande 等，2023，第 4.3 节，PDF 第 7 页。[原论文](./_sources/papers/2305.15717.pdf)

因此，模仿训练的作用取决于目标是否集中于训练数据支持的任务。对本实验而言，流畅的比较措辞可以成为定向训练目标，其对应的真实缺陷识别则由独立评测检验。

![Gudibande 等原图 1](figures/04/gudibande2023_fig1_p2.png)

图 3（Gudibande 等，2023，PDF 第 2 页；原图 1）。左图人工评价维持较高水平，中图蓝色模仿模型曲线随数据增加反而下降；中图黑色、绿色虚线分别为基座与 ChatGPT。右图展示改变模型规模的结果，应与左、中两图增加模仿数据的效果分开阅读。

![Gudibande 等原图 2](figures/04/gudibande2023_fig2_p3.png)

图 4（Gudibande 等，2023，PDF 第 3 页；原图 2）。两列都有概述、编号和总结；右列大量红色错误句仍保持完整论述结构。绿色、黄色、红色分别对应原作者判定的正确、含混和错误内容，看图时应比较右列的结构完整性与事实标记。

这些文献支持把模板学习、格式遵循和事实识别分开评估。本实验的留出集结果覆盖特定类别上的分类表现；解释忠实于内部决策、生成位置与 mask 一致以及跨类别推理能力，还需要定位核验、图像／解释干预和独立任务数据。

## 样本重复改变了什么监督权重

异常样本重复提高了异常梯度的出现频率，同时保持三种训练格式逐条共享图像对；回答损失屏蔽则把监督集中到答案文本。`work/data/prepared_v3/splits.json` 记录划分 seed 为 42：888 张训练正常图、167 张训练异常图；每格式 JSON 实有 1,389 条、1,055 个不同查询图路径，即 888 + 167 × 3。异常图重复时重新配正常参考图（`build_mpdd.py:185–199`）。重复将异常条目占比从约 15.83% 提到 36.07%，独立异常对象仍为 167 个，501 表示重复后的训练条目数。条目整体仍偏向正常，六类内部的缺陷类型也未均衡。

这套数据使用 MPDD 原始异常目录中的部分样本训练，再保留另一部分评测，属于有异常监督的识别设置。`splits.json` 与 `mpdd_test_holdout.json` 确认留出集为 176 正常、115 异常；本文涉及的六个微调评估目录均在 `metadata.json` 中记录训练重叠数为零。这组划分对应有异常监督条件下的留出比较。

回答损失的依据在课程版 [LlamaFactory 框架](https://arxiv.org/abs/2403.13372)（Zheng 等，2024）的本地实现。`LlamaFactory/src/llamafactory/hparams/data_args.py:50–53` 默认 `train_on_prompt=False`，三份 YAML 没有覆盖；`data/processor/supervised.py:80–97` 将输入标签设为 `IGNORE_INDEX`、回答标签保留为 `target_ids`；`extras/constants.py:50` 定义忽略值为 −100。因此监督覆盖回答及模板结束符，human 中的指令、参考图和查询图作为条件输入参与计算，但不作为要复现的目标文本。`qwen3_vl_nothink` 模板仍允许普通回答文本包含上述解释（`data/template.py:2065–2078`），模板名称描述的是配置而非对 CoT 文本的过滤。解释越长，受监督的模板词越多；分类选项与解释词没有独立任务权重，低损失可以来自高频句式的可预测性。

## 优化配置及训练损失应怎样解释

三组训练采用相同的超参数与更新步数，损失曲线显示三种监督目标均被逐步拟合。`work/runs/experiment18/configs/train_{direct,cot_generic,cot_prior}.yaml` 固定学习率 `1e-4`、余弦调度（cosine schedule）、`warmup_ratio=0.1`、3 epoch、单设备批量 1、梯度累积 8、`cutoff_len=2048`。三组均使用 LoRA、`bf16`、`image_max_pixels=262144`。`work/runs/experiment18/logs/train_train_<variant>.log` 记录单进程、有效批量 8、1,389 个样本及 522 次更新，与配置共同确定实际训练规模。

预热与余弦衰减分别约束初期和后期步长，累积扩大每次更新所覆盖的样本，2048 限制输入与回答的总序列长度。材料未记录学习率搜索或最优轮数选择依据，这些数值作为本实验的固定预算报告。固定条目数和轮数对应相同的更新次数，回答 token 总量则随训练格式而异，因此三组共享优化步数而具有不同的文本监督量。

`work/runs/experiment18/train/<variant>/trainer_log.jsonl` 中，第 5 步的直接答案／通用 CoT／缺陷先验 CoT 损失分别为 5.88845／4.59101／4.48588，第 100 步为 0.07575／0.04980／0.03077，第 520 步为 0.01256／0.01059／0.00619。日志末行第 522 步只记录完成状态，损失值的最后一条记录在第 520 步。下降说明训练目标已被拟合；三组目标长度、词频不同，损失用于观察各自的拟合进程，缺陷识别能力由留出集评估。

## 训练格式与评估提示的对应关系

训练 human 的首句与 `work/eval/eval_mpdd.py:77–89` 的 `make_payload()` 两种分支逐字一致，形成了训练格式与评估提示的明确对应。直接指令为：

```text
Answer with the option's letter from the given choices directly! 
```

推理指令为：

```text
Think step by step, then end with Answer: followed by the option letter and a period (for example, Answer: A.). 
```

三份 SFT JSON 的 human 字段、`build_mpdd.py:92–100` 和评估脚本给出以下对应关系。

| 项目 | 训练格式 | 评估提示 |
|---|---|---|
| 开头指令 | 直接答案使用直接指令；通用 CoT 与缺陷先验 CoT 使用推理指令 | `prompt_style=direct/reasoning` 分别选择直接作答提示与推理提示 |
| 图像角色 | 一张正常参考在前，查询在后，文本内有 `Picture 1/2: <image>` | `few_shot=1`，同样参考在前；聊天模板以 `add_vision_id=True` 添加图像编号 |
| 类别知识 | 三种训练格式都含同一类别的 `defect_descriptions` | 同一课程脚本字典；保留原始 `decfect` 拼写 |
| 提问与选项 | `Question 1: This is a image of <class> Is there any defect in the object?`，A. Yes.／B. No. | `questions()` 使用同一问题、选项与编号 |
| 被学习／被要求的输出 | 直接答案目标为 `Answer: A/B.`；两种 CoT 目标在此前加解释 | 直接作答提示要求直接选项；推理提示要求以 `Answer: A/B.` 结束 |

这种对应覆盖指令、图像顺序、类别知识、问题与输出约定。`work/setup/resize_references.py` 将训练参考图另存为 `references512` 副本；评估参考由留出 JSON 提供。微调评估的 `metadata.json` 均记载像素上限 262144、贪心生成、seed 1234，但直接作答提示与推理提示的 `max_new_tokens` 分别为 128／256，因此提示比较也包含生成长度预算的改变。

## 提示切换后的损失有多少来自格式

匹配训练指令的评估提示呈现清晰的格式依赖：直接答案训练格式在直接作答提示下达到 93.98%，通用 CoT 与缺陷先验 CoT 在推理提示下分别达到 87.74% 和 88.89%。下表抄录六个 `deliverables/results/<setting>/accuracy.csv` 的 Average 行，保留两位小数。这里的准确率是先对每类正常与异常准确率取平均，再对六类取宏平均的均衡准确率（balanced accuracy），并非 291 条记录的普通正确比例。

| 训练格式 | 直接作答提示：准确率／严格格式准确率 | 推理提示：准确率／严格格式准确率 |
|---|---:|---:|
| 直接答案（direct） | 93.98%／93.98% | 74.87%／74.47% |
| 通用 CoT（cot_generic） | 80.27%／80.27% | 87.74%／87.74% |
| 缺陷先验 CoT（cot_prior） | 78.46%／67.32% | 88.89%／88.89% |

目录依次为 `ft-direct-{direct,reasoning}`、`ft-cot-generic-{direct,reasoning}`、`ft-cot-prior-{direct,reasoning}`。`eval_mpdd.py:67–74` 的解析器先取最后一个独立大写 A–E，再确认其属于选项；格式标记另算。故格式无效不必导致分类指标失分，字母偶然出现在正文甚至可能被误认成答案。

例如 `ft-direct-reasoning/answers.json` 索引 24 的 `bracket_black/test_good/005.png`，真实答案 B，保存的响应以孤立的 `Step` 结束，`gpt_answer=null`。末段原文摘录为：

```text
Step 5: Evaluate the structural difference. The query image’s scroll design is different from the normal sample’s — it is not a continuous scroll but a segmented, circular design. This is a structural variation, not a defect per se, unless the defect description specifically refers to design deviation. However, the defect descriptions provided (paint drips and misaligned holes) are not applicable here.

Step
```

它展示了展开叙述后未形成最终选项；保存结果未记录停止原因，残句本身不提供是否触及 token 上限的依据。相同目录索引 55 的异常图 `bracket_brown/test/bend_and_parts_mismatch/014.png` 没有最终答案，却因正文的 `A uniform, smooth finish.` 等独立字母被解析为 A，恰巧与标签一致，`format_valid=false`。这说明普通准确率也可能高估真正完成作答的比例。

另一个方向是 `ft-cot-prior-direct/answers.json` 索引 6 的 `bracket_black/test/scratches/001.png`：完整响应为 `A. Yes.`，预测和标签均为 A，却因多出 `Yes.` 不满足直接格式。其普通准确率仍计为正确。由此，缺陷先验 CoT 从 78.46% 到 88.89% 的增长同时包含分类结果与格式统计的变化。

直接答案训练格式的推理评估共 28 条未解析、31 条格式不合格。对原答案逐图配对，直接作答提示原来正确的记录中有 25 条变为未解析、21 条变为可解析但错误，另有 1 条由错误变正确。按十二个“类别×正常性”单元等权计算，即使把全部 28 条未解析记录都假设补对，准确率上限也只增加 11.34 个百分点；实际下降为 19.11 个百分点。该反事实上界由保存答案的逐图计数得到，说明未解析记录只解释部分下降，剩余差异还涉及可解析答案的改变。

两种 CoT 训练格式在推理提示下均无未解析或格式违规，其提升与训练时解释指令相匹配；通用 CoT 在直接作答提示下同样零格式错误，准确率为 80.27%，其推理结果中 `bracket_black/test/hole/004.png` 还生成流畅的正常解释并错误回答 B。结合直接答案训练格式的下降，这组结果支持“训练格式与评估提示的匹配会改变输出模式、作答完成概率和视觉判断”的机制假说，同时表明更长监督并未带来超过直接答案训练格式 93.98% 的结果；本次比较采用一次划分、每变体一次训练，最小异常评估单元 connector 仅 6 张（各 `accuracy.csv`），结论适用于当前数据划分与训练条件。

训练 seed 的运行时取值、逐条实际截断情况、响应实际停止原因、解释与视觉证据的因果对应，以及超参数的历史选优依据仍待核对。

## 文献

1. Wei 等（2022），*Chain-of-Thought Prompting Elicits Reasoning in Large Language Models*。使用 arXiv v6：[本地 PDF](_sources/papers/2201.11903.pdf)。
2. Hsieh 等（2023），*Distilling Step-by-Step! Outperforming Larger Language Models with Less Training Data and Smaller Model Sizes*。使用 arXiv v2：[本地 PDF](_sources/papers/2305.02301.pdf)。
3. Gudibande 等（2023），*The False Promise of Imitating Proprietary LLMs*。使用 arXiv v1：[本地 PDF](_sources/papers/2305.15717.pdf)。
4. Zheng 等（2024），*LlamaFactory: Unified Efficient Fine-Tuning of 100+ Language Models*。使用 arXiv v4：[本地 PDF](_sources/papers/2403.13372.pdf)。

