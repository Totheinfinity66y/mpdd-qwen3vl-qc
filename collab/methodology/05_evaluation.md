# 评测指标与结果的统计解释

本实验把 MPDD 的异常检测改写为二选一视觉问答，用四种模型在两种提示下各完成一次留出集评测。本文依次说明评测脚本的指标与课程验收线、均衡准确率的依据及与图像级 AUROC 的口径差别、八组结果中的误报漏报与格式规则、小样本的 95% 置信区间，最后界定留出集划分与外推范围。

## 指标定义与课程验收线

每张评测图对应一个“物体是否存在缺陷”的选择题。答案 A 表示有缺陷（异常），B 表示无缺陷（正常）；模型输出自由文本，由解析器抽取选项字母。`work/eval/eval_mpdd.py` 的 `metrics` 只汇总 `question_type` 为 `Anomaly Detection` 的记录，并对六个类别分别计算正常与异常两组的准确率。设类别 $c$ 的正常图集合为 $\mathcal N_c$、异常图集合为 $\mathcal A_c$，样本数为 $n^{N}_{c}$ 与 $n^{A}_{c}$，$y_i$ 为正确答案，$\hat y_i$ 为解析出的答案，则

$$a^{N}_{c}=\frac{100}{n^{N}_{c}}\sum_{i\in\mathcal N_c}\mathbf 1[\hat y_i=y_i],\qquad a^{A}_{c}=\frac{100}{n^{A}_{c}}\sum_{i\in\mathcal A_c}\mathbf 1[\hat y_i=y_i].$$

类别均衡准确率（balanced accuracy, BA）是两类准确率的算术平均，六类宏平均再对类别等权平均：

$$\mathrm{BA}_{c}=\frac{a^{N}_{c}+a^{A}_{c}}{2},\qquad \mathrm{BA}_{\mathrm{macro}}=\frac{1}{6}\sum_{c=1}^{6}\mathrm{BA}_{c}.$$

严格指标把正确判据乘以格式合格指示量，即用 $\mathbf 1[\hat y_i=y_i\land\mathrm{format\_valid}_i]$ 替换上式中的正确指示量，先得各类正常、异常的 strict 准确率，再按相同方式取两标签平均与六类平均。某标签组为空时该组准确率为空；两个标签组均非空，`Anomaly Detection` 才有定义；六类均有定义，宏平均才输出，否则为 `None`。这一结构来自 `work/eval/eval_mpdd.py` 的 `metrics`，汇总写入 `deliverables/results/<setting>/accuracy.csv`，逐题记录在同目录 `answers.json`。课程脚本 `LlamaFactory/helper/summary.py` 的 `caculate_accuracy_mmad` 与这套公式在异常检测题上相同，但它会先移除 `gpt_answer` 不在 A–E 内的记录并缩小分母；本实验评测保留全部 291 条，未解析回答按错误计分。

60% 验收线见 `大作业选题-多模态质检大模型微调_2026.pdf` 第 3 页第 8 节“性能评估”，位于评估脚本示例之后，原文为“作业要求微调后所有物体的平均检测准率率达到60%”。说明把六个物体的检测准确率作平均，本实验用六类 $\mathrm{BA}_{\mathrm{macro}}$ 作为“平均检测准确率”的操作化定义，并用独立实现脚本 `work/eval/eval_mpdd.py` 复现课程口径的汇总。这套定义适用于本实验的 291 张二选一留出集，覆盖缺陷存在性与答题格式，不涉及缺陷类型、位置或描述质量。

## 均衡准确率的依据与类别不均衡

留出集由 176 张正常图和 115 张异常图组成，但每个类别内部的两类样本数并不相等，连接件 connector 的正常与异常图数为 30 对 6，金属板 metal_plate 则为 26 对 29：

| 类别 | 正常 n | 异常 n | 合计 |
|---|---:|---:|---:|
| bracket_black | 32 | 19 | 51 |
| bracket_brown | 26 | 21 | 47 |
| bracket_white | 30 | 12 | 42 |
| connector | 30 | 6 | 36 |
| metal_plate | 26 | 29 | 55 |
| tubes | 32 | 28 | 60 |

计数取自 `deliverables/results/ft-direct-direct/accuracy.csv`，与 `work/data/prepared_v3/splits.json` 的留出路径一致。若只看普通准确率 $(k^{N}_{c}+k^{A}_{c})/(n^{N}_{c}+n^{A}_{c})$，connector 上全部答 B 就会得到 $30/36=83.33\%$，尽管 6 张异常图全部漏检；全部答 A 得 $6/36=16.67\%$。两种常数回答在均衡准确率下都得 50%，因为忽略多数类的策略无法同时取得两类的高准确率。把六类混合后，全部答 B 在整体普通准确率上可获 $176/291=60.48\%$，越过 60% 线，六类宏平均 BA 仍为 50%。Brodersen 等（2010）把这一性质作为采用 BA 的直接理由：

> In contrast, if the conventional accuracy is high only because the classiﬁer takes advantage of an imbalanced test set, then the balanced accuracy, as desired, will drop to chance.
>
> ——Brodersen 等，2010，第 III 节，PDF 第 2 页。[原论文](./_sources/papers/Brodersen_2010.pdf)

该文以混淆矩阵给出 $\frac12(\mathrm{TP}/P+\mathrm{TN}/N)$，在本实验把异常视为正类时就是 $\frac12(\mathrm{TPR}+\mathrm{TNR})$，即 $\mathrm{BA}_{c}$。它同时批评把各折准确率直接平均：普通准确率在类别不均衡且分类器偏向多数类时会给出虚高估计。文中的模拟用混淆矩阵 $C_2$ 展示这一点：45 张正类中判对 40 张，10 张负类中只判对 2 张，普通准确率为 $42/55=76.4\%$，两类准确率却为 $88.9\%$ 与 $20\%$，平均仅 $54.4\%$，接近机会线。图中绿色区间落到 0.5 附近，红色与蓝色准确率区间仍悬在其上，显示假阳性与真阴性的权重如何被 BA 抵消。

![Brodersen 等 Figure 1：两种准确率度量在不均衡测试集上的对照](figures/05/brodersen2010_fig1_p3.png)

图 1（Brodersen 等，2010，PDF 第 3 页；原图 1）。读者应看右半图 $C_2$ 的混淆矩阵、0.5 机会线，以及三组点与区间：普通准确率的红色区间和准确率的蓝色区间高于机会线，均衡准确率的绿色区间下降到机会线附近；左半图 $C_1$ 则展示普通准确率正负两个标准误的区间越过 1.0。该文还据此提出 BA 的后验分布，明确处理小样本下点估计缺少精度的问题：先验取平坦 Beta 分布时，正确率后验为 Beta(C+1, I+1)，BA 的后验由两类 Beta 分布卷积得到。

本实验在六类内分别取正常与异常准确率平均，再用宏平均消除类别规模差异：connector 只有 36 张图，对六类总分与有 60 张图的 tubes 同权，每类内部 6 张异常图又承担该类别一半的分数。这一设计让少数类获得与多数类相等的权重，代价是每张少数类图片对分数的边际影响远大于多数类图片，这也构成后文较大抽样波动的来源。适用条件是两类误判成本相近、关心无偏的类别性能；若产线更看重漏检代价、需要按固定误报预算比较，BA 只提供一个未加权的工作点，应与代价敏感指标或 AUROC 配合。

## 与图像级 AUROC 及公开基准的口径差别

工业异常检测文献常用的图像级受试者工作特征曲线下面积（Area Under the Receiver Operating Characteristic, AUROC）衡量连续异常分数对正常与异常图的排序能力：随机抽一张异常图的分数高于随机一张正常图的概率（同分计半），也等于遍历所有阈值所得真阳性率–假阳性率曲线下面积。它不依赖二元化阈值。本实验的 BA 先由生成文本固定一个 A/B 决策，再读出该固定点的真阳性率与真阴性率取平均；保存的 `answers.json` 只有选项字母与文本，没有可扫阈值的连续分数，每个模型在每张图上只呈现一个操作点。两者量纲都在 0–100%，含义与对外映射不同。

WinCLIP（Jeong 等，2023）以 CLIP 与少量正常参考图构建异常分数，在少正常样本设定下报告异常分类的 AUROC、AUPR 与最优阈值 F1-max。其第 6 页“Evaluation metrics”将 AUROC 列为首项分类指标；第 7 页 Table 1 中零样本 WinCLIP 的 MVTec-AD AUROC 为 91.8，1-shot WinCLIP+ 为 93.1，同表还列 AUPR 与 F1-max，没有 BA 列。每格是 5 个随机种子的均值与标准差，衡量排序质量的种子波动，与本实验固定输出的六类 BA 不同。

![WinCLIP Table 1：零样本与少样本异常分类的 AUROC、AUPR 与 F1-max](figures/05/winclip_table1_p7.png)

图 2（Jeong 等，2023，PDF 第 7 页；原表 1）。读者应看左半表 MVTec-AD 的 Anomaly Classification 列：表头是 AUROC、AUPR 与 $F_1$-max，行按 0/1/2/4-shot 分组，粗体的 WinCLIP 与 WinCLIP+ 数值给出排序指标，表注说明均值为 5 个随机种子的结果；表中没有本文定义的 BA 或六类宏平均。

AnomalyGPT（Gu 等，2023）在第 6 页 Table 2 将图像级 AUC、像素级 AUC 与 accuracy 并列，报告 MVTec-AD 与 VisA 上 1/2/4-shot 结果。MVTec-AD 1-shot 的 Image-AUC 为 94.1、Pixel-AUC 为 95.3、Accuracy 为 86.1，VisA 1-shot 的 Image-AUC 为 87.4、Accuracy 为 77.4。其 accuracy 来自模型直接作答，论文未按正常、异常样本分别平均；即使数值接近本实验的 93.98，数据集、任务定义、标签先验与平均方式也不同。

![AnomalyGPT Table 2：Image-AUC、Pixel-AUC 与 Accuracy 并列报告](figures/05/anomalygpt_table2_p6.png)

图 3（Gu 等，2023，PDF 第 6 页；原表 2）。读者应看表头并列的 Image-AUC、Pixel-AUC 与 Accuracy 三栏及 1-shot 的 AnomalyGPT 行：94.1 属于图像排序指标，95.3 属于像素定位指标，86.1 才是直接作答准确率，三栏各有用途；右半 VisA 的 Accuracy 列为 77.4，且 1–4 shot 各行取不同数值。

与本实验采用相同二分类平均方式的是 MMAD（Jiang 等，2025）。其第 8 页第 4.1 节在说明选项匹配后写道：

> It is worth noting that, in the anomaly discrimination subtask, due to the imbalance distribution, we will separately calculate the accuracy of normal and abnormal samples and then use their mean as the final accuracy.
>
> ——Jiang 等，2025，MMAD，§4.1，PDF 第 8 页。[原论文](./_sources/papers/2410.09453.pdf)

这使 MMAD 的 Anomaly Discrimination 分数在构造上接近单类 BA，但它是跨数据集基准上的多选题；第 4 页 Table 1 的图像来源只有 MVTec AD、MVTec LOCO AD、VisA 与 GoodsAD，合计 8,366 张图、39,672 个生成问题，不含 MPDD。因此 MMAD 不提供适用于本实验 MPDD 留出集的公开基线。

![MMAD Table 1：基准的图像来源与问题统计](figures/05/mmad_table1_p4.png)

图 4（Jiang 等，2025，PDF 第 4 页；原表 1）。读者应看 Image Source 列列出的四个来源与 SUM 行的 8,366 张图像、39,672 个问题、38 个物体类别和 244 个缺陷类别；表中没有 MPDD，故该基准的模型分数不构成本实验留出集的基线。

上述口径说明，本实验的百分数只在相同数据划分、相同指标定义、相同提示与答案解析规则下可比。跨文献比较能够讨论方法思路、训练资源与评测目标，具体数值对照需要先统一为同一基准与同一统计量；本实验 60% 验收线也只按自身的六类 BA 宏平均解释。

## 提示条件与逐类错误分解

提示词是测量条件的一部分，因为同一组权重在不同指令下会改变作答偏置与输出格式。`work/eval/eval_mpdd.py` 的 `make_payload` 给直接提示加前缀“Answer with the option's letter from the given choices directly!”；给推理（reasoning）提示加前缀“Think step by step, then end with Answer: followed by the option letter and a period (for example, Answer: A.).”。两种提示都提供 1 张同类正常参考图（`similar_template=true`、`few_shot=1`）、类别描述与同一道选择题，生成用 `do_sample=False` 的贪心解码，像素上限均为 262144。各设置 `metadata.json` 显示直接提示的最大新生成 token 为 128，推理提示为 256，以容纳先想后答的文本。生成预算随提示变化，两组数字因此是“模型 × 完整测量协议”的结果，其差异不宜单独归因于一句指令。

八个正式设置的完整结果如下。宏平均区间为下文“小样本结果的不确定度”一节给出的分层配对 bootstrap 95% 区间；“正常正确”与“异常正确”分别以 176 与 115 为分母；误报（False Positive, FP）指正常图被回答 A，漏报（False Negative, FN）指异常图被回答 B，未解析单列。

| 模型 | 提示 | 宏平均 BA%（95% CI） | 严格宏平均% | 正常正确 | 异常正确 | FP | FN | 未解析 |
|---|---|---|---:|---:|---:|---:|---:|---:|
| 基座 | 直接 | 71.78 [67.29, 76.19] | 63.81 | 106 | 98 | 70 | 17 | 0 |
| 基座 | 推理 | 60.73 [55.64, 65.66] | 60.73 | 135 | 57 | 15 | 47 | 37 |
| 直接答案微调 | 直接 | 93.98 [90.86, 96.74] | 93.98 | 174 | 103 | 2 | 12 | 0 |
| 直接答案微调 | 推理 | 74.87 [69.52, 80.04] | 74.47 | 159 | 73 | 4 | 27 | 28 |
| 通用 CoT 微调 | 直接 | 80.27 [75.78, 84.75] | 80.27 | 175 | 78 | 1 | 37 | 0 |
| 通用 CoT 微调 | 推理 | 87.74 [84.34, 90.94] | 87.74 | 170 | 91 | 6 | 24 | 0 |
| 缺陷先验 CoT 微调 | 直接 | 78.46 [74.73, 82.49] | 67.32 | 176 | 77 | 0 | 38 | 0 |
| 缺陷先验 CoT 微调 | 推理 | 88.89 [85.44, 92.13] | 88.89 | 170 | 93 | 6 | 22 | 0 |

数据来自 `deliverables/results/<setting>/accuracy.csv`、`answers.json` 与 `metadata.json`，正式八组为 `base-direct-262k`、`base-reasoning`、`ft-direct-direct`、`ft-direct-reasoning`、`ft-cot-generic-direct`、`ft-cot-generic-reasoning`、`ft-cot-prior-direct`、`ft-cot-prior-reasoning`。早期 `base-direct` 以 1003520 像素上限运行，与其余设置的输入条件不同，不计入这张表。

错误计数把提示效应定位到具体方向。基座从直接提示换到推理提示时，FP 从 70 降到 15，正常图答对从 106 升到 135；同时 FN 从 17 升到 47，异常图答对从 98 降到 57，另增 37 条未解析（26 张正常图、11 张异常图）。普通提示下过度答 A 的偏置被压住，代价是更常答 B 且推理尾部不符合格式，BA 下降 11.05 个百分点。直接答案微调换到推理提示后，FP 从 2 增到 4、FN 从 12 增到 27，未解析增 28 条（13 张正常、15 张异常），正常正确少 15 张、异常正确少 30 张，BA 下降 19.11 个百分点，变化同时来自漏报增加与输出不合规。

两个 CoT 变体的变化方向相反。通用 CoT 微调在推理提示下把 FN 从 37 降到 24、异常正确从 78 升到 91，同时 FP 从 1 升到 6、正常正确从 175 降到 170，BA 上升 7.47 个百分点。缺陷先验 CoT 微调在推理提示下 FN 从 38 降到 22、异常正确从 77 升到 93，FP 从 0 升到 6、正常正确从 176 降到 170，BA 上升 10.42 个百分点。直接提示下这两个 CoT 模型几乎把全部异常图判为正常，异常错误 37–38 张；推理提示使它们真正展开比较并以指定后缀收束，漏报减少约三分之一到四成，代价只是每类增加少量误报。

这些计数描述固定权重与留出集上的条件响应；其适用范围止于上述提示文本、单张相似参考图、262144 像素输入与固定生成长度，改变模板、生成预算或措辞会改变分数及排序。

## 答案解析与 strict 指标

格式合规由 `work/eval/eval_mpdd.py` 的 `parse_answer(response, options)` 判定。它先用 `\b([A-E])\b` 找出文本中所有独立的单个大写字母 A–E，取最后一个作为候选；候选不在该题实际选项集合中则返回 `None`。因此一段文字先出现 A 后出现 B，会取 B；出现选项之外的 E（本题只有 A、B）则整条记为未解析。

直接格式 `direct` 要求整个回答经过去除首尾空白后匹配“可选 `Answer:` 前缀 + 单个 A–E + 可选句点 + 空白”，前缀匹配不区分大小写；选项字母本身仍须由上面的规则抽到且候选有效。`Answer: A.` 与 `A.` 合格；`A. Yes.` 因句点后多出单词不合格，只写小写 `a.` 也因抽不到大写字母判为未解析。推理格式 `final` 要求回答末尾匹配区分大小写的 `Answer:\s*[A-E]\.\s*$`，允许句点后跟空白，前面可以是很长的推理文本。`eval_mpdd.py` 按 `metadata.json` 的 `prompt_style` 选择相应标志写入 `format_valid`：直接提示看 `direct_format_valid`，推理提示看 `reasoning_format_valid`。`work/eval/recompute_strict.py` 复用同一个 `parse_answer`，从保存的 `response` 与提示类型重算三个格式字段、`accuracy.csv`、`invalid_format_count` 与 `unparsed_count`，不改变模型输出与已保存答案。

未解析回答的 `gpt_answer` 为 `None`，在主指标中计为错误；它既不算正确，也不进入 FP 或 FN，而单列于未解析计数。能够解析但格式不合格的回答仍可按选项字母判断对错，主指标计入其正确性，严格指标把它在正确时改记为错误。八组中，基座直接提示 32 条格式不合格、其中 28 条实际答对，严格宏平均因此从 71.78 降到 63.81；缺陷先验 CoT 微调在直接提示下有 35 条不合格、31 条答对，多数输出为 `A. Yes.` 或 `B. No.` 而缺少 `Answer:`，严格分从 78.46 降到 67.32。基座推理提示 37 条不合格全部是未解析，严格分与主分同为 60.73；直接答案微调推理提示 31 条不合格中 28 条未解析、1 条答对但后缀不合规，另有 2 条判错且格式不合规，严格分微降 0.40 个百分点；其余四组所有回答均合格，strict 与主指标相同。

strict 指标衡量“答案正确且遵守指定输出协议”的比例，不判断推理内容是否真实充分。它适用于下游需稳定抽取选项、训练与部署格式一致的场景；只看缺陷判别时主 BA 已按解析字母计分，strict 的下降揭示格式遵从成本。

## 小样本结果的不确定度

留出集每类异常图只有 6 到 29 张，正常图 26 到 32 张，因此单个比例的分母很小，点估计的采样波动需要明确写出。对单个标签组的正确数 $k\sim\mathrm{Binomial}(n,p)$，用 Wilson 得分 95% 区间估计其准确率 $p$：$\hat p=k/n$，$z=1.95996$，

$$\frac{\hat p+\frac{z^2}{2n}\pm z\sqrt{\frac{\hat p(1-\hat p)}{n}+\frac{z^2}{4n^2}}}{1+\frac{z^2}{n}}.$$

直接答案微调在 connector 的异常准确率是 $6/6=100\%$，Wilson 区间为 [60.97%, 100%]；其 connector 正常准确率 $29/30=96.67\%$，区间 [83.33%, 99.41%]。同一模型 bracket_brown 异常准确率 $16/21=76.19\%$，区间 [54.91%, 89.37%]；换成推理提示后仅 $4/21=19.05\%$，区间 [7.67%, 40.00%]，connector 异常则从 $4/6=66.67\%$ 波动到区间 [30.00%, 90.32%]。6/6 的全对样本仍允许真实准确率低至约 61%，16/21 与 4/21 的区间宽度超过 30 个百分点，单类百分比的一位小数精度远超其统计分辨率。

六类宏平均涉及多组样本，按 6 个类别 × 2 个标签共 12 个分层，在每个分层内对图片有放回重采样并保持分层样本量，重算六类 BA 后取宏平均。每个模型得到 100,000 个重采样值，取 2.5% 与 97.5% 分位数作为 95% 置信区间；不同模型共用同一组图片重采样索引，因而保留配对结构。计算由 `collab/methodology/tools/evaluation_statistics.py` 在 `sjtu` 环境以 `-I` 运行完成，随机种子为 20261214。结果列于上文“提示条件与逐类错误分解”的主表：最高分直接答案微调配直接提示为 93.98% [90.86%, 96.74%]，基座直接提示 71.78% [67.29%, 76.19%]，基座推理提示 60.73% [55.64%, 65.66%]。60% 验收线落在基座推理提示的区间内，而所有微调设置在两种提示下的区间下界都高于 67%，验收结论对抽样波动稳健。

模型间 1–2 个百分点的差异需要看配对区间。缺陷先验 CoT 微调与通用 CoT 微调在推理提示下相差 $88.89-87.74=+1.15$ 个百分点，配对 bootstrap 95% 区间为 [−1.68, +4.10]；直接提示下相差 $-1.81$ 个百分点，区间 [−5.42, +1.39]。两个区间都跨过零，这组留出集上的排序在小样本波动下无法定论。作为对照，直接答案微调配直接提示比通用 CoT 微调配直接提示高 13.71 个百分点，配对区间 [9.28, 18.14]，差距大于当前留出集的抽样噪声。即使区间不跨零，结论也仅针对这批固定模型。bootstrap 固定模型权重与训练过程，只刻画有限留出样本的抽样波动，不包含重新划分、训练种子或超参数变化；本实验为单次划分、单种子训练，故上述区间仅适用于当前分割与训练协议，1–2 个百分点的排序不构成稳定优劣。

## 留出集划分与外推范围

`work/tools/build_mpdd.py` 从原始 MPDD 目录读取三类数据：每类的 `train_good` 是 888 张正常训练图，全部进入 SFT 训练；每类的 `test_good` 是 176 张正常测试图，全部留作评测；`test` 下各缺陷子目录的 282 张异常图按子类型逐一用随机种子 42 打乱，每类取四舍五入后的 60%（至少 1 张且至少留 1 张）作训练，其余作留出。实际结果是 167 张异常图进入训练、115 张异常图留出，六类留出异常数依次为 19、21、12、6、29、28，训练异常数依次为 28、30、18、8、42、41，见 `work/data/prepared_v3/splits.json`。评估元数据中的 `training_overlap_count` 均为 0，逐题记录确实不含训练路径。

由此，留出集由两部分构成：全部 176 张官方正常测试图，加上官方异常测试集中未被抽去训练的 115 张。异常训练图取自 MPDD 官方测试集本身，而且每一种缺陷子类型在训练与留出两侧都有代表；模型在微调时见过同子类型、同采集条件的另外 167 张异常图，再预测同子类型下未见过的图像。本实验测量的因此是有缺陷标签监督下的二分类泛化，与只用正常图建模的 WinCLIP、PatchCore 类设定不同。高分可解释为对六个既定物体、既定缺陷子类型与既定工业拍摄分布的近邻图像泛化；它不覆盖训练中未出现的新缺陷形态、新产品类别或采集条件变化。部署到新产线需新采集独立样本验证，当前得分只描述已见缺陷类型内的识别能力。

这一划分同时限定了与官方数字的关系。完整官方测试集包含的训练异常 167 张已经参与 SFT，直接在该全集上报分既重复计入训练图，也改变正常与异常的组成，与只评留出的 291 张不可比。当前没有可直接引用的公开基线：MPDD 官方测试集被重分为训练与留出，MMAD 又不含 MPDD。结论的外推范围止于同子类型内未见样本的性能与提示协议的影响；若要声称对官方 MPDD 测试分布或无偏新缺陷的总体性能，需要保留完整官方异常测试集不参与训练，或在多个随机分层划分与多个训练种子上重复实验。

## 文献

- Brodersen, K. H., Ong, C. S., Stephan, K. E., & Buhmann, J. M. (2010). *The balanced accuracy and its posterior distribution*. 2010 20th International Conference on Pattern Recognition, 3121–3124. [DOI: 10.1109/ICPR.2010.764](https://doi.org/10.1109/ICPR.2010.764)。
- Gu, Z., Zhu, B., Zhu, G., Chen, Y., Tang, M., & Wang, J. (2023). *AnomalyGPT: Detecting Industrial Anomalies Using Large Vision-Language Models*. arXiv:2308.15366。
- Jeong, J., Zou, Y., Kim, T., Zhang, D., Ravichandran, A., & Dabeer, O. (2023). *WinCLIP: Zero-/Few-Shot Anomaly Classification and Segmentation*. arXiv:2303.14814。
- Jiang, X., Li, J., Deng, H., Liu, Y., Gao, B.-B., Zhou, Y., Li, J., Wang, C., & Zheng, F. (2025). *MMAD: A Comprehensive Benchmark for Multimodal Large Language Models in Industrial Anomaly Detection*. ICLR 2025, arXiv:2410.09453。
- 课程作业说明（2026）。`大作业选题-多模态质检大模型微调_2026.pdf`，第 3 页第 8 节。
