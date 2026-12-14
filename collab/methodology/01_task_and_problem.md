# 工业异常检测的 VQA 化：任务定义与本实验的问题建模

本实验把金属件异常检测建模为有监督的二分类视觉问答：每个问题同时给出一张同类正常参考图、一张查询图、该类别的缺陷说明和两个选项，监督与评价的对象均为答案字母。文献中最接近的形式是 MMAD 的异常判别任务；AnomalyGPT 与 WinCLIP+ 则分别说明正常参考信息如何进入语言化检测和少样本异常检测。全文依次讨论参考图的作用、可比任务、MPDD 数据集、提示来源与有监督重划分。本文的主要结论之一是，本实验的提示模板可追溯到 MMAD 的官方 Qwen 实现，并在其上增加了课程提供的类别说明。

## 从异常分数到可判定的文本答案

传统工业异常检测（industrial anomaly detection，IAD）通常以正常样本建立参照，给查询图输出图像级异常分数，兼做定位的方法还输出像素级异常图。图像级与像素级 AUROC 分别衡量排序和位置分数的区分能力，异常分数经阈值化也能形成明确判断，因此课程说明中“只能给出分数”应理解为对接口与阈值选择问题的概括，而非对传统方法分类能力的否定。

课程把这一接口改成视觉问答（visual question answering，VQA）：用 Qwen3-VL-4B-Instruct 接收图像及问题，经监督微调（supervised fine-tuning，SFT）输出检测答案。背景部分提出判断与诊断信息，基础任务以微调前后的平均检测准确率达到 60% 为要求，高级任务进一步比较思维链（chain of thought，CoT）引导。生成诊断文字因而是任务愿景与扩展形式，基础验收聚焦检测答案，没有单独检验解释是否忠实于缺陷。依据为 `大作业选题-多模态质检大模型微调_2026.pdf`（[课程说明](../../大作业选题-多模态质检大模型微调_2026.pdf)，PDF 第 1–3 页）。

本实验具体学习条件映射 $p_\theta(y\mid r_c,x,d_c,q,o)$，其中 $r_c$ 是同类正常参考图，$x$ 是查询图，$d_c$ 是类别级说明，$q$ 是异常存在性问题，$o$ 是选项，$y\in\{A,B\}$。直接答案监督固定为 `Answer: A.` 或 `Answer: B.`，评价对象是给定提示下的答案类别，并附带输出格式合规性。模型在这一接口中给出离散答案，而非用于排序的异常分数或可与掩码比较的定位图；本实验的能力主张相应限定于答案分类，解释、排序和分割需要各自的评价。来源为 `work/tools/build_mpdd.py`（[构建脚本](../../work/tools/build_mpdd.py)）和 `work/eval/eval_mpdd.py`（[评估脚本](../../work/eval/eval_mpdd.py)）。

## 正常参考图在两条技术路线中的作用

> Our AnomalyGPT eliminates the need for manual threshold adjustments, thus directly assesses the presence and locations of anomalies.
>
> ——Gu 等，2023，AnomalyGPT，摘要，PDF 第 1 页。[原论文](./_sources/papers/2308.15366.pdf)

这段原文给出语言化检测的目标：回答是否异常，并说明异常位置。AnomalyGPT 的少样本推断把正常图的局部特征存入记忆库，与查询局部特征匹配得到定位结果，再经提示学习器转换成语言模型输入。其实现还包含图像解码器、定位图与学习到的提示嵌入；本实验只把两张图并排交给 Qwen3-VL 并进行 SFT，构建和评估代码未接入这套异常定位分支（AnomalyGPT §3.1–3.2，PDF 第 3–4 页）。两条路线共享“少量正常样本＋查询图→是/否＋解释”的外部问题形式，内部机制则各自独立。

![AnomalyGPT 的正常样本记忆库与语言输出](figures/01/anomalygpt_fig2_p4.png)

图 1（Gu 等，2023，PDF 第 4 页；原图 2）。

左下虚线框中的 Normal Images 经编码器进入 Memory，查询图的局部特征与其计算相似度；右侧同时出现 Localization Result 和带位置的“Yes”回答，显示语言判断与额外定位信息的联系。

> WinCLIP+ combines the complementary prediction from both language-guided and visual based approachs for better anomaly classification and segmentation.
>
> ——Jeong 等，2023，WinCLIP，§4.3，PDF 第 5 页；`approachs` 为原文拼写。[原论文](./_sources/papers/2303.14814.pdf)

WinCLIP 的少正常样本扩展称为 WinCLIP+。它把 $K$ 张正常参考图编码为多尺度记忆特征，通过余弦相似度关联查询局部，再与语言引导分数融合；原论文的 1-normal-shot 即每类一个正常参照，训练阶段不使用真实异常监督（§4.3）。其输出仍是异常分类分数与分割图。本实验在推断时每个问题给一张正常图，训练则使用大量正常图和真实异常图，因此“单参考”描述输入预算，WinCLIP+ 的“少样本”描述正常支持集预算，两者对应不同的学习设定。这些文献共同支持正常参考对相对异常定义的作用，本实验与它们的可比范围也限于这一问题设定及上述具体接口。

![WinCLIP 与 WinCLIP+ 的双分支](figures/01/winclip_fig4_p5.png)

图 2（Jeong 等，2023，PDF 第 5 页；原图 4）。

上半部分用状态词和模板形成语言原型，下半部分的 Normal reference image 通过 WindowAssociation、PatchAssociation 参与多尺度比较；右侧输出为异常图与分类分数，没有语言答案生成器。

## MMAD 的异常判别任务与可比口径

> Anomaly Discrimination/Detection: Asking whether a sample has defects.
>
> ——Jiang 等，2025，MMAD，§3.2，PDF 第 5 页。[原论文](./_sources/papers/2410.09453.pdf)

MMAD 将工业检测组织成多模态大语言模型（multimodal large language model，MLLM）的七项选择题任务：异常判别、缺陷分类、缺陷定位、缺陷描述、缺陷分析、物体分类和物体分析。异常判别问是否存在缺陷，其余任务检验类别、空间与语义知识；定位同样以文字选项作答，与逐像素分割属于不同输出形式。其 VQA 构建利用掩码和类别信息辅助 GPT-4V 生成描述与问题，并经过人工筛选。本实验只构造异常存在性问答，数据范围对应七项任务中的一项（MMAD §3.2–3.3，PDF 第 5–6 页；本实验构建脚本）。

![MMAD 七项任务示例](figures/01/mmad_fig2_p3.png)

图 3（Jiang 等，2025，PDF 第 3 页；原图 2）。

左上角 Anomaly Discrimination 使用 Yes/No，右列依次询问缺陷类别、位置、外观与影响；这些问题各有独立答案，左上问题的答案只评价异常存在性。

MMAD 的基准覆盖 MVTec AD、MVTec LOCO AD、VisA、GoodsAD 四个数据集，合计 8,366 张图、39,672 个问题，不含 MPDD（表 1，PDF 第 4 页）。因此本实验没有可以直接引用的公开 MPDD MLLM 基线，比较只能在同一划分、同一提示和同一解析器的内部对照之间进行。

表 2 中 GPT-4o 的七任务平均为 74.92%，异常判别为 68.63%，物体分类为 94.98%；AnomalyGPT 对应的异常判别为 65.57%，七任务平均为 36.52%。这些差距显示问答表现随任务类型变化。MMAD §4.2 将 AnomalyGPT 的跨任务弱表现归因于固定问答训练，这是作者对现象的解释；本文据此关注任务口径，而不把同一机制预设为本实验模型的属性。

![MMAD 标准单参考评估结果](figures/01/mmad_table2_p7.png)

图 4（Jiang 等，2025，PDF 第 7 页；原表 2）。

应分别读取 Anomaly Discrimination 与最右侧 Average 列，后者包含七项任务；AnomalyGPT 行中两列差距尤其明显，表注还说明星号方法使用 0-shot，各行的输入设置需按表注区分。

> we will separately calculate the accuracy of normal and abnormal samples and then use their mean as the final accuracy.
>
> ——Jiang 等，2025，MMAD，§4.1 续文，PDF 第 8 页。[原论文](./_sources/papers/2410.09453.pdf)

这一评价口径对应本实验的均衡准确率（balanced accuracy）：每类先取正常与异常召回率的平均，再对六类宏平均：

$$
\frac{1}{6}\sum_c\frac{1}{2}(TNR_c+TPR_c)
$$

因此，直接的可比对象是相同划分、参考图、文本先验与解析器下的 MLLM 异常判别，以及同一基座微调前后的结果。WinCLIP 类分数方法若参与比较，需要固定验证用阈值并重跑同一留出集；其论文 AUROC 与 MMAD 七任务平均对应各自的输出和评价口径。本实验还取消了课程解析器的无条件模糊匹配回退，分别报告格式错误与答案错误（`work/eval/eval_mpdd.py`，[源文件](../../work/eval/eval_mpdd.py)）。指标定义与不确定度分析见第 05 篇；本节用统一口径支撑内部对照，跨方法结论则以重跑相同留出集为前提。

## MPDD 的采集条件与问题约束

MPDD 原始出处为 Jezek 等的 *Deep learning-based defect detection of metal parts: evaluating current methods in complex conditions*，ICUMT 2021，66–71 页，DOI 10.1109/ICUMT54235.2021.9631567。[IEEE 摘要](https://ieeexplore.ieee.org/abstract/document/9631567)说明其针对涂装金属件制造：相对相机的空间朝向、位置、距离会变，画面可含多个对象，照明强度和非均匀背景也发生变化。[作者仓库](https://github.com/stepanje/MPDD)列出正常训练子集、包含正常与异常的验证子集，以及像素精确缺陷掩码。

本地数据为黑、棕、白三类支架及 connector、metal_plate、tubes，共六类，888 张训练正常图，官方测试部分为 176 张正常、282 张异常，共 1,346 张。该数量由 `work/data/prepared_v3/splits.json`（[划分文件](../../work/data/prepared_v3/splits.json)）中的正常列表及全部缺陷组核对；课程 PDF 第 1 页把测试正常与异常数量对调，本文采用实际数据记录。数据集组成与划分的细节见[第 04 篇](./04_sft_data_and_training.md)。这些采集条件要求判断同时容纳视角、位置、距离、背景和照明的正常变化；参考图提供同类正常外观的一个实例，单一参考对同类允许构型的覆盖有限。

## 双图提示的拼接与来源归属

本实验的提示模板可追溯到 [MMAD 官方 Qwen 实现](https://github.com/jam-cc/MMAD/blob/main/evaluation/examples/Transformers/qwen_query.py)，并在其上增加了课程提供的类别说明。该实现的 `get_query` 使用相同的正常参考说明句、查询引导句、问题列表句和选项字母回答要求，且顺序一致；课程脚本还继承 `GPT4V.gpt4v.GPT4Query`，本地基类保留相同问题解析结构（`LlamaFactory/GPT4V/gpt4v.py`，[源文件](../../LlamaFactory/GPT4V/gpt4v.py)）。因此，模板句序与解析结构归于 MMAD 的 Qwen 评估实现，缺陷说明字典则归于课程脚本。MMR-AD 的[数据卡](https://huggingface.co/datasets/xcyao00/MMR-AD)也列出正常参考、查询、推理文本与最终答案，但其答案还含框坐标和异常标签，本文仅将其作为相似接口的旁证，不作为模板来源。

`work/data/prepared_v3/mpdd_sft_direct.json`（[SFT 数据](../../work/data/prepared_v3/mpdd_sft_direct.json)）中的人类消息按下列片段拼接；为展示结构而分行，运行时除问题和选项的换行外连续连接。`{c}` 与 `{d_c}` 分别替换为类别名和该类完整说明。

```text
Answer with the option's letter from the given choices directly! 
Following is/are 1 image of normal sample, which can be used as a template to compare the image being queried.
Picture 1: <image>
Following is the query image: Picture 2: <image>
Must carefully check for defects in query image. Following is possible decfect description of the {c}
{d_c}
Following is the question list: Question 1: This is a image of {c} Is there any defect in the object? 
A. Yes.
B. No.
```

`images[0]` 对应同类正常参考，`images[1]` 对应查询；异常标签为 A，正常为 B。评估端保持参考先、查询后的内容顺序，并以 `add_vision_id=True` 调用聊天模板生成 Picture 编号，编号生成依据是 `work/models/Qwen3-VL-4B-Instruct/chat_template.json`（[模板](../../work/models/Qwen3-VL-4B-Instruct/chat_template.json)）。训练字符串与评估的分段消息由此在图像角色上对齐；实际像素来源仍有一处差别：SFT 参考路径指向 `references512`，缩略图由 `work/setup/resize_references.py`（[处理脚本](../../work/setup/resize_references.py)）产生，评估仍读取原参考路径。

类别说明由构建和评估脚本读取 `LlamaFactory/eval_anomaly_qwen.py`（[课程脚本](../../LlamaFactory/eval_anomaly_qwen.py)）的 `defect_descriptions` 字面量。它们涵盖正常外观与可能缺陷，所有同类查询共用，属于类别先验而非查询图的人工诊断。例如 connector 说明允许部分挂钩为空，要求检查已有组件的黑色旋钮是否缺失，这把可接受变化写进了判断条件；bracket_black 文字列出漆滴与孔位偏移，本地缺陷目录却为 `hole`、`scratches`，显示说明与本地标签并非完整一一对应。本节确定的共同点是模板句序与图像角色，参考图分辨率差异保留为训练—评估的实现差别，类别说明则按覆盖有限的共享先验使用。

## 有监督重划分换来的收益与代价

实际划分以 seed 42 在每个“类别／缺陷子类型”组内打乱。目标是约六成样本进入训练，但每组训练侧与留出侧都至少保留一张；小子类型受取整和两侧保底约束，会相应偏离六成。设组内样本数为 $n$，训练数为

$$
\min(n-1,\max(1,\operatorname{round}(0.6n)))
$$

余下样本进入留出集。这样可避免小子类型全部落在同一侧，并为 SFT 提供真实异常监督；同一种缺陷已在训练中出现，留出成绩描述已知类别和子类型内的新图表现，未见缺陷泛化需要另行设计划分。依据为构建脚本及 `splits.json`。

最终训练使用 888 张正常、167 张独立异常；留出 176 张正常与 115 张异常，共 291 张。官方测试正常图全部保留，避免再消耗正常评估样本；代价是异常比例从官方测试的 282/458 降为 115/291，原始准确率的含义随之变化。均衡准确率减少类别比例的直接影响，但被移入训练的缺陷分布也随之改变；对完整官方测试重新评估会纳入那 167 张已训练异常，应归为训练后重读而非独立测试。

缺陷查询每张出现三次，正常查询各一次，形成 1,389 条 SFT 记录，其中 A 为 501 条、B 为 888 条。重复时更换正常参考，提高异常监督在损失中的权重并增加配对变化；异常图本身没有增加，A、B 两类也未达到严格数量平衡。三个答案变体使用同一划分；CoT 中的位置、面积与子类型文字由掩码和标签合成，最后字母的准确率只评价答案，解释正确性需要另设评价（构建脚本；`mpdd_sft_direct.json`）。

参考图均从训练正常池选取，这是允许模型查阅正常支持集的设定；留出查询不参与 SFT，输入中的参考图仍属于训练正常图。构建代码检查跨划分字节哈希，且训练配对排除与查询字节相同的参考，保证完全相同的文件不跨两侧复用。当前 `mpdd_test_holdout.json`（[留出问答](../../work/data/prepared_v3/mpdd_test_holdout.json)）的 `similar_templates` 与 `random_templates` 逐项相同，均来自随机选择；已保存评估虽启用 `similar_template=True`，实际配对仍是随机参考，而非 MMAD 的最近邻 1-shot+ 检索（`deliverables/results/ft-direct-direct/metadata.json`，[运行记录](../../deliverables/results/ft-direct-direct/metadata.json)）。这些检查界定了字节级去重与参考图来源。

六类异常留出量依次为 19、21、12、6、29、28。connector 仅 6 张，一张判断翻转便改变该类异常召回率约 16.67 个百分点、均衡准确率约 8.33 个百分点。宏平均给予它与大类相同权重，因此单次 seed 的高分描述的是这一具体划分。本实验已保存结果中的基座直接提示 71.78% 与直接答案微调 93.98%，应读作固定条件下的内部对照，其依据分别是 `deliverables/results/base-direct-262k/accuracy.csv`（[基座结果](../../deliverables/results/base-direct-262k/accuracy.csv)）和 `deliverables/results/ft-direct-direct/accuracy.csv`（[微调结果](../../deliverables/results/ft-direct-direct/accuracy.csv)）。

仍有两项内容未核实：类别缺陷说明文本的具体来源，以及参考图与查询图之间是否存在同一工件或同一拍摄批次的相关性。

## 文献

- Gu, Z. 等（2023）。*AnomalyGPT: Detecting Industrial Anomalies Using Large Vision-Language Models*。[arXiv:2308.15366](https://arxiv.org/abs/2308.15366)。
- Jeong, J. 等（2023）。*WinCLIP: Zero-/Few-Shot Anomaly Classification and Segmentation*。[arXiv:2303.14814](https://arxiv.org/abs/2303.14814)。
- Jiang, X. 等（2025）。*MMAD: The First-Ever Comprehensive Benchmark for Multimodal Large Language Models in Industrial Anomaly Detection*。[arXiv:2410.09453](https://arxiv.org/abs/2410.09453)。
- Jezek, S. 等（2021）。*Deep learning-based defect detection of metal parts: evaluating current methods in complex conditions*。ICUMT 2021，66–71。[DOI: 10.1109/ICUMT54235.2021.9631567](https://doi.org/10.1109/ICUMT54235.2021.9631567)。
