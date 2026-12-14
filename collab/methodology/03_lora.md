# LoRA 微调：适配模块、秩、参数预算与合并

本实验在 Qwen3-VL-4B-Instruct 上施加低秩适配（Low-Rank Adaptation，LoRA），只适配语言模型 36 层中的七类线性层，得到 33,030,144 个可训练参数，占含适配器的完整模型的 0.74%。视觉塔与多模态投影层保持冻结，训练由此集中调整语言侧对既有多模态表示的利用方式。

全文依次说明低秩更新的作用位置、`lora_target: all` 在本实验中的实际范围、秩与缩放配置、由真实矩阵形状得到的参数预算、冻结视觉模块的收益与代价、训练资源，以及部署前的权重合并。与 Hu 等（2021）的原论文相比，本实验有两处主要出入：适配范围同时覆盖注意力和前馈网络，适配器的随机初始化采用 Kaiming 均匀分布而非高斯分布；零初始化的输出侧矩阵与零更新起点则保持一致。

## 低秩约束施加在何处

LoRA 保留基座权重，只训练语言模型中的增量矩阵。这里的低秩假设针对任务适配所需的权重变化，预训练权重本身仍保持原有形状与数值。本文引用的 Hu 等（2021）是本地 arXiv v2，页码均按 PDF 从 1 起计。

> We hypothesize that the change in weights during model adaptation also has a low “intrinsic rank”, leading to our proposed Low-Rank Adaptation (LoRA) approach.
>
> ——Hu 等，2021，§1，PDF 第 2 页。[原文](./_sources/papers/2106.09685.pdf)

对本实验，这一假设对应以有限参数更新利用已有多模态表示完成 MPDD 适配；最优更新的内在秩仍需专门实验识别。设线性层权重为 $W_0\in\mathbb R^{d_{out}\times d_{in}}$，令 $A\in\mathbb R^{r\times d_{in}}$、$B\in\mathbb R^{d_{out}\times r}$，则未缩放更新为 $\Delta W=BA$，前向计算为

$$
h=W_0x+\frac{\alpha}{r}BAx,\qquad \operatorname{rank}(BA)\le r.
$$

训练冻结 $W_0$，仅对 $A,B$ 求参数梯度。两矩阵之间保持线性，因而训练后可以将增量并入原权重。

> We use a random Gaussian initialization for A and zero for B, so ∆W = BA is zero at the beginning of training.
>
> ——Hu 等，2021，§4.1，PDF 第 4 页。[原文](./_sources/papers/2106.09685.pdf)

零更新使训练起点保持基座函数；随机的 $A$ 让 $B$ 获得可学习方向。若两者都为零，乘积对两者的初始梯度也为零。实验产物 [`work/runs/experiment18/train/direct/adapter_config.json`](../../work/runs/experiment18/train/direct/adapter_config.json) 记录 `init_lora_weights: true`。结合运行入口 [`work/training/run_pipeline.py`](../../work/training/run_pipeline.py) 指向的 qwen3vl 环境，PEFT 0.18.1 的 `peft/tuners/lora/layer.py::reset_lora_parameters` 在该分支使用 Kaiming 均匀初始化 $A$、零初始化 $B$。实验由此保留零更新起点，并采用与论文不同的随机分布。[脱敏核查记录](./figures/03/audit_lora.json)。

低秩分解本身并不唯一：对任意可逆矩阵 $R$，$(BR)(R^{-1}A)=BA$，缩放因子 $\alpha/r$ 同样可以吸收进任一因子。有明确含义的是乘积 $BA$ 及其对前向输出的影响，单个因子矩阵的数值没有独立解释，优化轨迹则取决于初始化分布；这也是需要记录实际初始化方式的原因。

![LoRA 原论文低秩更新示意](./figures/03/lora_fig1_p1.png)

图 1（Hu 等，2021，PDF 第 1 页；原图 1）。

看图要点：蓝色基座分支与橙色低秩分支接收同一输入，输出在加号处相加；橙色分支标出随机 $A$、零 $B$ 和瓶颈宽度 $r$。正方形权重是结构示意，本实验的适配矩阵形状见参数复算一节。

## all 的实际边界与原论文的差异

[`work/runs/experiment18/configs/train_direct.yaml`](../../work/runs/experiment18/configs/train_direct.yaml) 中的 `lora_target: all` 需要结合课程版代码解释。[`LlamaFactory/src/llamafactory/model/adapter.py`](../../LlamaFactory/src/llamafactory/model/adapter.py) 先调用 `find_all_linear_modules`；[`model_utils/misc.py`](../../LlamaFactory/src/llamafactory/model/model_utils/misc.py) 遍历模块，筛选类名含 Linear、非 Embedding 的层，并排除 `lm_head`、多模态投影层及被要求冻结的视觉模块。随后 [`model_utils/visual.py`](../../LlamaFactory/src/llamafactory/model/model_utils/visual.py) 的 `patch_target_modules` 再按完整模块路径排除冻结项及冲突项。

产物 `target_modules` 保存七种后缀：`q_proj`、`k_proj`、`v_proj`、`o_proj`、`gate_proj`、`up_proj`、`down_proj`。前四种属于自注意力，后三种属于门控前馈网络（feed-forward network，FFN）。直接读取 [`adapter_model.safetensors`](../../work/runs/experiment18/train/direct/adapter_model.safetensors) 文件头，可见 36 层共 252 对、504 个适配张量，键名均位于语言模型。由此，`all` 的实测边界是语言侧七类线性层；嵌入、归一化参数、输出头和视觉分支均保持原状，参数更新集中于这些适配器。

> We leave the empirical investigation of adapting the MLP layers, LayerNorm layers, and biases to a future work.
>
> ——Hu 等，2021，§4.2，PDF 第 5 页。[原文](./_sources/papers/2106.09685.pdf)

原论文主要实验适配注意力，多数使用 $W_q,W_v$。第 10 页表 5 比较单种、两种及四种注意力矩阵，并通过改变秩维持相同参数预算，其实证范围集中在注意力。本实验同时适配注意力与 FFN，扩展了模块覆盖范围；原论文对串联 adapter 的比较则对应另一类适配结构。

> We automatically identify the appropriate layers to attach adapters through traversing the model layers.
>
> ——Zheng 等，2024，§4.1 “Adapter Attaching”，PDF 第 4 页。[原文](./_sources/papers/2403.13372.pdf)

LlamaFactory 同段转述将低秩适配器加到所有线性层以改善收敛的做法，为本实验的广覆盖方案提供框架层面的依据，实际范围由冻结规则和产物共同确定。增加 FFN 适配使通道特征变换也可调整，同时增加参数和拟合自由度。FFN 对本次性能提升的独立贡献仍需注意力单独适配的对照来识别。

![LoRA 与其他适配方式的原论文比较](./figures/03/lora_table2_p6.png)

图 2（Hu 等，2021，PDF 第 6 页；原表 2）。

看图要点：对照左侧可训练参数列与右侧 GLUE 指标，RoBERTa-base 的 LoRA 为 0.3M，全量微调为 125.0M，平均分分别为 87.2 和 86.4。星号标明引用既有结果，匕首标明另一比较设置；这些文本任务结果用于说明参数效率的动机，本实验的多模态任务表现由自身评估给出。

## r=16 的配置与文献位置

直接训练配置及适配器产物一致记录 $r=16,\alpha=32$，故标准 LoRA 缩放为 2；`use_rslora: false` 选择这一缩放规则。`lora_dropout: 0.05` 在训练时对适配分支输入施加随机失活（dropout），推理时关闭，参数量保持不变；其正则化效果需要独立验证结果来评估。三个变体采用相同参数，见 [`train_cot_generic.yaml`](../../work/runs/experiment18/configs/train_cot_generic.yaml) 和 [`train_cot_prior.yaml`](../../work/runs/experiment18/configs/train_cot_prior.yaml)。

原论文 §4.1 将更新乘以 $\alpha/r$，以减轻改变秩时重新调参的需要，但并未为本实验指定 $\alpha=32$。这里的 16 是每个矩阵更新的秩上界，整个网络由各层更新共同组成。论文正文表 6 在 GPT-3 上考察 $1,2,4,8,64$，附录在 GPT-2 Medium 上测试过秩 16。因而，16 位于正文表 6 的 8 与 64 之间，并有附录实验作为相近设置的参考。三个答案格式变体共享这组配置。

> However, we do not expect a small r to work for every task or dataset.
>
> ——Hu 等，2021，§7.2 脚注 6，PDF 第 10 页。[原文](./_sources/papers/2106.09685.pdf)

论文的小秩结果依赖模型、任务和适配位置，MPDD 上的秩选择仍需本任务的比较。当前实验固定秩 16，记录的是这一容量下的实际适配；更小秩、更少模块或更大秩的相对表现，以及跨 seed 稳定性，留待秩扫描与重复实验确定。

![GPT-3 不同秩的结果](./figures/03/lora_table6_p10.png)

图 3（Hu 等，2021，PDF 第 10 页；原表 6）。

看图要点：横向比较同一模块组合的五个秩，纵向比较 $W_q$、$W_q,W_v$ 与四种注意力矩阵；联合适配时，从秩 1 增至 64 的准确率呈非单调变化。表内秩值为 $1,2,4,8,64$，模块组合均属于注意力。

## 从真实矩阵形状复算参数

[`work/runs/experiment18/merged/direct/config.json`](../../work/runs/experiment18/merged/direct/config.json) 给出语言隐层宽度 $h=2560$、FFN 宽度 $f=9728$、层数 36；查询头数 32、键值头数 8、每头宽度 128。查询投影的输出维度为 $32\times128=4096$，键、值投影的输出维度各为 $8\times128=1024$，输出投影则从 4096 回到 2560；FFN 三类投影分别在 2560 与 9728 之间变换。

每对适配矩阵贡献 $r d_{in}+r d_{out}=r(d_{in}+d_{out})$ 个参数。产物声明 `bias: none`、`modules_to_save: null`，可训练参数由这七类适配矩阵构成。

| 模块 | 输入 → 输出 | 每对表达式 | 每层该模块参数量 |
|---|---:|---:|---:|
| q_proj | 2560 → 4096 | $16(2560+4096)$ | 106,496 |
| k_proj | 2560 → 1024 | $16(2560+1024)$ | 57,344 |
| v_proj | 2560 → 1024 | $16(2560+1024)$ | 57,344 |
| o_proj | 4096 → 2560 | $16(4096+2560)$ | 106,496 |
| gate_proj | 2560 → 9728 | $16(2560+9728)$ | 196,608 |
| up_proj | 2560 → 9728 | $16(2560+9728)$ | 196,608 |
| down_proj | 9728 → 2560 | $16(9728+2560)$ | 196,608 |

每层注意力共 327,680，FFN 共 589,824，合计 917,504；36 层为 $917,504\times36=33,030,144$。FFN 占适配参数的 64.29%，广覆盖方案的主要增量预算由此而来。该复算与适配器文件头逐张量求和、[`logs/train_train_direct.log`](../../work/runs/experiment18/logs/train_train_direct.log) 的记录一致。

日志中的可训练比例为 $33,030,144/4,470,845,952\times100\%=0.7388\%$，四舍五入为 0.74%。分母包含视觉塔、投影层、语言模型全部冻结权重以及新增 LoRA；基座为 4,437,815,808，加上适配参数才得到该分母。框架 [`model/loader.py`](../../LlamaFactory/src/llamafactory/model/loader.py) 和 [`extras/misc.py`](../../LlamaFactory/src/llamafactory/extras/misc.py) 按完整模型参数计数。因此，0.74% 描述相对于完整模型的参数预算，训练显存还取决于基座权重、激活、精度与运行缓存。

## 冻结视觉模块的收益与代价

训练配置将 `freeze_vision_tower` 和 `freeze_multi_modal_projector` 均设为 true，冻结范围的模块清单见[第 02 篇](./02_backbone_and_vision_input.md)中“冻结视觉模块限定监督作用在语言侧”一节。冻结保留了预训练视觉表示，省去这些模块的参数梯度和优化器状态，并把适配预算集中到任务相关的语言端计算；这有助于在小样本条件下控制更新成本和视觉表示漂移。

相应的代价是感知基础保持固定。语言端 LoRA 可以重组已有视觉特征进入语言计算后的信息，图像编码器与跨模态投影则沿用基座参数；若细微缺陷在图像编码或投影时已经丢失，后续语言层只能基于已传入的特征进行适配。训练和推理前向仍执行视觉模块，冻结带来的节省集中在参数更新及其状态。当前结果记录了该冻结设置下的适配效果，联合训练的相对收益需要解冻视觉或投影层的对照来评估。

## 训练资源配置与显存占用

配置采用 bf16、单设备批大小 1、梯度累积 8、学习率 $10^{-4}$、余弦调度和 0.1 预热比例；`cutoff_len: 2048`、`image_max_pixels: 262144` 限制输入规模。训练日志确认单卡、梯度检查点（gradient checkpointing）开启和 522 次更新，三个 epoch 的训练条目数为 1,389。每个 epoch 的 1,389 条样本按有效批量 8 组织为 174 次更新，三个 epoch 对应日志中的 522 次更新；批量扩张来自梯度累积，微批大小保持为 1，显存需求与有效批量因此分开。硬件 16 GB 的来源是 [`deliverables/实验报告.md`](../../deliverables/实验报告.md)。

> In mixed precision training, we set all trainable parameters to float32 for training stability.
>
> ——Zheng 等，2024，§4.1 “Precision Adaptation”，PDF 第 4 页。[原文](./_sources/papers/2403.13372.pdf)

实验日志同样记录适配参数转为 float32，因此 bf16 下仍有一部分可训练状态使用四字节浮点数。冻结参数不参与梯度计算，也无需优化器状态，这是 16 GB 条件下能够训练的节省来源；视觉塔与投影层仍参与每次前向，冻结并不减少这部分计算。激活仍占显存，梯度检查点以反向重算换取激活空间，梯度累积则在一次更新覆盖八个样本的同时逐条处理微批。按常规 FP32 Adam 两个状态估算，适配器优化器状态约为 $33,030,144\times8=264,241,152$ 字节，即 252 MiB；float32 适配器权重及其梯度、冻结基座的 bf16 权重、视觉与语言前向激活与运行缓存还需另行计入，梯度检查点则以反向重算换取激活空间。

[`logs/train_direct_gpu.csv`](../../work/runs/experiment18/logs/train_direct_gpu.csv)、[`train_cot_generic_gpu.csv`](../../work/runs/experiment18/logs/train_cot_generic_gpu.csv)、[`train_cot_prior_gpu.csv`](../../work/runs/experiment18/logs/train_cot_prior_gpu.csv) 的采样显存最大值分别为 14,627、15,237、16,154 MiB。这些是设备已用显存的离散采样，包含其他设备占用，可用于观察三次运行接近设备容量的程度。最后一组已接近 16 GiB，增加输入规模或批大小需要重新评估显存余量。

三份训练日志显示，三条损失曲线在训练前 100 步内先后降到 0.1 以下（直接答案约在第 40 步、通用 CoT 约在第 55 步、缺陷先验 CoT 约在第 60 步），随后保持低位波动；末段取值采用第 520 步的记录。损失轨迹的讨论见[第 04 篇](./04_sft_data_and_training.md)。

## 合并恢复何种结构

> Our simple linear design allows us to merge the trainable matrices with the frozen weights when deployed, introducing no inference latency compared to a fully ﬁne-tuned model, by construction.
>
> ——Hu 等，2021，§1，PDF 第 2 页。[原文](./_sources/papers/2106.09685.pdf)

本实验合并每个目标权重时采用 $W\leftarrow W+(\alpha/r)BA=W+2BA$，然后卸载适配分支。论文所述无额外推理延迟对应这种合并后的结构性质；未合并分支仍执行额外乘法，实际墙钟延迟需要单独测量。框架 `adapter.py` 调用 `merge_and_unload`，[`logs/export_export_direct.log`](../../work/runs/experiment18/logs/export_export_direct.log) 记录合并后的总参数量回到 4,437,815,808。

对比基座 [`work/models/Qwen3-VL-4B-Instruct/config.json`](../../work/models/Qwen3-VL-4B-Instruct/config.json) 与合并配置，两者架构均为 `Qwen3VLForConditionalGeneration`，语言层数、维度、注意力头设置及视觉结构一致。权重文件头显示双方均有 713 个张量，名称和形状逐项相同。这支持合并后恢复基座网络结构、权重数值发生适配的描述；合并前后逐输入的数值等价与 bf16 舍入误差仍待核对。

合并后的配置与基座在结构字段上一致，差别只来自 transformers 版本变化带来的序列化方式不同。合并产物可直接按普通模型加载，代价是每个任务保存一份完整模型；多任务共享基座时，单独保存适配器更节省存储。
