# 基座模型 Qwen3-VL-4B-Instruct 的结构与视觉输入预算

本实验把 MPDD 异常检测组织为双图视觉问答：正常参考图提供类别内比较基准，查询图承载待判定缺陷。输入分辨率决定可保留的细节，视觉—语言接口决定这些细节怎样进入解码器，冻结范围则限定监督能够改变的参数。在 262144 像素上限下，两张图都是 512×512，各产生 256 个视觉 token，含边界共 516 个位置；`cutoff_len=2048` 为文字与回答留下 1532 个位置，已记录的最长样本为 897。路径均相对项目根目录。

## 4B 检查点以两层 MLP 连接视觉编码与语言生成

本地 4B 检查点以 24 层视觉 Transformer（Vision Transformer，ViT）提取特征，经两层 MLP 合并空间 token，并由 DeepStack 将中间层视觉特征送入语言模型前三层；文本侧采用 36 层分组查询注意力解码器。`work/models/Qwen3-VL-4B-Instruct/config.json` 给出的 ViT 隐层宽度为 1024，有 16 个注意力头，前馈中间维度 4096，激活为 `gelu_pytorch_tanh`。输入为三通道，空间 patch 为 16×16，时间 patch 大小为 2；`spatial_merge_size=2` 将相邻 2×2 特征合并。Qwen3-VL 报告第 2 节将 2B/4B 的视觉编码器列为 SigLIP2-Large（300M），并结合二维旋转位置编码与插值绝对位置嵌入适应动态尺寸。

> As in Qwen2.5-VL, we use a two-layer MLP to compress 2 × 2 visual features from the vision encoder into a single visual token, aligned with the LLM’s hidden dimension.
>
> ——Qwen Team，2025，Qwen3-VL，第 2 节，PDF 第 3 页。

本实验的多层感知机连接器（MLP-based vision–language merger）把四个 1024 维特征组织为 4096 维向量，再输出 `out_hidden_size=2560` 的视觉表示，与文本隐层对齐。空间合并由两层 MLP 实现，维度变化为 4096→4096→2560；它将送入语言模型的序列长度缩至合并前的四分之一，ViT 仍先处理完整的 patch 序列。

DeepStack 还从 `deepstack_visual_indexes=[5,11,17]` 提取中间视觉特征，即按零起始索引计数的第 6、12、18 个视觉 block 输出。各分支有专用 merger，主分支使用最后一层视觉输出。

> Subsequently, dedicated vision–language merger modules project these multi-level features into visual tokens, which are then added directly to the corresponding hidden states of the first three LLM layers.
>
> ——Qwen Team，2025，Qwen3-VL，§2.2，PDF 第 4 页。

因此，5、11、17 指视觉侧取特征的位置，语言侧接收位置是前三层。本地实现中，加法发生在各层解码输出的视觉位置，三组特征分别与对应隐状态相加，序列长度保持不变。相关连接与 LayerNorm 细节可见 [Transformers v5.2.0 的 Qwen3-VL 实现](https://github.com/huggingface/transformers/blob/v5.2.0/src/transformers/models/qwen3_vl/modeling_qwen3_vl.py)。

![Qwen3-VL 原论文架构图及完整图注](figures/02/qwen3_fig1_p3.png)

图 1（Qwen Team，2025，PDF 第 3 页；原图 1）。左侧不同尺寸图像对应不同 token 数，右侧 DeepStack 虚线框显示视觉特征通往 LLM Block 1–3 的多条路径；图中 token 数是论文示例，本实验双图长度由下文像素预算推导。

文本解码器在同一配置中为 36 层、隐层宽度 2560、前馈中间维度 9728；查询头 32 个、键值头 8 个，构成分组查询注意力（grouped-query attention，GQA）。每头维度显式设为 128，查询投影输出为 32×128=4096，再投影回 2560 维残差流。词表大小 151936，输入与输出词嵌入共享；文本归一化 `rms_norm_eps=1e-6`。这些结构在本次微调中保持原有规模。

## 位置编码统一双图序列，4B 视觉塔采用全局注意力

M-RoPE 统一双图与文本的位置表示，本实验的 4B 视觉塔则按整图 patch 序列进行全局注意力，视觉前向代价随 token 数增长得更快，因此控制像素预算是必要的。多模态旋转位置编码（Multimodal Rotary Position Embedding，M-RoPE）将位置分成时间、高度、宽度三个分量。Qwen2-VL §2.1 说明，静态图像内时间索引不变，空间索引随二维位置变化；文本使用相同的三个索引。

> For text inputs, these components utilize identical position IDs, making M-RoPE functionally equivalent to 1D-RoPE (Su, 2024).
>
> ——Wang 等，2024，Qwen2-VL，§2.1，PDF 第 5 页。

这让双图与文字能够进入统一解码序列，同时保留图内空间关系。图像顺序和提示中的 Picture 编号承担参考图与查询图的语义区分，像素配准则由数据构造与预处理决定。

![Qwen2-VL 原论文 M-RoPE 图及完整图注](figures/02/qwen2_fig3_p5.png)

图 2（Wang 等，2024，PDF 第 5 页；原图 3）。左侧三元位置索引分别沿时间、高度、宽度变化，中央文字的三个分量同步递增；该图展示前代分量定义，Qwen3-VL 随后改进了这些分量在频率维度上的分配。

> To address this, we redesign the frequency allocation by interleaving the t, h, and w components across the embedding dimensions (Huang et al., 2025).
>
> ——Qwen Team，2025，Qwen3-VL，§2.1，PDF 第 3 页。

本地配置采用 `mrope_interleaved=true`、`mrope_section=[24,20,20]`、`rope_theta=5000000` 与 `rope_type=default`。上述交错配置使每轴覆盖低频与高频，缓解原分段方式的频谱不均衡；section 值描述三个轴的旋转频率分量配置。`max_position_embeddings=262144` 的单位是序列位置，本实验同数值的像素上限以像素计，实际训练长度由 `cutoff_len=2048` 约束。报告讨论的长视频收益对应视频任务，静态缺陷检测的收益需由本任务实验验证。

Qwen2.5-VL §2.1.1 回答了高分辨率 ViT 的计算代价问题：其 32 层视觉塔仅四层使用全局注意力，其他层采用最大 112×112 像素、即 8×8 patch 的窗口注意力（window attention），以局部计算降低全图注意力的开销。

> In our architecture, only four layers employ full self-attention, while the remaining layers utilize windowed attention with a maximum window size of 112×112 (corresponding to 8×8 patches).
>
> ——Qwen Team，2025，Qwen2.5-VL，§2.1.1，PDF 第 4 页。

窗口层将注意力范围限制在局部，少量全局层承担跨窗口交流，前代还以 RMSNorm 做视觉归一化、以 SwiGLU 作激活。本实验 4B 配置的视觉激活为 GELU，本地实现的视觉 block 与 merger 使用 LayerNorm，注意力按整幅图像的 patch 序列计算，文本侧使用 RMSNorm。因此，像素预算直接控制本实验全局注意力的序列规模，前代窗口优化则作为高分辨率视觉塔的对照设计。

![Qwen2.5-VL 原论文架构图及完整图注](figures/02/qwen25_fig1_p3.png)

图 3（Qwen Team，2025，PDF 第 3 页；原图 1）。右侧明确区分 Full Attention 与 Window Attention，并标出 RMSNorm、SwiGLU 和底部窗口划分；这些标识用于辨认前代结构，本实验 4B 的模块以本地配置为准。

## 像素预算确定双图占用 516 个位置

在 262144 像素上限下，本实验两张输入图均为 512×512，各产生 256 个视觉 token，含四个视觉边界共 516 个位置；`cutoff_len=2048` 为文字与回答留下 1532 个位置，已记录最长样本为 897。动态分辨率（dynamic resolution）按输入尺寸生成可变数量的视觉 token，具体数量由处理器的缩放和网格对齐决定。

> Unlike Qwen-VL, Qwen2-VL can now process images of any resolution, dynamically converting them into a variable number of visual tokens.
>
> ——Wang 等，2024，Qwen2-VL，§2.1“Naive Dynamic Resolution”，PDF 第 4 页。

Qwen2-VL 同页以 patch=14 举例：224×224 图像合并后有 64 个视觉 token，加首尾边界共 66 个。本实验采用本地配置中的 patch=16，并按 16×2=32 的空间对齐粒度计算每个合并 token。

`work/models/Qwen3-VL-4B-Instruct/preprocessor_config.json` 与模型配置一致：`patch_size=16`、`merge_size=2`、`temporal_patch_size=2`，三个通道的均值与标准差均为 0.5。静态图像复制为相同的两帧以组成一个时间 patch，时间网格长度 T=1，token 数由单帧空间网格计算。设处理器最终输出尺寸为 H′×W′，两边对齐到 32 的倍数，则

$$
N_{\mathrm{patch}}=1\times\frac{H'}{16}\times\frac{W'}{16},\qquad
N_{\mathrm{vision}}=\frac{N_{\mathrm{patch}}}{2^2}
=\frac{H'W'}{1024}.
$$

训练配置 `work/runs/experiment18/configs/train_direct.yaml` 及两个 CoT 配置均设置 `image_max_pixels=262144`。最终面积受该上限约束时，单图视觉 token 上界为 ⌊262144/1024⌋=256。对本实验方形图像可以得到确切值：1024×1024 查询图按比例缩至 512×512，参考图已为 512×512；每图产生 32×32=1024 个 patch，再合并成 16×16=256 个视觉 token。

预处理文件的 `size.shortest_edge=65536`、`size.longest_edge=16777216` 在该处理器实现中表示面积界限，字段名中的 edge 并不改变其面积量纲。LlamaFactory 的 `data/mm_plugin.py` 先按 `image_max_pixels` 缩图，再交给图像处理器对齐网格。上述 256 对应已核查的方形 MPDD 输入；更换长宽比后，二次尺寸取整后的面积需按完整处理链重新计算。

每幅图还占用 `vision_start`、`vision_end` 两个边界位置，双图内容因而为 512 个视觉 token，含边界为 516。总长还包括类别描述、问题、角色标记和监督答案，非视觉内容预算为 2048−516=1532。`deliverables/实验报告.md` §2 记录最长样本为 897，其中除双图及其边界外占 381 个位置，距截断线尚有 1151 个位置。

## 独立缩放副本固定正常参考图的视觉预算

离线参考副本将正常参考图统一为 512×512，固定其视觉预算并保留原始查询图。`work/tools/build_mpdd.py` 将 `images[0]` 固定为同类正常参考、`images[1]` 固定为查询；训练参考选择排除与查询 SHA-256 相同的图像，使比较对象具有正常基准含义，并避免正常样本直接与自身比较。`work/setup/resize_references.py` 用 LANCZOS 将参考图按比例缩入 512×512，转为 RGB，以原路径哈希命名新的 PNG，只替换 SFT 数据中的第一条图像路径，原图和查询路径保留。它拒绝已有输出目录，并以排他写入方式创建文件，保留原始数据与派生输入的对应关系。

对三种 SFT 文件和其引用图像头的只读检查确认：每种格式 1389 条记录均有两图，引用的 694 张独立参考图均为 512×512，1055 张独立查询图均为 1024×1024。检查摘要保存于 `collab/methodology/figures/02/source_audit.json`。

离线参考副本相对在线缩放没有额外 token 节省：正式 262144 配置下，两图最终均为 512×512，各产生 256 个视觉 token。另存文件的作用是把参考尺寸和处理方式固定下来；显存变化还涉及查询图、语言序列和运行时占用，需结合实测峰值解释。重采样也会改变正常纹理的高频细节，细小划痕和反光差异可能随之减弱，分辨率对检测性能的影响由消融实验检验。

评估链沿用留出题库中的参考路径：缩放脚本原样复制留出题库，`work/eval/eval_mpdd.py` 根据其中路径读取参考图，再由处理器应用面积上限。训练参考使用离线缩放副本，评估参考按评估脚本的在线处理链读取，两者具有相同目标预算，具体重采样过程按各自脚本执行。

## 262144 像素上限在 16 GiB 显卡上留下运行余量

262144 像素上限使五步冒烟的整卡峰值由 16027 MiB 降至 14627 MiB，满足 15 GiB 计划阈值，同时减少双图视觉 token 和全局注意力开销。`deliverables/实验报告.md` §3 与 `work/training/README.md` 记录了 16 GiB 显卡上、512 像素参考图、2048 截断长度、直接答案五步冒烟的比较。501760 时整卡、PyTorch 分配、保留峰值分别为 16027、11143、15438 MiB；262144 时分别为 14627、10687、14038 MiB。整卡峰值下降 1400 MiB，分配峰值下降 456 MiB；两项口径的差额包含激活张量之外的运行时占用，显存节省应按分项数值解释。

计划阈值 15 GiB=15360 MiB：501760 超过阈值 667 MiB；262144 低于阈值 733 MiB，并相对 16384 MiB 总容量留下 1757 MiB、约 1.72 GiB。这构成选择较低预算的工程依据。五步结果用于比较设置，整段训练还需参考正式训练曾达到的 16154 MiB 整卡峰值；整卡计量还包括框架外与桌面进程占用。

在相同 16×16 patch、2×2 合并下，501760 对应面积预算上界 490 个视觉 token；方形查询经 32 倍数对齐至 704×704 时实际为 22²=484。固定参考图仍为 256，故双图内容由约 740 降至 512。减少 token 会降低语言层激活规模，也降低视觉前向计算量。主干权重规模保持固定；冻结视觉塔省去其参数更新需求，视觉前向的临时张量、传入语言侧的特征以及语言层反向激活仍占内存。

固定宽度和层数时，许多激活项随微批大小 B 与序列长度 L 近似按 BL 增长；朴素全局注意力的分数矩阵还有 BL² 项，具体峰值受注意力实现、检查点及分配器影响。三份训练 YAML 使用 `per_device_train_batch_size=1`、`gradient_accumulation_steps=8`、`bf16=true`：累积得到八个样本的更新规模，同时仅保留单个微批的完整前向激活。实测覆盖这一组合，其他 batch 设置的可运行性需按相应序列长度重新测量。

## 冻结视觉模块限定监督作用在语言侧

本次 LoRA 冻结视觉塔、主投影器和 DeepStack 分支，通过语言侧适配器调整对既有视觉特征的利用，视觉编码器产生的特征仍由预训练参数决定。三份训练配置同时设置 `freeze_vision_tower=true`、`freeze_multi_modal_projector=true`。`LlamaFactory/src/llamafactory/model/model_utils/visual.py` 对 `qwen3_vl` 注册的视觉范围包括 `visual.pos_embed`、`visual.patch_embed`、`visual.blocks`、`visual.deepstack_merger_list`，主投影器为 `visual.merger`；这些模块被排除出 LoRA 目标。因而 patch 投影、视觉注意力与前馈、位置嵌入、主 merger 和三条 DeepStack merger 均保持原权重。

配置中的 `lora_target: all` 按上述冻结范围注册目标，LoRA 同时保留原语言主干权重，变化来自附加低秩参数。适配模块与参数量见[第 03 篇](03_lora.md)。

这种范围允许模型学习如何利用既有视觉特征作比较、将差异映射到缺陷描述和答案格式，语言层的多模态交互也可能改变。训练带来的变化应解释为特征利用、类别先验利用和答题格式适配的混合结果；若缺陷信息在缩放、patch 编码或合并中已经丢失，语言侧适配器缺少直接恢复原像素的通路。视觉编码器是否学出新的缺陷纹理表征，需要另行采用可训练视觉塔或表征探针验证。

## 两种评估提示共用模板并具有不同生成预算

训练与评估共用 `qwen3_vl_nothink` 的双图角色格式；direct 与 reasoning 通过自然语言提示区分，生成上限分别为 128 和 256，因此两列结果同时包含提示方式与输出长度预算的差异。三份 YAML 均选择 `qwen3_vl_nothink`。`LlamaFactory/src/llamafactory/data/template.py` 中该注册项用 `im_start/im_end` 包装用户和助手消息，将 `im_end` 设为停止词并替换 EOS；多模态插件把图像占位符展开为视觉边界与相应数量的 `image_pad`。该项未使用 `ReasoningTemplate`，助手正文仍可包含自然语言推理。

`build_mpdd.py` 的 direct 答案为 `Answer: X.`，另外两种答案为程序生成的比较文字后接最终答案，它们都由同一模板封装。模板名称描述聊天封装与停止方式，direct 的直接作答和 CoT 的比较文字由数据与提示确定；生成比较文字是否忠实反映内部推理，需要单独评估。

评估的 `make_payload` 用自然语言切换 direct 的直接选字母要求与 reasoning 的先逐步思考、最后给出 `Answer:` 要求；`apply_chat_template(..., add_generation_prompt=True, add_vision_id=True)` 依照模型的 `chat_template.json` 添加助手起始和 Picture 编号，使图片顺序与训练提示衔接。脚本沿用同一套权重与聊天模板，通过提示文本和生成参数切换两种评估方式。

`deliverables/results/<setting>/metadata.json` 显示报告采用的八组评估均为一张参考图、262144 像素上限；direct 生成上限 128，reasoning 为 256。旧目录 `base-direct` 使用 1003520，报告对应的直接基座目录是 `base-direct-262k`，两者代表不同像素设置。两列结果明确包含输出长度预算差异：direct 最多生成 128 个 token，reasoning 最多生成 256 个 token，同时两者的提示要求也不同。严格的等预算对照需统一最大生成长度，再单独改变提示要求。相同双图任务及角色格式支持比较答案行为，新的视觉推理机制则需额外的探针或因果实验验证。

现有长度记录尚未覆盖三种格式的全部样本，全量序列是否均低于 2048 仍需完整编码结果。262144 像素上限及 512×512 参考图对检测性能的影响尚缺分辨率消融。训练与评估参考图具有相同目标预算，但两条处理链的重采样结果是否逐像素一致仍未验证。

## 文献

1. Qwen Team，2025。[Qwen3-VL Technical Report，本地 PDF](_sources/papers/2511.21631.pdf)，§2–2.2，PDF 第 3–4 页。
2. Wang 等，2024。[Qwen2-VL，本地 PDF](_sources/papers/2409.12191.pdf)，§2.1，PDF 第 4–5 页。
3. Qwen Team，2025。[Qwen2.5-VL Technical Report，本地 PDF](_sources/papers/2502.13923.pdf)，§2.1–2.1.1，PDF 第 3–4 页。
