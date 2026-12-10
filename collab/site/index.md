<div class="hero">
<div class="kicker">人工智能基础 · 大作业 · 选题 4</div>

# 多模态质检大模型微调

<p class="lead">把一块 16 GB 笔记本显卡能装下的多模态大模型，微调成会看工业缺陷、会回答“这张图有没有问题”的质检助手。基座 Qwen3-VL-4B-Instruct，框架 LlamaFactory，数据 MPDD，方法是 LoRA SFT，留出集 291 张，六类宏平均最高 <strong>93.98%</strong>。</p>

<div class="hero-actions">
<a class="button primary" href="handbook.html">30 分钟看懂 →</a>
<a class="button" href="reproduce.html">2 小时复现</a>
<a class="button" href="grpo.html">GRPO Bonus</a>
<a class="button" href="reading.html">文献清单</a>
</div>

<div class="stat-grid">
<div class="stat"><span class="num">888</span><span class="lbl">训练正常图<br>六类金属件</span></div>
<div class="stat"><span class="num">291</span><span class="lbl">留出评估图<br>176 正常 + 115 异常</span></div>
<div class="stat"><span class="num">71.78<small>%</small></span><span class="lbl">基座宏平均<br>直接提示</span></div>
<div class="stat"><span class="num">93.98<small>%</small></span><span class="lbl">最高宏平均<br>直接答案变体</span></div>
<div class="stat"><span class="num">0.74<small>%</small></span><span class="lbl">可训练参数<br>33,030,144</span></div>
</div>
</div>

## 先看结果

![四个模型 × 两种评估提示的六类均衡准确率宏平均。虚线是课程 60% 验收线。](../assets/img/accuracy_matrix.png)

<p class="small muted center">图：8 组主评估的宏平均。直接答案变体配直接提示达到 93.98%；CoT 变体在“先思考再作答”的提示下反超。原始数据在 <code>deliverables/results/*/accuracy.csv</code>。</p>

一句话读图：**微调把基座从 71.78% 拉到 93.98%，但 CoT 的收益取决于评估提示是否与训练格式一致。** 这不是“CoT 一定更好”的故事，而是“格式对齐很重要”的故事。

## 这个项目在解决什么

<div class="route-grid">
<div class="card">
<h3>传统方法只给分数</h3>
<p>PatchCore 一类方法输出异常分数，能告诉你“像不像正常”，但说不出“哪里不对、是什么缺陷”。</p>
</div>
<div class="card">
<h3>VQA 把检测变成问答</h3>
<p>每题给一张同类正常参考图、一张待检查图、缺陷描述和选项。模型输出选项字母，答案可直接判对错。</p>
</div>
<div class="card">
<h3>LoRA 让 4B 模型可训练</h3>
<p>只训练 0.74% 的参数，冻结视觉塔与投影层；522 步、单卡 16 GB，能在笔记本上完成。</p>
</div>
</div>

## 三条阅读路线

<div class="route-grid">
<a class="route-card card" href="handbook.html">
<span class="route-time">30 分钟</span>
<h3>只看懂</h3>
<p>任务、数据、方法、结果、错误分析与诚实边界。读完能向答辩老师讲清 93.98% 是怎么来的、哪里不能夸大。</p>
<span class="route-who">适合：全体组员、答辩旁听</span>
</a>
<a class="route-card card" href="reproduce.html">
<span class="route-time">2 小时</span>
<h3>能复现</h3>
<p>环境检查 → 数据构建 → 5 步冒烟 → 训练 → 合并 → 评估。每一步有命令、预期输出和失败排查。</p>
<span class="route-who">适合：数据 / 训练角色</span>
</a>
<a class="route-card card" href="grpo.html">
<span class="route-time">2–3 小时</span>
<h3>做 Bonus</h3>
<p>GRPO 的组采样、奖励、优势，奖励设计表，可刷分路径，以及 16 GB 能做的 best-of-G 演示。</p>
<span class="route-who">适合：训练 / 文献角色</span>
</a>
</div>

## 这套包里有什么

| 页面 | 你会得到 | 建议读者 |
|---|---|---|
| [30 分钟速览](index.html) | 5 个关键数字、三条路线、结果图 | 所有人 |
| [深读手册](handbook.html) | 任务/数据/方法/结果/错误分析/术语，含可交互准确率矩阵与 LoRA 参数估算 | 想讲清楚的人 |
| [文献清单](reading.html) | 四层分级阅读：直觉 → 微调 → GRPO/RLVR → 任务与应用；每篇标注“为什么读、读哪节、多久” | 文献 / 写作角色 |
| [2 小时复现](reproduce.html) | 环境、数据、冒烟、训练、合并、评估、Agent 提示词库 | 数据 / 训练角色 |
| [GRPO Bonus](grpo.html) | 原理、奖励设计、零方差问题、best-of-G 协议、升级路径 | 训练 / 答辩角色 |
| [团队与提交](team.html) | 4 次组会日程、A/B/C/D 角色、提交清单、PPT 10 页、20 题答辩题库 | 组长 / 汇报角色 |

三份可动手的材料：[数据与划分教程](tutorial_01.html)（marimo，可改类别看 mask）、[评估与错误教程](tutorial_03.html)（marimo，复算宏平均与 FP/FN）、[GRPO 奖励设计工作纸](tutorial_04.html)（规则、权重与 best-of-G 记录表）。

## 先记住的诚实边界

::: {.callout .warn}
<span class="callout-title">四个不能省略的限定</span>

1. **GRPO 没有真实训练。** 16 GB 显存跑不动，本包只做“奖励设计 + best-of-G 演示”。best-of-G 是推理时重排，不是策略优化。
2. **291 张是内部留出集，不是官方测试集。** 异常训练样本来自原测试集的一部分，93.98% 不能与论文的全测试集数字直接比较。
3. **CoT 是合成监督。** 文本按标签与 mask 程序化生成，只说明“模型学会了按格式先比较再作答”，不代表它真的在看图推理。
4. **单 seed、单次分层划分。** 每类留出缺陷只有 6–29 张，connector 仅 6 张；1 个百分点的差异不显著。
:::

这些限定不是自我否定，而是答辩时最容易被追问的地方。先把它们说清楚，后面所有数字才站得住。

## 从这里开始

<div class="grid-2">
<div class="card">
<h3>我是组员，只有 30 分钟</h3>
<p>读 <a href="handbook.html">深读手册</a> 的第 1–3 节，打开 <a href="handbook.html#interactive-accuracy">交互准确率矩阵</a> 自己点几下。不懂的术语在页末术语表查。</p>
</div>
<div class="card">
<h3>我要上手跑</h3>
<p>直接去 <a href="reproduce.html">2 小时复现</a>。先跑只读环境检查，再决定是否做 5 步冒烟；没有 GPU 也能完成第 0–2 步和评估复算。</p>
</div>
</div>

<p class="small muted">本页所有数字与图表来自 <code>deliverables/</code>；页面为静态离线 HTML，双击即可打开，不依赖网络。</p>
