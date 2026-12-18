# 哪些评价设计已经有先例，又有哪些结论值得我们自己验证？

2026 年 12 月 14 日 · 中期报告用的针对性比较 · [回到本轮验证](../reports/qserve-reuse.md)

**最值得保留的问题是，当一道题会产生下一步计算要用的量化表示时，怎样判断这份实现可以独立使用，又怎样公平地比较下游实现？** 这可以作为贯穿三个研究问题的具体案例，无需为它另设一个 RQ。

现有工作已经覆盖论文出题、结构化输入、真实张量重放、状态写回、舍入区间和检查器审查。我们的证据集中在 QServe 的三个任务，能够说明选择怎样的边界和输入会影响一次实际评价。尚未证明这套组合比已有基准普遍更好。

## 1　任务如何划界

| 最接近的先例 | 核对到的事实 | 在报告中应怎样使用 |
|---|---|---|
| [SOL-ExecBench §3](https://arxiv.org/html/2603.19173v1) 与 [Quant 数据](https://huggingface.co/datasets/nvidia/SOL-ExecBench/blob/63699402f003496acc3af4eb534a5304a8ac1ea9/data/Quant.parquet) | 003 从 FP8 输入做 Gate、Up 投影和 SiLU 乘法，返回 BF16。029 还在内部量化中间结果并完成 Down 投影，返回 BF16。 | 同样涉及门控 MLP，外部必须验证的东西不同。T2 单独返回 INT8 码和 FP16 尺度，T1 Down 把它们当作输入。可以定位哪一段违反接口，代价是分段计时无法衡量整段融合的收益。 |
| [D2K-Bench §2](https://arxiv.org/html/2610.03226v1) 的 [Four Over Six 来源文件](https://github.com/SpotTheKitty/D2K-Bench/blob/dcd24c8fc213c37ce9312207b51f907b68109d16/dataset/fouroversix_nvfp4_quant/paper/source.yaml) | 任务文件同时指明论文、上游实现和固定代码版本。 | 必须承认研究论文与软件联合出题的先例。我们的任务构建要给出可以核对的边界理由。 |
| [QServe](https://arxiv.org/abs/2405.04532v3) 与 [OmniServe 第 66–113 行](https://github.com/mit-han-lab/omniserve/blob/02b2925aa6fa3b92b06316a1524b7f38922cd9c8/omniserve/modeling/models/llama_w4a8_unpad.py#L66-L113) | MLP 在激活计算和下投影之间实际传递量化后的张量和尺度。G128 使用[不额外求和的激活路径](https://github.com/mit-han-lab/omniserve/blob/02b2925aa6fa3b92b06316a1524b7f38922cd9c8/omniserve/modeling/layers/activation.py#L37-L77)。 | 这是选择 T2 输出与 T1 输入的直接依据。上游缓冲区约定与允许怎样合并内部计算应分开写。 |

**如何复核 SOL 两个例子。** 在固定版本的 Quant.parquet 中按 name 找到 003 和 029。003 的 reference 字段第 244–303 行生成输入，303–361 行定义计算。029 的第 375–470 行包含中间量化和下投影。本轮未在 SOL 上运行项目候选，两题算法和接口均不同，不能拿时延相除。

## 2　什么证据能支持真实、有效和可复用的输入

| 研究 | 输入从哪里来 | 项目应保留的区别 |
|---|---|---|
| [Atrex §3](https://arxiv.org/html/2607.14541v1) | 形状优先取追踪到的张量维度，缺失时补充部署配置和典型动态尺寸。[002](https://github.com/wsgcz/atrex-bench/blob/feb6dc96cdc8057b57d6e137fa073aacadb7a5ba/data/block_scaled_mm/input.py) 从共同的随机原值产生 FP8 码和尺度。[012](https://github.com/wsgcz/atrex-bench/blob/feb6dc96cdc8057b57d6e137fa073aacadb7a5ba/data/fused_rmsnorm_quant/input.py) 分别生成输入、残差和权重。 | 有生产尺寸、按值构造相关输入、保存真实联合激活，是不同的证据。同一套 Benchmark 中可以并存多种方法。 |
| [SOL 的 Quant 子集](https://huggingface.co/datasets/nvidia/SOL-ExecBench/blob/63699402f003496acc3af4eb534a5304a8ac1ea9/data/Quant.parquet) | 003 用同一个随机 FP32 张量生成 FP8 数据和相关尺度。自定义入口足以实现关联生成。 | 不能把已有框架描述为只能独立随机生成。本文重在能否从同一次前向的配对投影重建两个任务所需的输入。 |
| [FlashInfer-Bench 的 Workload](https://arxiv.org/html/2601.00227v1) 与 [FastKernels 附录 D、E](https://arxiv.org/html/2605.23215v3) | FlashInfer 支持保存的张量、随机数及标量。FastKernels 区分形状采集和特定算子的真实输入重放，还可按原模型权重准备流程生成量化布局。 | 真实张量的采集与重放已经有先例。要说明保存了什么、重新生成了什么。T1 用浮点模型激活和另取的量化权重，T3 重建历史缓存。 |
| [Mystique §4.4](https://arxiv.org/html/2301.04122v3) | 重放时会把先前算子的中间结果传给下游，外部张量可重新生成。 | 跨算子关系早已用于整体执行重放。独立考核 T1 时由评测器固定上游结果，避免 T2 的实现选择进入 T1 的分数。 |

**本轮新增的实验依据。** 四篇文章的 12 组配对在原始记录和两题输入层面都能重建。官方 CUDA 与固定生成器相比，2 组出现许可范围内的差异。将这两组不同输入分别送入相同的下投影，会改变部分输出。因此“同源”适合讨论任务间复用，而“相同的具体张量”适合限定同一道题内的公平比较。尚未测试这几处差异能否改变速度排序或模型准确率。

## 3　怎样验证数值、表示和状态

| 做法和直接来源 | 检查的对象 | 对我们有什么约束 |
|---|---|---|
| [SOL 比较器](https://github.com/NVIDIA/SOL-ExecBench/blob/a9fa0804c793d438e70850c33fe34426e66d53dd/src/sol_execbench/core/bench/correctness.py#L91-L145) 与 [评测入口](https://github.com/NVIDIA/SOL-ExecBench/blob/a9fa0804c793d438e70850c33fe34426e66d53dd/src/sol_execbench/driver/templates/eval_driver.py#L545-L558) | 每个返回张量分别检查绝对、相对误差与匹配比例，可选最大误差上限，另有非有限值检查。 | 99% 的比例没有规定整数码能差多少，也没有规定同一块的尺度和码是否相容。 |
| [Atrex 012 返回值](https://github.com/wsgcz/atrex-bench/blob/feb6dc96cdc8057b57d6e137fa073aacadb7a5ba/data/fused_rmsnorm_quant/reference.py) 与[比较函数](https://github.com/wsgcz/atrex-bench/blob/feb6dc96cdc8057b57d6e137fa073aacadb7a5ba/src/atrex_bench/eval/correctness.py#L165-L217) | 返回 FP8、FP32 尺度和残差。比较器按输出分别处理，浮点走 allclose，非浮点比较相等。 | 多输出分开验证已有先例。不能由每个分量单独通过推断整体一定能由同一算法路径生成。T2 目前也有这个局限。 |
| [D2K Four Over Six](https://github.com/SpotTheKitty/D2K-Bench/blob/dcd24c8fc213c37ce9312207b51f907b68109d16/script/evaluator/correctness_modes.py#L205-L314) 与[任务配置](https://github.com/SpotTheKitty/D2K-Bench/blob/dcd24c8fc213c37ce9312207b51f907b68109d16/dataset/fouroversix_nvfp4_quant/evaluator/config.json) | amax 要精确。码不同但尺度相同会被拒绝。有输入时检查尺度变化的 16 值块能否整体匹配允许的两种编码之一。变化块比例还须严格小于 0.1%。 | 这是量化码与元数据联合检查的直接先例。不能照搬其尺度不变就拒绝变码的条件，本次 A8 上游实现出现的 8 个差异恰好都没有改变尺度。 |
| [D2K 分页缓存](https://github.com/SpotTheKitty/D2K-Bench/blob/dcd24c8fc213c37ce9312207b51f907b68109d16/script/evaluator/correctness_modes.py#L8-L95) 与[启用配置](https://github.com/SpotTheKitty/D2K-Bench/blob/dcd24c8fc213c37ce9312207b51f907b68109d16/dataset/ds4_swa_decode/evaluator/config.json#L283-L291) | 先用参考执行前后的字节差找变化范围，拒绝范围外改动，比较变化掩码，再解码选中记录并做数值比较。 | 不能声称状态验证是新的。该模式针对 FP8 分页缓存。我们的 KV4 要核对本步输出、写入范围和整头表示。暂缺真实错误写回样本，尚不能判定哪一种办法漏检更少。 |
| [Shi, numoracle，v2](https://arxiv.org/html/2610.38983v2) | 从标注精度的参考程序推导逐元素接受区域，处理舍入区间与块量化。论文实验含 SwiGLU，库支持 FP8、MXFP4、NVFP4 等量化操作。理论结论依赖明示的硬件和计算假设。 | **最直接的理论先例。** 不能把按输入推导区间写为原创，也不能借用其证明来保证我们的 H100 经验区间。本次仅验证具体 QServe 接口和实际输入。 |
| [Measuring the Checker](https://arxiv.org/html/2609.22220v1) 与 [The Correctness Illusion](https://arxiv.org/abs/2606.20128v2) | 前者验证测试输入能否接受正确对照，并为变异错误寻找实证反例。后者主要用预置转写错误和正确控制组验证检查方法。 | 对输入和检查器同时做验证已有系统研究。我们以真实 Agent 提交及独立复算补充案例。一次错误跑 10 个场景仍只有一个已知错误。 |
| [Wang 等，2026](https://arxiv.org/abs/2611.40607v1) | 以实际 kernel 替换和受控扰动观察下游模型变化。 | 本次仅重算下一层投影。没有证据判断对整模型精度的影响，也没有理由把码的差异数当作模型损失。 |

## 4　SOL 的 99% 到底指什么

本轮从 NVIDIA 的固定版 [Quant.parquet](https://huggingface.co/datasets/nvidia/SOL-ExecBench/blob/63699402f003496acc3af4eb534a5304a8ac1ea9/data/Quant.parquet) 直接统计。已核对下载文件与本地快照一致。没有运行其中的用户程序。

- 33 道题，26 道声明自定义输入函数。518 条 workload 中有 406 条使用自定义输入字段。32 道题各 16 条，023 有 6 条。论文概述与该数据快照的统计口径要分开。
- 518 条均配置绝对容差 0.005、相对容差 0.02、匹配比例 0.99。按输出张量分别要求至少 99% 的元素满足 `|结果 − 参考| ≤ 0.005 + 0.02 × |参考|`。这不是允许 1% 的量化码任意改写。
- 54 个声明的输出字段中，41 个为 BF16，7 个为 FP32，3 个为 FP16，3 个为 INT64 路由索引。这个快照里没有直接声明 INT8 量化码输出。不要把这个统计扩大到 SOL 的其他类别、其他版本或其他 Benchmark。
- [逐题清单](../reports/milestone/sol-quant.csv) · [汇总](../reports/milestone/sol-summary.json) · [扫描方法](../experiments/workload/scan_sol.py)

## 5　建议写进报告的判断

保留三个研究问题。正文只需要说明三个选择各有什么根据。上游实际接口决定哪些表示必须外露，任务之间可以复用采集记录，任务内部要使用相同的具体输入。正确性判据需要与允许的计算变化相符。

**最强的反方意见**是现有平台完全可以接入 QServe 和自定义输入，专门另做基准是否有必要。可以承认它们有此能力。我们的可检验工作是把 QServe 的接口、数据与允许的差异具体化，并用官方实现和真实提交验证判定后果。本轮证据支持这项工作在所选任务中的作用，尚不足以证明需要全新基础设施或跨算法的普遍优势。

**正文优先引用** SOL 003/029、D2K、Atrex、numoracle 与 Measuring the Checker。FlashInfer、FastKernels 和 Mystique 支持输入来源的讨论。Wang 等适合放局限。无需逐篇介绍。

**证据范围。** 本次对照论文、题包、评测器及已有实验记录。D2K 论文指向的 QwenLM 仓库本次文件访问返回 404，具体规则按上面固定镜像核对。Atrex 也按固定镜像核对。镜像代码说明该快照的行为，不能替代作者论文实验版本的证明。没有在这些 Benchmark 上重新运行 Agent，没有估算跨平台胜负。
