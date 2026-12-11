# R4 后研究计划

研究对象是量化 kernel benchmark。我们希望测量 Agent 能否从一份公开规格出发，在真实模型形状和有明确来源的输入上实现正确、高效的计算。Agent 的模型与提示是实验条件。本阶段证据只支持两道 QServe 题的可行性；与其他 benchmark 的覆盖差异仍需回到论文、源码和数据集逐项核实。

## 已实现及验证

1. 从固定 QServe 实现中划定两个边界。Task 1 从 runtime packed W4、分组元数据和 A8 激活计算 FP16 GEMM；Task 2 从拼接的 gate/up 输入计算 SiLU、乘法及逐行动态量化。每题用 **Definition** 规定张量、接口与语义，用公开 **Reference** 解释计算，用 **Workload** 区分正确性与性能用例。真实权重、真实模型 shape 和合成激活分别记录来源。
2. Builder 将公开材料生成题包。**Solution** 提供单入口 run，可自行拆分或融合。**Evaluator** 物化输入，由独立 **Oracle** 生成期望值，按任务的 **Checker** 验证输出；通过校验的性能用例与固定官方软件 **Baseline** 在相同条件下配对比较。默认流计时覆盖整次调用，分别记录冷 L2 和热缓存。组件、来源和测量边界见[运行说明](../benchmark/README.md)。
3. 架构借鉴 SOL-ExecBench，并复用部分数据模型。相关输入的生成、Oracle、数值政策、测量与逐 workload 记录由本项目实现。当前交付包括可运行的本地执行链；完整 SOL 格式互操作与硬件模型评分未经过验证。
4. R4 在同一模型、两个独立上下文上各收两次提交。先从通过公开必需测试的候选按冷 L2 成绩选择，再对入选源码做一次私评。GEMM 第一版通过 28/28，SiLU 第二版通过 3/3；相对官方的公开性能冷/热速度比分别为 0.360×/0.353× 和 1.285×/1.198×。私有阶段换种子，部分形状和权重共享。详见[实际协议](../reports/quantbench/r4/protocol.md)及[逐题结果](../reports/quantbench/r4/results.md)。

## 暂定政策与下一阶段

- GEMM 使用 SOL-style 元素容差、匹配比例和最大绝对误差上限；SiLU 按输入推导 codes 与 scales 的区间，分别验收。两项政策版本固定于 R4，后续任务需依据自身合法域选取政策。SOL Score 在 R4 为 null。
- 首批两题的原型和 Pilot 验证已完成，专项验证告一段落。现有 GEMM 消费已量化权重，两题均未覆盖 KV4 计算。下一阶段先对照 QServe 论文与固定版本的真实源码，评估 KV4 Attention、KV4 Quantization/Cache Update、Progressive Group Quantization Producer 和 SmoothAttention 相关计算能否提取为独立可测任务，同时调研其他量化论文中的互补计算。对各候选核对论文版本、真实代码、数据与许可，确认计算边界、模型形状、输入表示、独立真值及可复现软件基线，再按[最小接入步骤](../benchmark/adding-a-task.md)完成 CPU/GPU 验证。具体论文和任务待选定。
- 硬件感知指标单独研究，先验证计算与流量模型及设备锚点。新增任务可先报告延迟和软件基线速度比。
- 正式多任务 Agent 实验仍待确定模型、样本量、私评划分、预算及授权。首轮 Pilot 用于检验执行链；其两题结果不足以外推模型能力或证明文献空白。

旧路线的假设、T01–T09 状态、接口和当时的里程碑完整保存在[历史计划 v1.1](PLAN-v1.1-history.md)。
