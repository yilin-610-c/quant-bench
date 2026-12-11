# R4 研究阅读指南

GitHub 阅读分支为 `research/r4-reading`，研究源提交为 `e107994df8124ff96b7fcaa34822dff189a7e8e5`。题包审阅版本为 `d377eb2`，Pilot 运行版本为 `a9f1970`。引用时固定阅读提交 SHA。文档维护分支从阅读分支尖端建立，以同一提交快进发布，稳定研究提交保留原貌。

## 新任务调研

先对照 QServe 论文与真实源码，评估 KV4 Attention、KV4 Quantization/Cache Update、Progressive Group Quantization Producer 和 SmoothAttention 相关计算，同时考察其他论文的互补任务。Task 3 的论文来源和计算边界均待调研确定。先读[当前研究计划](docs/PLAN.md)和[新增任务的最小交付](benchmark/adding-a-task.md)，用一篇候选论文及其固定软件实现回答：输入的量化表示从哪里来？选哪一段真实计算？哪些输入在模型中可出现？能否建立独立真值和基线？再用[完整 workload 调研](docs/research/workload/sol_custom_input_and_qserve_workload_report.md)和[采纳清单](docs/research/workload/integration.md)区分已有实证和建议。早期[文献比较](docs/research/survey_2026-11/SYNTHESIS.md)可用作检索线索，引用结论前复核原论文和版本。

## 架构、任务构建与评测

1. 对照两道公开题包与 Task Definition。[GEMM 题面](examples/quantbench/gemm/problem.md) · [Definition](benchmark/qserve_gemm/definition.json) · [Reference](examples/quantbench/gemm/reference.py)；[SiLU 题面](examples/quantbench/swiglu/problem.md) · [Definition](benchmark/qserve_swiglu/definition.json) · [Reference](examples/quantbench/swiglu/reference.py)。
2. 跟随一条 workload，从[任务目录解析](src/qkbench/bench/catalog.py)、[输入与 Oracle](src/qkbench/bench/inputs.py)、[题包 Builder](src/qkbench/bench/builder.py)到[Solution 装载](src/qkbench/bench/solution.py)、[Evaluator](src/qkbench/bench/evaluate.py)和[Checker](src/qkbench/bench/checker.py)。动手步骤见[运行说明](benchmark/README.md)。
3. 对照[R4 协议](reports/quantbench/r4/protocol.md)、[实际反馈](reports/quantbench/r4/gemm/feedback.txt)和[两轮提交轨迹](reports/quantbench/r4/trajectory.md)，区分模型收到的信息、公开集选优和私有验证。

## 中期 Report、Presentation 与 Literature Review

用[当前计划](docs/PLAN.md)限定研究问题与未完成目标；用[R1 验证决定](docs/validation/qserve_pre_freeze_decision.md)、[R2 架构实现](reports/quantbench/r2.md)、[R3 子图实验](reports/quantbench/r3/results.md)解释如何从真实实现建立可测任务。报告数字引用[R4 结果](reports/quantbench/r4/results.md)和[分形状计时表](reports/quantbench/r4/timing.csv)。展示速度比时注明冷/热缓存、官方基线与实测域。综述可从[早期 benchmark 比较](docs/research/survey_2026-11/A_benchmarks.md)和[固定源码与条款](benchmark/README.md)追到一手资料。

## 如何处理不同口径

| 文档身份 | 使用方式 |
|---|---|
| 当前有效规范 | 题目要求以对应版本的 Definition、公开题面、Reference、workload 与 policy 为准。实际执行行为查同版本代码，历史成绩查当次协议与记录。若实现与规格不符，记录差异交研究者确认。 |
| 当前暂定政策 | 两题各用自己的[数值策略](benchmark/qserve_gemm/policy.json)和[逐输出策略](benchmark/qserve_swiglu/policy.json)；R4 选择和反馈协议仅适用于该轮。 |
| 历史研究记录 | DECISIONS、LOG、R1–R4 报告与 research 中的审计/调查保留各自版本。研究建议是否落地查实现与采纳清单。 |
| 已被替代的设计 | contracts、docs/design、docs/harness.md、docs/agent.md 及 docs/tasks 记录早期 C1/C2、FP8 的接口、Checker、SOL 估算和 Pilot。旧 prepare/run/release 生命周期、C2 的 2-ULP 和 FP8 的带宽估算只在各自原型内解释。R4 使用单入口 run；各题按自己的 policy 验收，以相对官方基线的速度比报告性能。 |
| 尚未完成 | Task 3 的选题与接入、正式硬件 SOL Score 和更大规模的 Agent 实验见[当前计划](docs/PLAN.md)。旧计划未完成的条目不会自动进入当前待办。 |

**远端资料边界。** 阅读版包含公开样本、权重清单和哈希、参考代码、候选源码、开发反馈与汇总成绩。真实 checkpoint 切片和三个 runtime safetensors、R4 私评逐项记录及私评 Worker 后端日志、操作者的实际私有种子和原始运行目录需在本地研究归档查阅。主检出保留的四份早期 architecture 草稿及仓库外 C2 产物清单也只在本地。GitHub 阅读版可用于学习和合成输入 CPU 验证，复跑真实投影需另备权重。
