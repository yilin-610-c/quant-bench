# R4 稳定版阅读索引

研究源提交为 `e107994df8124ff96b7fcaa34822dff189a7e8e5`。本分支基于远端 main 发布快照。R4 私评逐项结果和私评 Worker 后端日志由研究者本地保管。

- [架构总览](benchmark/README.md) 与 [新任务接入](benchmark/adding-a-task.md)
- [论文与 workload 调研](docs/research/workload/sol_custom_input_and_qserve_workload_report.md)
- GEMM 的 [Definition](benchmark/qserve_gemm/definition.json) 与 [Reference](examples/quantbench/gemm/reference.py)
- SwiGLU 的 [Definition](benchmark/qserve_swiglu/definition.json) 与 [Reference](examples/quantbench/swiglu/reference.py)
- [Builder](src/qkbench/bench/builder.py)、[评测执行链](src/qkbench/bench/evaluate.py) 与 [Checker](src/qkbench/bench/checker.py)
- [R4 协议](reports/quantbench/r4/protocol.md)、[实验结果](reports/quantbench/r4/results.md) 与 [Agent 两轮提交轨迹](reports/quantbench/r4/trajectory.md)
