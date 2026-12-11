# SOL-inspired Quantization Kernel Benchmark

本项目从量化论文与真实软件实现中提取计算任务，评测 Agent 生成的 GPU 实现在指定 workload 上的正确性、延迟与资源使用。首批两题来自 QServe：消费真实 packed 权重的 W4A8 G128 无 bias GEMM，以及输出 INT8 codes 和 FP16 scales 的 SiLU + Mul + Dynamic A8 子图。两题已在 H100 上运行官方基线并完成小规模 Agent Pilot。[实验结果](reports/quantbench/r4/results.md)

**从这里开始**：[研究阅读指南](R4-reading.md) 按论文调研、架构学习和中期汇报提供三条路线。[当前计划](docs/PLAN.md) 说明下一阶段如何评估 QServe 尚未覆盖的核心计算及其他论文中的互补任务；Task 3 的来源与边界由调研决定。C1/C2 与 FP8 为早期原型，其接口、评分和实验结果按原版本保存。

## 在 CPU 上生成并运行公开样本

在已有项目 bench 依赖的环境中，从仓库根目录执行：

```bash
export PYTHONPATH="$PWD/src"
out=$(mktemp -d)
python -m qkbench.bench build-problem --task benchmark/qserve_gemm --out "$out/problem"
python "$out/problem/example.py"
```

任务定义和输入清单位于 [benchmark](benchmark/)，导出的 Agent 题包位于 [examples/quantbench](examples/quantbench/)，执行与评测代码位于 [src/qkbench/bench](src/qkbench/bench/)。完整 CPU 评测、真实权重准备与 H100 测量命令见[运行说明](benchmark/README.md)。
