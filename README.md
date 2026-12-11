# 量化 Kernel 诊断 Benchmark

给定量化算法的数值规格，评估 kernel agent 能否生成正确且高效的 GPU kernel。
通过分组、打包、动态激活量化和边界用例观察实现在哪些输入条件下失败。
当前为本科 capstone 原型，已有 C1/C2 压缩 W4 计算题、FP8 激活量化题、各题基线、通用评测器和参考 agent。详见[项目计划](docs/PLAN.md)和 [agent 协议](docs/agent.md)。

- 新任务使用 [QuantBench 单入口与复现说明](benchmark/README.md)，已在 H100 验证 [GEMM](examples/quantbench/gemm/problem.md) 与 [SiLU + Mul + A8](examples/quantbench/swiglu/problem.md)。[R3 实测报告](reports/quantbench/r3/results.md)
- `src/qkbench/tasks/`：题面、合同入口、reference、独立 oracle 和用例。
- `src/qkbench/baselines/`：C1/C2 的 Torch、INT8 和 Triton W4 基线，以及 FP8 的 NumPy 和 Triton 基线。
- `src/qkbench/harness/`：子进程执行、父进程判定、计时及反馈。
- `tests/` 收录核心数学和评测测试。[`reports/`](reports/) 收录实验报告，`reports/archive/` 保留早期原型结果。
- `results/`：研究者的完整结果及答案缓存，不提交到 Git；只把 `feedback.txt` 交给 agent。

使用已有 Python 环境（见[依赖说明](docs/dependencies.md)），在仓库根目录运行：

```bash
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
python -m pytest -q
python -m qkbench.harness.evaluate --include-baselines --task c2 --solution src/qkbench/baselines/c1c2/torch_fp64.py --device cpu --split dev --no-timing
python -m qkbench.harness.evaluate --include-baselines --task c2 --solution src/qkbench/baselines/c1c2/triton_w4.py --split dev
```

本机用于开发和正确性测试。性能评测在 H100 上按各题的 workload 执行，每次采样前清 L2。详见 [H100 使用说明](docs/hpc.md)和[评测接口](docs/harness.md)。
旧代码保存在 tag [`archive/pre-cleanup`](https://github.com/yilin-610-c/quant-bench/tree/archive/pre-cleanup)，原 `c1c2_prototype` 入口已由 `qkbench.harness.evaluate` 替代。
