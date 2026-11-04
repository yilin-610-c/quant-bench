# 量化 Kernel 诊断 Benchmark

给定量化算法的数值规格，评估 kernel agent 能否生成正确且高效的 GPU kernel。
通过分组、打包、动态激活量化和边界用例定位失败原因。
当前为本科 capstone 原型，已有 C1/C2、baseline、通用评测器和[参考 agent](docs/agent.md)；方向见[项目计划](docs/PLAN.md)。

- `src/qkbench/tasks/`：题面、合同入口、reference、独立 oracle 和用例。
- `src/qkbench/baselines/`：Torch FP64、INT8 online/expanded、Triton W4。
- `src/qkbench/harness/`：子进程执行、父进程判定、计时及反馈。
- `tests/`：核心数学与评测测试；`reports/archive/`：历史实验。
- `results/`：研究者的完整结果及答案缓存，不提交到 Git；只把 `feedback.txt` 交给 agent。

使用已有 Python 环境（见[依赖说明](docs/dependencies.md)），在仓库根目录运行：

```bash
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
python -m pytest -q
python -m qkbench.harness.evaluate --include-baselines --task c2 --solution src/qkbench/baselines/c1c2/torch_fp64.py --device cpu --split dev --no-timing
python -m qkbench.harness.evaluate --include-baselines --task c2 --solution src/qkbench/baselines/c1c2/triton_w4.py --split dev
```

本机仅开发和正确性测试，性能评测使用 [H100](docs/hpc.md)。GPU 默认完整评测两个 workload，每次采样前清 L2；详细接口和反馈见[使用说明](docs/harness.md)。
旧代码保存在 tag [`archive/pre-cleanup`](https://github.com/yilin-610-c/quant-bench/tree/archive/pre-cleanup)，原 `c1c2_prototype` 入口已由 `qkbench.harness.evaluate` 替代。
