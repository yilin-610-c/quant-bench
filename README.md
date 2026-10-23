# 量化 Kernel 诊断 Benchmark

给定量化算法的数值规格，评估 kernel agent 能否生成正确且高效的 GPU kernel。
通过有针对性的测试，分析它在分组、打包和动态激活量化等特征上的失败。
当前是本科 capstone 研究原型，已有 C1/C2 合同、独立 oracle（用于核对答案的独立实现）和参考候选。

目录：

- `contracts/`：C1/C2 数学合同。
- `src/c1c2_prototype/`：reference、oracle、用例、候选和评测代码。
- `tests/`、`configs/`：核心测试及评测配置。
- `docs/`：计划、任务书、背景知识和工作记录。
- `reports/archive/`：历史实验结果；`pilot/`：待 T02 迁移的公开题面与接口。
- `artifacts/`：本地运行结果，不提交到 Git。

在仓库根目录使用已有 Python 3.10–3.12 环境（需 NumPy、pytest、PyTorch，见[依赖说明](docs/dependencies.md)）：

```bash
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
python -m pytest -q
python -m c1c2_prototype --device cpu --suite diagnostic
python tools/check_repository.py
```

CPU diagnostic 预期产生 122 条记录：116 条通过、6 条故意注入错误的候选被拒绝；结果写入 `artifacts/`。
Triton W4 候选需要 CUDA，现有实现要求 Triton 3.6.x；CPU 测试不需要 Triton。

当前处于 P0 收敛阶段，后续工作以 [项目计划](docs/PLAN.md) 和 [任务书](docs/tasks/T01_repo_slimming.md) 为准。
旧代码和历史基础设施保存在 Git tag [`archive/pre-cleanup`](https://github.com/yilin-610-c/quant-bench/tree/archive/pre-cleanup)。
