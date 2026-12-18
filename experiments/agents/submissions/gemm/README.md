# T1 · W4A8 GEMM

在 16 个开发场景中检查投影输出。14 份可比较，12 份通过复核。另有 1 份编译失败。

对照 DeepSeek Flash 的两次独立会话。[R1 S4](deepseek-flash-r1-s4/solution.py) 解包时排错了权重顺序，[R2 S2](deepseek-flash-r2-s2/solution.cu#L68) 给已有偏移的数值再加了 128。两份都被拦下。报告中的[五种检查方法对照](../../../../reports/quantbench/checkers.md)另外使用了受控错误。

[全部提交](../README.md) · [数据索引](../index.csv) · [题面](../../../../benchmark/qserve_gemm/problem_body.md) · [当前判据](../../../../benchmark/qserve_gemm/policy.json)

点击轮次直接打开原始实现。R 是独立会话，S 是该会话里的提交轮次。原选版栏区分最终选中、有资格但未选中、无资格。未产生可比较输出时，相等性记作「—」。

| 模型 | 会话 | 轮次与源码 | 提交类型 | 原选版 | 完全相等 | 开发集复核 |
|---|:---:|:---:|---|---|:---:|---|
| DeepSeek Flash | R1 | [S1 · .py](deepseek-flash-r1-s1/solution.py) | Triton | 有资格 | 是 | 通过 |
| DeepSeek Flash | R1 | [S3 · .py](deepseek-flash-r1-s3/solution.py) | Triton | **选中** | 是 | 通过 |
| DeepSeek Flash | R1 | [S4 · .py](deepseek-flash-r1-s4/solution.py) | Triton | 无资格 | 否 | **拒绝 · 权重顺序有误** |
| DeepSeek Flash | R2 | [S1 · .cu](deepseek-flash-r2-s1/solution.cu) | CUDA C++ | 有资格 | 是 | 通过 |
| DeepSeek Flash | R2 | [S2 · .cu](deepseek-flash-r2-s2/solution.cu) | CUDA C++ | 无资格 | 否 | **拒绝 · 重复加 128** |
| DeepSeek Flash | R2 | [S3 · .cu](deepseek-flash-r2-s3/solution.cu) | CUDA C++ | 有资格 | 是 | 通过 |
| DeepSeek Flash | R2 | [S4 · .cu](deepseek-flash-r2-s4/solution.cu) | CUDA C++ | **选中** | 是 | 通过 |
| DeepSeek Flash | R3 | [S1 · .py](deepseek-flash-r3-s1/solution.py) | Triton | **选中** | 是 | 通过 |
| DeepSeek Flash | R3 | [S4 · .py](deepseek-flash-r3-s4/solution.py) | Triton | 有资格 | 是 | 通过 |
| GPT-6 Luna | R1 | [S1 · .py](gpt-6-luna-s1/solution.py) | Triton | **选中** | 是 | 通过 |
| GPT-6 Luna | R1 | [S2 · .py](gpt-6-luna-s2/solution.py) | Triton | 有资格 | 是 | 通过 |
| GPT-6.1 Terra | R1 | [S1 · .py](gpt-6.1-terra-s1/solution.py) | Triton | 有资格 | 是 | 通过 |
| GPT-6.1 Terra | R1 | [S2 · .py](gpt-6.1-terra-s2/solution.py) | Triton | **选中** | 是 | 通过 |
| GPT-6.2 Sol | R1 | [S1 · .cu](gpt-6.2-sol-s1/solution.cu) | CUDA C++ | **选中** | 是 | 通过 |
| GPT-6.2 Sol | R1 | [S2 · .cu](gpt-6.2-sol-s2/solution.cu) | CUDA C++ | 无资格 | — | **编译失败** |
