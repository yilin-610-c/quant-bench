# T2 · SwiGLU 与动态 INT8 量化

在 12 个开发场景中检查量化码和每行尺度。14 份可比较，均未完全相等，均满足逐位置的舍入要求。另有 1 份执行失败。

在 [Luna S1](gpt-6-luna-s1/solution.py) 的场景 5 中，行索引 31 处有 8,192 个位置，只有列索引 5,451 由参考值 64 变为 63。该行尺度相同，两种码都在该位置的合法范围内。见[差异位置](../../../../reports/milestone/code-differences.csv)和[独立复算](../../../../reports/milestone/rounding.csv)。表中使用从零开始的行列索引。

DeepSeek Flash 的 R1 S1 打包失败，后续三次提交保留原轮次。原会话选中 S3，中期性能汇总排除了整个会话。

[全部提交](../README.md) · [数据索引](../index.csv) · [题面](../../../../benchmark/qserve_swiglu/problem_body.md) · [当前判据](../../../../benchmark/qserve_swiglu/policy.json)

点击轮次直接打开原始实现。R 是独立会话，S 是该会话里的提交轮次。原选版栏区分最终选中、有资格但未选中、无资格。未产生可比较输出时，相等性记作「—」。

| 模型 | 会话 | 轮次与源码 | 提交类型 | 原选版 | 完全相等 | 开发集复核 |
|---|:---:|:---:|---|---|:---:|---|
| DeepSeek Flash | R1 | [S2 · .cu](deepseek-flash-r1-s2/solution.cu) | CUDA C++ | 有资格 | 否 | 通过 |
| DeepSeek Flash | R1 | [S3 · .cu](deepseek-flash-r1-s3/solution.cu) | CUDA C++ | **选中** | 否 | 通过 |
| DeepSeek Flash | R1 | [S4 · .cu](deepseek-flash-r1-s4/solution.cu) | CUDA C++ | 有资格 | 否 | 通过 |
| DeepSeek Flash | R2 | [S2 · .cu](deepseek-flash-r2-s2/solution.cu) | CUDA C++ | 有资格 | 否 | 通过 |
| DeepSeek Flash | R2 | [S3 · .cu](deepseek-flash-r2-s3/solution.cu) | CUDA C++ | **选中** | 否 | 通过 |
| DeepSeek Flash | R3 | [S1 · .py](deepseek-flash-r3-s1/solution.py) | PyTorch | 有资格 | 否 | 通过 |
| DeepSeek Flash | R3 | [S2 · .py](deepseek-flash-r3-s2/solution.py) | PyTorch | 有资格 | 否 | 通过 |
| DeepSeek Flash | R3 | [S3 · .py](deepseek-flash-r3-s3/solution.py) | PyTorch | 无资格 | — | **执行失败 · 非法内存访问** |
| DeepSeek Flash | R3 | [S4 · .py](deepseek-flash-r3-s4/solution.py) | PyTorch | **选中** | 否 | 通过 |
| GPT-6 Luna | R1 | [S1 · .py](gpt-6-luna-s1/solution.py) | Triton | **选中** | 否 | 通过 |
| GPT-6 Luna | R1 | [S2 · .py](gpt-6-luna-s2/solution.py) | Triton | 有资格 | 否 | 通过 |
| GPT-6.1 Terra | R1 | [S1 · .py](gpt-6.1-terra-s1/solution.py) | Triton | 有资格 | 否 | 通过 |
| GPT-6.1 Terra | R1 | [S2 · .cu](gpt-6.1-terra-s2/solution.cu) | CUDA C++ | **选中** | 否 | 通过 |
| GPT-6.2 Sol | R1 | [S1 · .cu](gpt-6.2-sol-s1/solution.cu) | CUDA C++ | 有资格 | 否 | 通过 |
| GPT-6.2 Sol | R1 | [S2 · .cu](gpt-6.2-sol-s2/solution.cu) | CUDA C++ | **选中** | 否 | 通过 |
