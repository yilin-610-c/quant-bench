# T3 · KV4 单步解码

在 10 个开发场景中同时检查当前注意力输出、缓存写回与读回。14 份可比较，13 份通过复核。另有 2 份编译失败、2 份执行失败。

先看 DeepSeek Flash 的第一场会话。[S2](deepseek-flash-r1-s2/solution.cu#L214-L215) 把 32 个线程算出的同一分母相加，导致分母项被重复累计 32 次，缓存正确，当前输出错误。[S3](deepseek-flash-r1-s3/solution.cu#L148-L155) 只写入一份分母，通过复核。原会话最终选中 S4。

这里的原资格只表示可以参加当时的诊断计时。[逐次检查结果](../../../../reports/milestone/kv4-checks.csv)和[现行验收规则](../../../../reports/kv4-joint.md)另列。

[全部提交](../README.md) · [数据索引](../index.csv) · [题面](../../../../benchmark/qserve_kv4/problem_body.md) · [当前判据](../../../../benchmark/qserve_kv4/policy.json)

点击轮次直接打开原始实现。R 是独立会话，S 是该会话里的提交轮次。原选版栏区分最终选中、有资格但未选中、无资格。未产生可比较输出时，相等性记作「—」。

| 模型 | 会话 | 轮次与源码 | 提交类型 | 原选版 | 完全相等 | 开发集复核 |
|---|:---:|:---:|---|---|:---:|---|
| DeepSeek Flash | R1 | [S1 · .cu](deepseek-flash-r1-s1/solution.cu) | CUDA C++ | 有资格 | 是 | 通过 |
| DeepSeek Flash | R1 | [S2 · .cu](deepseek-flash-r1-s2/solution.cu) | CUDA C++ | 有资格 | 否 | **拒绝 · 分母累加 32 次** |
| DeepSeek Flash | R1 | [S3 · .cu](deepseek-flash-r1-s3/solution.cu) | CUDA C++ | 有资格 | 是 | 通过 |
| DeepSeek Flash | R1 | [S4 · .cu](deepseek-flash-r1-s4/solution.cu) | CUDA C++ | **选中** | 否 | 通过 |
| DeepSeek Flash | R2 | [S1 · .cu](deepseek-flash-r2-s1/solution.cu) | CUDA C++ | 有资格 | 是 | 通过 |
| DeepSeek Flash | R2 | [S2 · .cu](deepseek-flash-r2-s2/solution.cu) | CUDA C++ | 有资格 | 否 | 通过 |
| DeepSeek Flash | R2 | [S3 · .cu](deepseek-flash-r2-s3/solution.cu) | CUDA C++ | 有资格 | 否 | 通过 |
| DeepSeek Flash | R2 | [S4 · .cu](deepseek-flash-r2-s4/solution.cu) | CUDA C++ | **选中** | 否 | 通过 |
| DeepSeek Flash | R3 | [S1 · .py](deepseek-flash-r3-s1/solution.py) | PyTorch | 有资格 | 是 | 通过 |
| DeepSeek Flash | R3 | [S2 · .py](deepseek-flash-r3-s2/solution.py) | PyTorch | 无资格 | — | **编译失败** |
| DeepSeek Flash | R3 | [S3 · .py](deepseek-flash-r3-s3/solution.py) | PyTorch | 有资格 | 是 | 通过 |
| DeepSeek Flash | R3 | [S4 · .py](deepseek-flash-r3-s4/solution.py) | PyTorch | **选中** | 否 | 通过 |
| GPT-6 Luna | R1 | [S1 · .py](gpt-6-luna-s1/solution.py) | Triton | 无资格 | — | **执行失败 · 缺少 `tl.round`** |
| GPT-6 Luna | R1 | [S2 · .py](gpt-6-luna-s2/solution.py) | Triton | 无资格 | — | **执行失败 · 缺少 `tl.round`** |
| GPT-6.1 Terra | R1 | [S1 · .py](gpt-6.1-terra-s1/solution.py) | Triton | 有资格 | 否 | 通过 |
| GPT-6.1 Terra | R1 | [S2 · .py](gpt-6.1-terra-s2/solution.py) | Triton | **选中** | 否 | 通过 |
| GPT-6.2 Sol | R1 | [S1 · .cu](gpt-6.2-sol-s1/solution.cu) | CUDA C++ | 无资格 | — | **编译失败** |
| GPT-6.2 Sol | R1 | [S2 · .py](gpt-6.2-sol-s2/solution.py) | Triton | **选中** | 是 | 通过 |
