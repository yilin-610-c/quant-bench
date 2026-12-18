# qserve_swiglu_dynamic_a8

## Task Objective

对 QServe MLP 的 gate 和 up 投影输出计算 SiLU、逐元素乘法及逐行动态 A8 量化，输出量化码和行尺度。

输入和两次 FP16 舍入后的中间结果均须有限。每行的绝对最大值及其 FP16 行尺度均须有限且非零。

## Input / Output Specification

| 维度 | 定义与合法范围 |
|---|---|
| `M` | 行数，M ≥ 1 |
| `I` | gate 或 up 分量的宽度，I ≥ 1 |
| `TwoI = 2 * I` | 输入行宽 |

| 方向 | 张量 | dtype | shape | 说明 |
|---|---|---|---|---|
| 输入 | `X` | float16 | M × TwoI | 每行前 I 列为 gate，后 I 列为 up。 |
| 输出 | `codes` | int8 | M × I | 逐元素有符号量化码。 |
| 输出 | `scales` | float16 | M | 每行一个解码尺度。 |

张量均在同一设备上，按标准行主序连续存储，基址按 16 字节对齐。输入只读。

## Computational Semantics

令 `g = X[m,i]`，`up = X[m,I+i]`，其中 `0 ≤ m < M`，`0 ≤ i < I`。

1. 计算 `h = FP16(g / (1 + exp(−g)))`，再计算 `v[m,i] = FP16(h × up)`。两处 FP16 分别表示一次舍入。
2. 对每行计算 `a[m] = max_i abs(v[m,i])`，输出 `scales[m] = FP16(a[m] / 127)`。
3. 令 `d = FP32(127 / a[m])`，将 `FP32(v[m,i] × d)` 舍入至最近整数，正中间取偶数。将结果限制在 `[−128,127]` 后写入 `codes[m,i]`。

## Workloads

公开正确性 workload 的 `(M,I)` 为 `(2,16)`、`(3,64)` 和 `(7,14336)`。公开性能 workload 使用 Llama-2-7B 的 `I=11008` 和 Llama-3-8B 的 `I=14336`，各取 `M ∈ {1,32,256}`。输入均为合成 FP16 激活，逐项分布见 `workload.jsonl`。

## Evaluation

`rounding.py` 的 `output_bounds(X)` 为本次输入生成两组闭区间。每个 `codes[m,i]` 必须落在对应的整数区间内，每个 `scales[m]` 必须为有限正 FP16 值，且落在对应的行尺度区间内。两项须全部通过。另记录每项与参考值精确不同的元素个数。政策版本见 `policy.json`。

性能在 H100 的默认 CUDA 流上测量。调用开始时输入已就绪，返回后该流上的消费者须能读取全部输出。仅对通过正确性检查的 workload 计时。CUDA events 覆盖整次 `run`，包括调用内的数据转换、分配和全部设备计算。编译、输入装载、调用方输出分配及缓存驱逐在计时区间外。

冷 L2 与热缓存分别预热 10 次、采样 100 次，报告 p10、中位数、p90。相同条件下的加速比为官方基线中位延迟除以提交的中位延迟。

## Submission Requirements

提交完整源码，导出单入口 `run(X, codes, scales)`。按上表顺序写全调用方提供的输出。如果声明 `destination_passing_style=false`，入口只接收输入，并按表中顺序返回输出。仅可跨调用复用编译产物和形状计划。

提交须独立实现计算，运行时不得调用公开 Reference 或评测程序。目标为 `LOCAL`，支持 PyTorch、Triton 或采用 Torch binding 的 CUDA C++。清单入口格式为 `文件名::run`。包内 `solution.py` 提供签名，`reference.py` 供阅读和核对样例。运行 `python example.py` 可在 CPU 上读取 `sample.safetensors`（M=2, I=16）并查看参考输出形状。
