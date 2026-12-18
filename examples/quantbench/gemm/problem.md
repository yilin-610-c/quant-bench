# qserve_w4a8_g128_gemm

## Task Objective

计算使用 QServe G128 打包权重的无偏置矩阵乘法，将逐行、逐输出通道缩放后的结果写入 FP16 张量 Y。

每个逻辑输出通道的每个 G128 组有一个 U4 零点 `z` 和一个正 U8 尺度 `s`。组内每个 U4 码 `q` 满足 `q*s ≤ 255` 和 `−128 ≤ (q−z)*s ≤ 127`。两个外尺度均有限且非负，真值输出有限。

## Input / Output Specification

| 维度 | 定义与合法范围 |
|---|---|
| `M` | token 行数，1 ≤ M ≤ 4096 |
| `N` | 输出通道数，64 ≤ N ≤ 32768，N 是 64 的倍数 |
| `K` | 输入通道数，256 ≤ K ≤ 32768，K 是 128 的倍数 |
| `Kbytes = K // 2` | 打包张量的行宽（字节） |
| `Groups = K // 128` | 每个输出通道的组数 |

| 方向 | 张量 | dtype | shape | 说明 |
|---|---|---|---|---|
| 输入 | `A` | int8 | M × K | 每行一个 token 的有符号激活码。 |
| 输入 | `qweight` | int8 | N × Kbytes | 按 32 × 32 重排的权重字节，每字节含两个 U4 码。 |
| 输入 | `s2_zeros` | int8 | Groups × N | 重排的负零点乘组尺度，以低八位存储。 |
| 输入 | `s2_scales` | int8 | Groups × N | 重排的组尺度，按无符号字节读取。 |
| 输入 | `s1_scales` | float16 | N | 每个逻辑输出通道的解码尺度。 |
| 输入 | `ascales` | float16 | M | 每个 token 的解码尺度。 |
| 输出 | `Y` | float16 | M × N | 无偏置，行主序。 |

张量均在同一设备上，按标准行主序连续存储，基址按 16 字节对齐。输入只读。

## Computational Semantics

对逻辑权重 `W8[n,k]`，令 `n = 32b + 16u + 8v + w`，`k = 32c + 16x + 4y + t`。索引均为整数。

| 索引 | 取值 |
|---|---|
| `b, c` | `0 ≤ b < N//32`，`0 ≤ c < K//32` |
| `u, v, x` | 各为 0 或 1 |
| `w, y, t` | `0 ≤ w < 8`，`0 ≤ y < 4`，`0 ≤ t < 4` |

1. 将 `qweight` 的原始字节按行主序解释为 `[N//32, K//32, 8, 4, 2, 2, 4]`。读取 `[b,c,w,y,x,v,t]` 处的字节。`u=0` 时 `q` 为低四位，`u=1` 时为高四位。
2. 两个组参数的物理索引都是 `[k//128, 32b+4w+2u+v]`。`s2_scales` 在此处的字节表示无符号尺度 `s`，`s2_zeros` 的字节表示 `offset = (−z*s) mod 256`。取 `(q*s + offset) mod 256` 并按八位补码解释，得到有符号权重 `W8[n,k]`。
3. 对每个输出位置，令 `D[m,n] = Σ_k A[m,k] × W8[n,k]` 为整数点积。`Y[m,n]` 是 `D[m,n] × ascales[m] × s1_scales[n]` 的 FP16 输出。外尺度按逻辑行和逻辑输出通道索引。公开 Reference 给出求值与舍入语义。

## Workloads

模型形状及真实权重来自 Llama-3-8B QServe G128 第 0 层。三个投影的 `(N,K)` 分别为 `o_proj (4096,4096)`、融合 QKV `(6144,4096)`、`down_proj (4096,14336)`。这些投影的公开正确性 workload 使用 `M ∈ {1,31,32,33,127,128,129}`，公开性能 workload 使用 `M ∈ {1,32,256,1024}`。另有小形状合成权重。激活来自合成整数或逐行量化的合成浮点数据。逐项形状、分布及来源见 `workload.jsonl`。

## Evaluation

对每个 workload，`Y` 的所有元素均须有限。令 `r` 为对应的参考值，至少 99.99% 的元素须满足 `abs(Y−r) ≤ 2⁻²⁴ + 0.001 × abs(r)`，且整个张量的最大绝对误差须 ≤ 0.5。政策见 `policy.json`。

性能在 H100 的默认 CUDA 流上测量。调用开始时输入已就绪，返回后该流上的消费者须能读取全部输出。仅对通过正确性检查的 workload 计时。CUDA events 覆盖整次 `run`，包括调用内的数据转换、分配和全部设备计算。编译、输入装载、调用方输出分配及缓存驱逐在计时区间外。

冷 L2 与热缓存分别预热 10 次、采样 100 次，报告 p10、中位数、p90。相同条件下的加速比为官方基线中位延迟除以提交的中位延迟。

## Submission Requirements

提交完整源码，导出单入口 `run(A, qweight, s2_zeros, s2_scales, s1_scales, ascales, Y)`。按上表顺序写全调用方提供的输出。如果声明 `destination_passing_style=false`，入口只接收输入，并按表中顺序返回输出。仅可跨调用复用编译产物和形状计划。

提交须独立实现计算，运行时不得调用公开 Reference 或评测程序。目标为 `LOCAL`，支持 PyTorch、Triton 或采用 Torch binding 的 CUDA C++。清单入口格式为 `文件名::run`。包内 `solution.py` 提供签名，`reference.py` 供阅读和核对样例。运行 `python example.py` 可在 CPU 上读取 `sample.safetensors`（M=1, N=64, K=256）并查看参考输出形状。
