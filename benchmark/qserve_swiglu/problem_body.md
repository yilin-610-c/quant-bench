## Computational Semantics

令 `g = X[m,i]`，`up = X[m,I+i]`，其中 `0 ≤ m < M`，`0 ≤ i < I`。

1. 计算 `h = FP16(g / (1 + exp(−g)))`，再计算 `v[m,i] = FP16(h × up)`。两处 FP16 分别表示一次舍入。
2. 对每行计算 `a[m] = max_i abs(v[m,i])`，输出 `scales[m] = FP16(a[m] / 127)`。
3. 令 `d = FP32(127 / a[m])`，将 `FP32(v[m,i] × d)` 舍入至最近整数，正中间取偶数。将结果限制在 `[−128,127]` 后写入 `codes[m,i]`。

## Workloads

公开正确性 workload 的 `(M,I)` 为 `(2,16)`、`(3,64)` 和 `(7,14336)`。公开性能 workload 使用 Llama-2-7B 的 `I=11008` 和 Llama-3-8B 的 `I=14336`，各取 `M ∈ {1,32,256}`。输入均为合成 FP16 激活，逐项分布见 `workload.jsonl`。

## Evaluation

`rounding.py` 的 `output_bounds(X)` 为本次输入生成两组闭区间。每个 `codes[m,i]` 必须落在对应的整数区间内，每个 `scales[m]` 必须为有限正 FP16 值，且落在对应的行尺度区间内。两项须全部通过。另记录每项与参考值精确不同的元素个数。政策版本见 `policy.json`。
