# Task 1 的原型数值政策

> 历史实验记录。见[实验索引](../../experiments/exploratory/README.md)。原始轨迹和运行日志留在本地，文中的版本与当轮测量对应。

**R2 采用版本化 SOL-style close 做暂定准入。** 在 R1 已公开的原留出集上，四种合法实现的 52 次调用均通过；七个代表性错误实现均被检出，72 次实际改变输出的错误调用中有两次被接受。此结论用于选择原型的初始配置。

|判据|合法实现误拒 / 52|错误调用检出 / 72|错误实现检出 / 7|
|---|---:|---:|---:|
|Exact|9|72|7|
|Uniform 1 ULP|0|70|7|
|R1 4u 舍入区间|0|72|7|
|SOL-style close|0|70|7|
|Cosine、relative L1、RMSE 三项联合|0|72|7|

每个实现与 13 个 fixture 比较。代表性变异包括交换 nibble、误解行主序、错用 K 组、zero 符号颠倒、提前用 FP16 缩放、INT16 累加回绕和漏写一列。七类共 91 次调用，其中 19 次结果不变，从局部检出分母剔除。完全等价的实现不计作失败。候选可以采用等价数值路径。

**判定与局限。** 接口、类型、形状、有限性和双预填另验。sol-close-g128-prototype v1 取 atol=2⁻²⁴、rtol=0.001、matched ratio≥0.9999、最大绝对误差≤0.5。前两项对应 FP16 最小正次正规量和接近一个正常数相邻间距的相对量级；后两项是本轮显式的原型参数。在原留出集中，提前半精度缩放和交换 nibble 各有一个改变输出的样本通过。两类变异分别在另九个样本被拒。不能用全局 matched ratio 代替定向见证。[暂定政策](../../benchmark/qserve_gemm/policy.json) · [SOL 对照源码](https://github.com/NVIDIA/SOL-ExecBench/blob/a9fa0804c793d438e70850c33fe34426e66d53dd/src/sol_execbench/core/bench/correctness.py#L91)

聚合策略按整块输出计算 cosine、∑|误差|/max(∑|真值|,10⁻¹²) 和 RMSE。阈值取开发与校准数据中合法候选的实测包络，然后一次应用到原留出集；统计用 FP64。双零向量的 cosine 记 1，一边为零记 0。大矩阵中的稀疏错误可被聚合稀释；本轮七类检出不构成普遍保证。4u 保留为使用精确点积和舍入前尺度的 Task 1 专用离线对照。[KernelBench-X 指标实现](https://github.com/BonnieW05/KernelBenchX/blob/fd4192293bf9a8c645327a9d46aa1e807f1f9cf2/utils/correction_utils.py)

R1 的 .pt 保存了输入及真值，scores.json 保存了摘要。仅用 CPU 重放缺少的变异输出，逐项核对原 R1 的差异计数与 4u 判定。R1 的三个数据分割均作为公开研究数据，未用于新的隐藏榜单。复现命令为 `python validation/qserve/compare_policies.py "$R1_ARTIFACTS" artifacts/policies`。[分割、参数与逐类结果](policy_summary.json) · 原始逐例指标（本地归档 `policy_metrics.json.gz`）
