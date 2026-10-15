# H100 baseline：最小实施顺序与下一次实验

本页保留仓库整理阶段的方案与当时状态。**后续 Milestone 3 已实现两种 staged INT8 策略并完成 H100 correctness**，最新事实与限制见 [验证报告](milestone3_int8_validation.md)。下文“尚未执行”等表述描述该方案形成时的状态；compressed-W4 kernel 与正式性能比较仍未实施。数学 contract、2-ULP gate 和 OPEN runtime decisions 不变。

后续 [Milestone 4](milestone4_measurement_validation.md) 已完成仪器验证及部分计量，但在环境初始化超时后停止，资源状态尚未闭环。该轮诊断数据不构成可信完整 baseline 比较；下一步先补齐验证，不直接推进 fused kernel。

## 分阶段 INT8，优先实现

prepare 只做固定 packed W4 的合法转换/metadata 准备。run 内以足够宽的整数类型计算 `r=b(q-z)`，再写入 INT8 workspace；不能将 `b*q` 的 byte overflow 当成语义。C2 同次 run 内执行当前 X 的 A8 quantization，C1 直接消费外供 A/sA。随后 INT8 GEMM 得到 INT32 D，再执行 row/channel outer scaling 与 FP32 输出。

先尝试现有 `torch._int_mm`，它属于需固定版本的内部入口，不承诺稳定 API。现有环境已找到该算子的 ATen header，但没有执行过该路径。[v2.11.0 实现](https://github.com/pytorch/pytorch/blob/v2.11.0/aten/src/ATen/native/cuda/Blas.cpp#L805-L842) 要求内部 M>16、K 为正且整除 8、N 为正且整除 8，结果 contiguous INT32。N/T 组合与布局仍须实际验证，不假定只满足 shape 就能成功。

small-M 可内部 pad 到至少 32 行，N pad 到 8 的倍数，补零后裁剪；K 的 contract 倍数已满足该实现的 K 条件。这是实现限制，不能限制外部合法 M/N；activation padding、reconstruction、转换、输出裁剪计入 run，W-only reorder 可在 prepare，全部成本和 workspace 单独报告。尤其 M=1 的 padding 效率差，结果不得直接解释为最优 decode 性能。

粗界 `abs(D)<=16256*K`。单个 INT32 accumulation 的充分条件为 `16256*K <= 2^31-1`；对整除 128 的 K，该充分界允许到 132096。超出界限应声明该 backend 不支持，或另行实现并验证分块整数累加，不得 wrap 或把合法 task 输入重标为非法。dtype、layout、shape unsupported 与数值失败应分开记录。

先用 INT32→FP64 outer scaling→FP32 epilogue作为简单候选，保留 exact oracle 和 2-ULP gate；不将 FP64 epilogue 视作 S5 的普遍 exact 实现。后续优化 FP32 epilogue 要重新验证，特别是大整数 D 和抵消情形。

## Compressed-W4 consumer，第二步

prepare 可做固定 W4 repack；run 在 tile 内解包、按 logical K-group 读取 b/z、在 registers/shared memory 重建，并进入 INT8 dot/INT32 accumulation。避免写入完整 W8 workspace，但增加在线整数运算、metadata 访问、寄存器/shared memory 压力和流水调度复杂度。具体 MMA/tile/warp 布局不是 contract；先正确，再考虑 pipeline/fusion。

| 路线 | Setup | Persistent storage | Runtime / temporary storage | 硬件含义 |
|---|---|---|---|---|
| 在线 staged W8 | 固定 W4 可重排 | packed W4/metadata 及私有布局 | 每调用重建约 NK bytes W8；INT32 D 和 activation/padding workspace | 便于复用库 GEMM，但多一次完整 W8 写读和 launch |
| compressed consumer | W4 repack | 压缩布局与 metadata，具体额外量实测 | tile 重建；不要求完整 W8 buffer | 减少 weight 流量，增加解包与资源压力；Tensor Core 利用率待测 |
| prepare 展开 W8 control | setup 中完成重建 | 至少约 NK bytes W8；是否还保留 canonical W 需分别计数 | run 可直接 GEMM | 用于 decomposition；不代表在线压缩消费 |

`NK/2 + 2N(K/128) + 4N` 是 canonical W4 ABI bytes；不是任何路线的总内存上限。INT32 D 约 4MN bytes，padding 后以实际尺寸记账。setup amortization 使用显式 R-lifecycle 报告，R、memory cap、cache、最终 workload 集合和 score 继续 OPEN，不让 setup 或完整展开成本无声消失。

## 下一次建议 scope，尚未执行

一张合法分配 H100，串行、最多 15 分钟，不计量/不调优：

1. 记录实际包导入来源和 allocation；选择或更换环境必须明确确认，不能自动安装依赖。
2. 原三个 smoke cases 验证迁移后 runner。
3. 对留存 row-2 fixture 比较 scalar/tensor division 的 scale bits、codes 与输出；这些仅为独立诊断，不要求 candidate 暴露 intermediate。
4. 对 `(M,N,K)=(1,8,128),(16,8,256),(32,16,256)` 做 `_int_mm` 整数正确性探针，记录实际 padding/layout；这些是临时 diagnostic shapes，不是正式 workload。

`tools/h100_readiness_probe.py` 默认不运行 GPU。未来明确批准后，由调用者提供 allocated UUID、allocation note、output，并由外层设置时间上限；脚本不发现空闲卡、不 SSH、不轮询、不安装、不 fallback，不执行性能 baseline。其探针自身并不实现完整 C1/C2 staged flow。

该轮成功后才实现在线 staged candidate，验证同一 contract，再另行安排计量接口 smoke。profile、R、资源口径确定之前，不报告 speedup 或硬件利用率结论；FP64 Torch 仍只作 correctness integration control。energy 和 agent orchestration 留给后续独立工作。
