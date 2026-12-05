# C2 GPU 验证：复现了数值问题，但没有找到需要放宽 2 ULP 的优化

**结论：CPU 的 1024 ULP 现象在 H100 上重现了；它来自可以避免的提前舍入。相同分块、相同 INT8 Tensor Core 点积，保留 INT32 归约即可得到正确结果。此次没有发现稳定、合理且有性能价值，却被 2 ULP 拒绝的实现。建议结束当前这一轮精度校准，保留现行暂定 policy，把下一阶段重点转向扩充 Benchmark 题目。** 这不是永久冻结容差；以后若出现真实优化被拒绝的证据，再重开这一问题。

五个问题的回答：

1. **1024 ULP 是否重现？是。** 开发输入的正确结果 15113 被 FP32 split2 算成 15114；保留验证输入算成 15112，两者均差 1024 ULP。近零残差输入也重现了 1→2、1→0。
2. **FP32 split2 是否有实际性能优势？本轮没有证明。** 未找到相对同分块 INT32 归约的具体优势，因此按条件限制没有为它安排性能测试，不能把“未测”写成“测得更慢”。
3. **是否发现被误拒的有价值实现？没有。** 有合理优化动机的 FP32 epilogue 在 29 组输入上最大 1 ULP；短测中位数略低，但仍满足当前验收。
4. **是否足以修改 precision policy？不足。** 复现不稳定计算不构成放宽理由；当前证据也不证明 2 ULP 对全部合法输入已最优。
5. **继续研究精度还是扩题？推荐扩题。** 保存本轮反例、编译证据和误差分析；不再为这个可避免的 FP32 split2 路径追加优化或模型质量实验。

## 1. 为什么 INT32 是这里现实且足够的选择

C2 的 A8 code 满足 |A|≤127，重建权重满足 |r|≤128。K=4096 时，无论归约顺序如何，任一部分和的绝对值都不超过：

`4096 × 127 × 128 = 66,584,576 < 2,147,483,647`。

所以整数乘法、部分和及最终加法都能在 INT32 中精确完成；验证用的 K=8192 也不溢出。这个判断不推广到合同允许的任意大 K。FP32 同样占 4 字节，但只有 24 位有效二进制精度，超过 2^24 后就不能逐个表示所有整数。

NVIDIA 的整数 MMA 指令使用 S32 累加器；本次实际编译得到 `mma.sync.aligned.m16n8k32...s32.s8.s8.s32`，机器指令为 `IMMA.16832.S8.S8.SAT`。安全上界保证本实验不会触发饱和。[NVIDIA PTX 规范](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#warp-level-matrix-instructions-mma) 支持这种硬件类型判断，实际指令见下文产物。

Split-K 把 K 分段，让多个线程块并行工作，确实能用于提高小 M/N、大 K 问题的并行度；它不要求部分和必须转为浮点。[CUTLASS 的并行归约说明](https://docs.nvidia.com/cutlass/latest/media/docs/cpp/efficient_gemm.html#parallelized-reductions)明确描述了分块计算与后续归约。项目已有 [dot/finish](../../src/qkbench/baselines/c1c2/triton_w4_tuned_kernel.py)（20–51 行）使用 INT32 部分和、INT32 合并，最后才缩放；M=1 则走同文件 64–91 行的融合整数 GEMV，不能把它误称为 Tensor Core 路径。

**工程判断：FP32 split2 有真实的归约结构背景，但本轮的提前转换缺少优化动机。** 两个版本使用同一个 dot kernel、相同 INT32 workspace 和同样的两段划分；转成 FP32 没有缩小 workspace、没有增加 Tensor Core 吞吐，还增加了转换。其他浮点原子归约或更复杂融合可能有不同权衡，本实验没有测试，不能替它们下结论。FP32 epilogue 则直接把最终 FP64 缩放改为 FP32，减少双精度转换/乘法，值得短测。

## 2. GPU 数值证据

先跑开发集的两个抵消与两个随机输入，确认预期现象后，再扩展到全部 29 组已保存输入。每组检查 4 条路径，得到 116 份完整输出；另外核对捕获编译产物时的 baseline 调用与未改动 baseline ABI 一致。没有执行原计划中的 522 次重复。

| 路径 | 29 组中通过 2 ULP | 84 个输出元素的 ULP 分布 | 定位 |
|---|---:|---|---|
| 现有 tuned INT32 baseline | 29 | 84 个 0 ULP | 可信对照 |
| FP32 epilogue | 29 | 76 个 0、8 个 1 ULP | 有合理优化动机的受控变体 |
| 同分块 INT32 split2 | 29 | 84 个 0 ULP | 排除“分块本身导致错误” |
| FP32 split2 | 25 | 80 个 0、2 个 1024、另 2 个巨大 ULP | 数值诊断，不计正式成绩 |

两个 FP32 变体在全部 29 组输入上的输出，都与先前 CPU 模型逐 bit 一致。两种 split2 的 GPU A/scale 与规范值相同；保存的 INT32 部分和还由 CPU 精确整数点积独立复核。正式验收仍只使用输出和外部约束，诊断内部值不成为新的 candidate 接口。

| 抵消输入 | 精确参考 / baseline / INT32 split2 / FP32 epilogue | FP32 split2 | 绝对误差 | 相对误差 |
|---|---:|---:|---:|---:|
| 开发 residual，K=4096 | 15113 | 15114 | 1 | 约 6.62e-5 |
| 验证 residual，K=8192 | 15113 | 15112 | 1 | 约 6.62e-5 |
| 开发 near_zero | 1 | 2 | 1 | 100% |
| 验证 near_zero | 1 | 0 | 1 | 100% |

开发 residual 的正部分和 16790543 先转 FP32 变成 16790544，再减去精确可表示的 16775430，得到 15114。近零例中的“1”是相对于千万量级部分和很小的残差，不是说数值 1 本身接近浮点下溢。跨零时 ULP 会非常大，不能直接把它解释为模型任务损失。

编译器没有消除这些舍入点：

| 证据文件 | 关键指令及含义 |
|---|---|
| [共用 dot 的 SASS](runs/replay/compiled/dot_5f0c6025cc9c.sass)，2303 行 | `IMMA.16832.S8.S8.SAT`，实际整数 Tensor Core 点积 |
| [INT32 finish 的 SASS](runs/replay/compiled/finish_67ea328b2f01.sass)，448 行 | `IADD3` 先合并整数部分和，再做双精度缩放 |
| [FP32 split finish 的 PTX](runs/replay/compiled/finish_split_float_2c034db1acab.ptx)；[SASS](runs/replay/compiled/finish_split_float_2c034db1acab.sass)，464–466 行 | `cvt.rn.f32.s32` / `add.rn.f32`，机器码对应 `I2FP.F32.S32` / `FADD` |
| [FP32 epilogue GEMV 的 SASS](runs/replay/compiled/gemv_c20e11bb5a94.sass)，2398–2400 行 | 整数归约后转换，再用两条 `FMUL` 缩放 |

## 3. 有条件的性能比较

仅测通过前述检查的 baseline 与 FP32 epilogue；FP32 split2 的性能为 **未测（null）**。使用未改动的 [Timer.batch](../../src/qkbench/harness/timing.py)：完整 C2 run、GPU-ready 输入、预分配输出、first-run 单列、5 次 warmup、60 次稳态、200 ms 设备预热、每次计时前清 2×L2、当前流 CUDA events；3 轮轮换顺序，每轮两路径共用 baseline 选定的配置。未修改时钟，也没有为 FP32 变体额外调优。

| Shape，N=K=4096 | baseline：三轮中位数的中位数 [范围] μs | FP32 epilogue：同口径 μs | 时间比 baseline/FP32 |
|---|---:|---:|---:|
| M=1 | 31.552 [31.312, 31.552] | 31.104 [31.056, 31.296] | 1.0144× |
| M=64 | 108.448 [108.320, 108.576] | 108.208 [108.192, 108.368] | 1.0022× |

逐轮配对，M=1 的延迟降低约 0.66%–1.57%，M=64 约 0.074%–0.354%。这些是小幅表观改善，只有 3 轮，尤其 M=64 的差距小于轮内 IQR；不据此宣称稳健、普遍的性能优势。关键事实是：**测得这种改善的路径已通过当前 2 ULP，没有与 correctness 发生冲突。**

每个 shape 复用同一批 66 个固定激活，种子分别为 3301、3364；使用原 `performance.build_answers`。792 份计时调用输出均保存，并通过原协议：每次对 FP64 参考做 4-ULP 筛查，其中 4 次使用完整精确参考做 2-ULP 检查；精确答案的独立 oracle 覆盖仍是原流程的抽样，不冒充逐元素 oracle。输入未修改、当前流捕获与最终输出一致，GPU 状态检查均有效。此为独立研究对照，所有记录的 `score_eligible=false`、`sol_ratio=null`，不进入正式成绩。

环境：NVIDIA H100 80GB HBM3，SM90；驱动 595.58.03，CUDA 12.8，PyTorch 2.8.0+cu128，Triton 3.4.0，Python 3.10.16，NumPy 1.26.4；编译产物为 PTX 8.7、target sm_90a，`enable_fp_fusion=False`。基准源码 `59d4575baabcd6ddc749e3564a31cc29cd86b7df`，变体与依赖 hash 由运行文件自动记录。源码放在新的远端目录，没有覆盖旧 checkout。

## 4. 四个概念不能混用

| 概念 | 在本实验中如何判断 |
|---|---|
| 数学上等价 | 忽略浮点舍入，分段求和与整体求和表达同一个实数公式；不保证实际输出相同 |
| 量化映射相同 | A8 codes、scale、权重重建仍遵循同一规则；FP32 split2 满足这一点 |
| 数值稳定 | 不因计算路径把可避免的舍入误差严重放大；FP32 split2 的抵消反例不支持称它稳定，而通过有限测试也不证明全域稳定 |
| 达到 Benchmark 验收 | 同时满足数值和外部约束；本轮 split2 浮点诊断有 4 组不满足 2 ULP，不能以数学等价为由改判通过 |

据此，**已验证**的是可避免的舍入路径在 GPU 上确实存在；**合理推论**是当前 C2 的 INT32 路径无需承受这种误差；**尚未证实**的是任何真实优化被 2 ULP 不合理排除。将来只有找到保持量化映射、误差可解释且稳定、并有可信性能收益的被拒绝实现，才有充分动机继续做精度预算与模型质量研究。没有必要先放宽规则再寻找理由。

## 5. 资源与可复算产物

两次单卡 GPU 会话合计 **119.84 秒**，包含预检、编译、检查和保存时间，低于 30 分钟上限；结束后设备空闲。没有调用付费 Agent、重跑 Pilot、修改正式 contract/checker/验收/Agent 协议，或覆盖 CPU 与历史结果。所有新文件仅位于本实验目录。

- [GPU 数值记录](runs/replay/result.json)：29 组×4 路径、全部指标、配置、编译文件映射；同目录 NPZ 保存输入、reference/oracle、GPU/CPU 输出和部分和。
- [性能记录](runs/performance/result.json)：12 组计时、792 次输出检查、逐次样本与设备状态；同目录 NPZ 保存全部输出；[性能输入清单](runs/perf_inputs/manifest.json)及 NPZ 保存固定输入与参考。
- [CPU 离线复核汇总](runs/verified_summary.json)：116 项数值检查、792 项性能输出检查重算，另验证整数部分和；[设备释放记录](runs/device_released.json)。
- [实现及先验计划](README.md)、[变体](paths.py)、[独立输入/源码清单](runs/inputs/manifest.json)。原始产物 gitignore，需要与源码一并保留。

离线复核命令（仓库根目录、仅 CPU）：

```bash
PYTHONPATH=src:experiments/c2_policy_calibration /home/lyl610/miniconda3/envs/quantdec-figures/bin/python experiments/c2_gpu_validation/review_results.py
```
