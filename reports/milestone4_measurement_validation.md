# Milestone 4：H100 计量验证与部分受控比较

日期：2026-10-15。状态：**Phase A 通过；比较在第 56 个 worker 初始化超时后停止。性能数字仅为诊断观察，不是可信 baseline 结论。**

本轮从 `b99f299` 开发。contract、S1–S5、2-ULP policy、reference/oracle、既有 fixtures、两个 INT8 candidate 的计算源码与历史 evidence 清单保持原 hash。已授权单卡串行累计 1800 秒；实际使用 **385.655 秒**，包括 120 秒超时。没有换卡、后台守候、安装依赖、调优、energy 或 agent 实验。

## 1. 实现与实际执行

- [计量底层](../src/c1c2_prototype/measurement.py) 复用预初始化的 Event pair，prepare、fresh-context first run 和 steady run 分开；latency pass 不采集 allocator peaks。内存 pass 独立记录 allocated/reserved 前后值、绝对峰值及峰值增量，不混加 storage inventory。
- [study CLI](../src/c1c2_prototype/measurement_study.py) 提供 CPU fixture preparation、仪器验证、限时比较、独立离线汇总。[实验 profile](../configs/measurement_study_m4.json) 与旧配置分离；不冻结正式 workload 或 runtime policy。
- 大矩阵采用完整 chunked exact reference target，加固定最多 8 行 × 16 channels 的独立 scalar oracle，保留完整 K；C2 抽样行同时精确检查 codes/scales。6 个 CPU fixtures 共 320 个独立 scalar 输出检查，不声称全部大矩阵输出都经独立 scalar oracle。
- 实际完成 **55/84 条记录**：48 个 latency workers、7 个 memory workers；第 56 个超时、余下 28 个未启动。保留 2880 个 timed samples。CPU 离线复核 213 次完整输出、共 27,967,488 个元素，全部 **0 ULP**；超时 worker 没有 candidate correctness 结果。

实际软件为 Python 3.10.16、PyTorch 2.11.0+cu128、CUDA build 12.8、NumPy 1.26.4、Triton 3.6.0、pytest 9.0.2，设备为一张 H100 80GB HBM3，driver 595.58.03。环境仍继承 system site-packages，导入来源和包版本已记录；Triton 未执行。未主动设置 CUDA module-loading、allocator 或库调优环境变量，原有 pynvml warning 保留。

## 2. 仪器验证通过，批量环境稳定性未闭环

Phase A 在北京时间 **12:19:22–12:20:02** 完成，耗时 39.320 秒：原 FP64 与两个 INT8 candidate 共 9 个 smoke 全通过；两个真实 run 后注入异常的 release 检查符合预期。

| 已知分配 / flow 探针 | 实际结果 |
|---|---|
| canonical 2 MiB、owned persistent 4 MiB，包含重复 aliases/views | canonical alias 排除 2 MiB；owned storage 与 prepare allocated 增量均为 4 MiB |
| run 临时分配 8 MiB | 三种 stream 模式都观测到 8 MiB transient peak，run 前后 allocated 相同 |
| 当前 stream / 辅助 stream 显式回接 | 输出正确，Event 和 synchronized wall 都有有效记录 |
| 未回接声明的负对照 | synchronized wall 可记录；所有 GPU Event samples 为 `null/not_measured` |
| 正常 release | context 清空；不据此推断全部 CUDA/library 分配已释放 |

Events 在 candidate prepare 前做空记录初始化，排除 Event 自身惰性初始化。[PyTorch Event 文档](https://docs.pytorch.org/docs/2.11/generated/torch.cuda.Event.html) 说明了其初始化与同步行为。first run 在 warmup 前执行，指已初始化 GPU worker 中的新 candidate context 首次调用，不是进程冷启动；仍可能包含具体算子的首次加载。

Event 结果是完整 flow 在 GPU 时间线上的起止间隔，**包括该区间内的空隙，不等于 kernel 活跃时间之和**。wall 还包含事件记录、host dispatch 和设备完成同步。fixture/oracle、H2D、Y 分配、输入哈希与输出比较都在计时区间外；两轮之间仅检查 Y，避免完整 W4 哈希读取干扰后续 cache。

内存来源是当前进程的 PyTorch allocator；allocated、reserved 和可见 tensor storage 是不同口径。[PyTorch 内存文档](https://docs.pytorch.org/docs/2.11/notes/cuda.html#memory-management) 区分了这些统计。只有 phase 前后 allocated 一致时才派生 transient peak；prepare 因保留新权重而 allocated 改变，其 transient 字段保持未测，原始阶段峰值仍保存。库内部分配、CUDA context 和完整 VRAM footprint 不在覆盖范围。

## 3. 已完成比较的诊断数据

所有下表记录均为 **N=K=4096**；每个 task/M 有 6 个 paired blocks、两种执行顺序各 3 个。每策略使用独立 worker、新 prepare/first run、5 warmup、3×20 timed calls。同一 fixture 重放、自然 warmed cache、不 flush、不使用 Graph 或脚本级 autotuning、不调整时钟；L2 residency 未控制。

**下列时间不提升为可信 baseline：执行末尾发生未解释的 GPU 环境/资源异常，原执行版本没有逐 worker 的资源边界检查。** 数值通过和仪器通过不能证明整个会话资源始终独占。窄 bootstrap 区间也不能消除这种系统性不确定性。

GPU 时间单位为 μs；比值和差值先在每个 paired block 求值，再取中位数。区间为 seed 0、2000 次 paired-block bootstrap 的描述性 95% 区间，不把 360 个单次调用当成独立实验重复。

| M / task | online GPU | expanded GPU | online−expanded，95% 区间 | online/expanded，95% 区间 | online / expanded wall，μs |
|---|---:|---:|---:|---:|---:|
| 1 / C1 | 639.136 | 162.104 | 478.184 [476.656, 479.264] | 3.95 [3.93, 3.99] | 656.800 / 178.629 |
| 1 / C2 | 724.976 | 238.096 | 483.088 [479.000, 494.256] | 3.03 [2.98, 3.09] | 743.172 / 254.238 |
| 64 / C1 | 649.504 | 175.968 | 473.832 [471.344, 477.280] | 3.71 [3.66, 3.72] | 666.604 / 191.878 |
| 64 / C2 | 725.504 | 261.592 | 464.888 [460.064, 478.992] | 2.78 [2.74, 2.89] | 742.610 / 278.933 |

观察到的 online 策略全流程代价差约 0.465–0.483 ms GPU interval；它同时包含重建、额外 launches/dispatch、临时存储与 cache 路径变化，不能解释成独立 reconstruction kernel 时间。没有用 C2−C1 推断 A8 quantization 耗时。block IQR、wall 的 paired 区间、每 worker 的 min/p05/p50/p95/max 和全部 raw samples 均保留；没有删除慢样本来缩窄区间。见 [脱敏派生摘要](../provenance/milestone4_summary.json)。

`(1,8192,8192)` paired C1/C2 仅完成 CPU target/fixture preparation，GPU **未执行**。因此没有观测到更大 weight footprint 的 cache 效应，也不从 4096 结果外推。

## 4. Persistent、workspace 与 prepare 成本

在已完成的 N=K=4096 记录中，canonical W4 为 **8,667,136 bytes**；online owned prepared storage 为 **32,768 bytes**，expanded 为 **16,809,984 bytes**，差额恰为 **16 MiB W8**。两者都持有 FP64 outer-scale copy；online 借用的 qW/b/z 不重复计入私有新增量。caller 的 canonical buffers 在两策略下都保持存活，并未因“排除 aliases”而消失。

独立 memory pass 记录的 steady-run 可观察 PyTorch transient peak 增量如下。它是整个 run 的分配高水位，不能单独归因于某个 intermediate；它也不是全部设备内存。

| M / task | online，MiB | expanded，MiB |
|---|---:|---:|
| 1 / C1 | 128.031 | 0.625 |
| 1 / C2 | 128.036 | 0.629 |
| 64 / C1 | 128.031 | 5.000 |
| 64 / C2 | 128.282 | **not_measured**：该 memory worker 初始化超时 |

expanded 将同一重建模块及其分配峰值移入 prepare：已测 prepare allocator 峰值增量为 134,250,496 bytes，prepare 后保留 16,809,984 bytes。不能仅报告较低 run workspace 而隐藏这段 setup，也不能把 prepare 增量再与 storage inventory 相加。

prepare / first-run 的 wall 中位数分别为：

| M / task | online prepare / first，ms | expanded prepare / first，ms |
|---|---:|---:|
| 1 / C1 | 13.112 / 45.386 | 53.148 / 0.496 |
| 1 / C2 | 9.854 / 86.922 | 53.083 / 40.872 |
| 64 / C1 | 11.456 / 51.031 | 51.579 / 0.696 |
| 64 / C2 | 9.631 / 84.314 | 56.868 / 43.407 |

这些首次阶段包含具体算子加载/分配等启动开销，不等同于 warmed reconstruction 的孤立成本。对应 GPU interval、IQR 和区间在摘要中另列。

以 M=64 C2 为例，逐 block 计算 `C(R)=[prepare+first+(R−1)×steady_wall]/R` 后，中位数如下；不含 environment initialization、load 和 caller staging，这些诊断成本另存。

| R | online，ms/call | expanded，ms/call |
|---:|---:|---:|
| 1 | 93.326 | 100.275 |
| 10 | 10.007 | 10.280 |
| 100 | 1.675 | 1.281 |
| 1000 | 0.840 | 0.381 |

此例说明 setup 不应免费；不是最终 R policy 或可信 break-even 结论。R 曲线先逐 block 求和，再取中位数，不要求等于上表各列中位数的和。所有曲线均受同一资源状态与重放/cache 限制。

## 5. 超时、不确定归属与 CPU-only 修补

第 56 个 worker 是 M=64 C2 的 `int8_expanded` memory pass。checkpoint 停在 `environment_initialization`，该阶段包围 CUDA init、设备检查、tiny INT8/FP64 backend priming 及同步；原日志不足以确定具体卡在哪一步。它未进入 candidate load/prepare/run，不能将其归为 candidate numerical failure。

120 秒后 supervisor 终止自有进程树；整个 compare 阶段以 failed 结束，耗时 346.335 秒。结束查询仍见选定卡约 **783 MiB、100% 利用率**及一个名称无法解析的 NVML PID；该 PID 不在当前可见 `/proc` 中。**无法确认是外部作业、残留上下文或其他 runtime/driver 问题**，也未确认这些状态何时开始。没有终止未知 PID、重置 GPU、换卡或自动重跑，不能宣称设备已完全释放。

原版本没有给被硬终止的 worker 生成 `result.json`，原始 summary 因而只列 55 条成功记录。它不是全计划成功证据。原 summary、stage、traceback 和清理记录均保留；新的 CPU-only 派生分析显式列出缺失 worker 结果及执行不完整。

故障后仅修补监督/记录：保存 child PID/namespace 信息和 timeout checkpoint；增加 worker 前后占用检查、初始化子阶段标记、累计 Phase A 额度与未结算 ledger 拒绝；离线 summary 要求新的输出目录，避免覆盖 retained evidence。这些修补 **没有重新运行 H100**。最终完整 CPU pytest 本地和远端各 **226 passed**；既有 diagnostic 122 条为 116 pass、6 个预期拒绝。正常/异常 release、超时、未知上下文拒绝和缺失结果均有回归。

## 6. 证据、运行入口与下一步

[证据索引](../provenance/milestone4.json) 区分 GPU 实测包与故障后 CPU-only 修补。GPU 实测 package SHA256 为 `bdf9420be5b6f230f6dd51bf50f28b167bb202f9c792f1ea79922fe91d7902bb`；计量底层、两个 candidate、reference/oracle 和 workload preparation 源码仍与该快照一致。监督器、初始化 checkpoint 和汇总修补使用新身份，不能冒充已在 GPU 重验。535 个原始证据文件的 manifest 和 110 个 worker artifact 引用 hashes 已核对；11 个受保护文件及历史 evidence 未改写。

完整原始数据位于 ignored `artifacts/milestone4/20261015T040550Z/`，包含部署快照、fixtures、实际输出、samples、原始失败、预算、环境与 CPU-only 派生分析。公开提交只含源码、测试和脱敏摘要；旧 `comparison.eligible_for_comparison=false` 继续表示未登记正式 benchmark 成绩，本 study 的局部完整配对由专用 summary 记录。

本地入口：

```bash
python -m pytest -q
python -m c1c2_prototype --device cpu --suite diagnostic
python -m c1c2_prototype.measurement_study --phase prepare-fixtures --output artifacts/m4-new-fixtures
python -m c1c2_prototype.measurement_study --phase summarize --comparison RAW_COMPARISON --output NEW_ANALYSIS_DIRECTORY
```

GPU 阶段为 `validate-instruments` / `compare`，默认不执行；必须显式提供执行开关、合法分配 UUID、allocation note、同一 budget ledger、新 output，compare 另需 fixtures。修补后代码要求当前 source/profile 先通过仪器验证；不能沿用旧快照的 validation 直接开始新比较。

**结论：核心仪器通过所列 H100 探针；可信、完整的 latency/memory 比较尚未就绪。** 4 个 scenario 有完整 paired latency，只有前 3 个还有双方 memory pass；大 weight/cache regime 缺失，资源异常归属与初始化稳定性未闭环。FP64 epilogue、M=1 内部 pad 到 32、自然 warmed cache 和 shared-node host dispatch 都限制外推，没有 instruction-level profiling 证据。

本轮数据给出了研究 fused compressed-W4 consumer 的初步动机：online flow 有可见的额外开销和 workspace。但目前不足以凭此下可信的性能优先级结论。建议下一步先确认 GPU/资源环境健康，在另行授权的小 scope 重验修补后的监督器并补齐缺失比较，再决定是否实现 fused consumer。本轮到此停止，不将这些 staged 路径称为优化 H100 kernels。
