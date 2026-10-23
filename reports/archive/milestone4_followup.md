# Milestone 4 follow-up：H100 supervisor 与受控计量完成

日期：2026-10-15。状态：**四组 4096² 比较完成；所述资源与计量口径内有效，exploratory。历史初始化超时根因仍 unresolved。**

沿用 Draft PR [#1](https://github.com/yilin-610-c/quant-bench/pull/1)，不自动合并。起点 `772100e`；实际完成本次 Gate 1/2 的 GPU 源码为 **`126d2eccaf48cd678c55c6c466043a6ab463b3e3`**，package SHA256 为 `645e3a6e65726682f85e5d3e96e142d9afa5df0ab61e55e0353e39b1f547d902`。其 [push CPU CI](https://github.com/yilin-610-c/quant-bench/actions/runs/38686757023) 与 [PR CPU CI](https://github.com/yilin-610-c/quant-bench/actions/runs/38686761349) 均成功。本报告后续文档提交不改变该 GPU package。

contract、S1–S5、2-ULP policy、reference/oracle、既有 fixtures、两种 candidate 计算及实验 profile 均保持原 hash。[历史 M4 报告](https://github.com/yilin-610-c/quant-bench/blob/archive/pre-cleanup/reports/milestone4_measurement_validation.md)、原始 GPU artifacts 和旧摘要未覆盖，也未与本次 samples 合并。

## 1. 资源健康与上次超时

本轮先做只读检查。历史使用卡当前无计算进程、0 MiB、0% utilization；recovery action 为 None，不可纠正 ECC 计数为 0，无 pending/failed row remap。历史未知 PID 已不在查询结果中。Slurm 不识别该节点，本账户 qstat 无 job，内核 journal 无读取权限，**因此不能回溯确定旧 PID 的归属、消失原因或上次具体卡住的调用**。当前检查正常不解释历史超时，也不证明设备从未故障。

用户本轮明确确认该 HPC 可直接使用，无需调度分配。按确认范围，复查后固定原同一 UUID、单卡串行、累计最多 1800 秒；不伪造 scheduler reservation。未换卡、杀未知进程、reset、后台轮询或安装依赖。真实设备、主机、分配确认、namespace、命令及查询仅在 ignored artifacts 中保存。

实际环境仍为 H100 80GB HBM3、driver 595.58.03、Python 3.10.16、PyTorch 2.11.0+cu128、CUDA build 12.8、NumPy 1.26.4、Triton 3.6.0。venv 继承 system site-packages，实际包导入来源完整记录；没有清理或替换环境，Triton 未执行。

## 2. 修补、一次新失败与 GPU 再验证

[资源证据](https://github.com/yilin-610-c/quant-bench/blob/archive/pre-cleanup/src/c1c2_prototype/resource_evidence.py)、[supervisor](https://github.com/yilin-610-c/quant-bench/blob/archive/pre-cleanup/src/c1c2_prototype/measurement_study.py) 和 [汇总](https://github.com/yilin-610-c/quant-bench/blob/archive/pre-cleanup/src/c1c2_prototype/study_summary.py) 现在要求：

- 每 worker 前后有正确设备、可解析且成功的原始设备/进程查询、低 live memory、无该卡计算 context；缺失或 unknown 不等于 clear。进程退出证据记录 PID、namespace、boot identity、起止时间、returncode 和 timeout。
- 资源附件 hash、嵌入内容与时间顺序一致。失败/timeout 后仍观察资源，不从进程被终止推断 GPU context 必然释放；保留收尾查询时间。
- 同 run/source/contract/policy/profile/fixture/device/software/driver 的六个 paired blocks，以及双方完整 memory pass，才产生该 workload 的受控比较。steady transient 无法可靠派生时不宣称内存比较完成。
- diagnostic validity 与 comparison eligibility 分开。历史 55 条记录在独立目录重审后仍有数值/计量诊断有效性，但全部缺少本轮严格资源资格；没有追认为新比较。

首次 Gate 1 使用 `0fee8bc`，九个 smoke 全通过、进程正常退出，但新检查因退出后的 **2% utilization** 拒绝该阶段：同次原始记录为 0 MiB、无计算 context。外层结束查询随后为 0%。该轮保持 **failed**，耗时 25.560 秒，原始日志完整保存。

检查误把历史采样占比当成实时占用。[NVML 定义](https://docs.nvidia.com/deploy/archive/R550/nvml-api/structnvmlUtilization__t.html) 说明 utilization 覆盖过去采样窗口；2% 本身不能归因于某个当前进程。修补为明确的 `worker-boundary-v2`：保留并验证 utilization 原值，context/memory/退出证据决定 worker 边界；**阶段入口仍要求 0% 和空闲**。未知 context、显存异常、查询失败仍拒绝。没有改变正确性 gate，也不追认首轮成功。

新 source/run 重做 Gate 1，通过：九个 smoke、两个预期 run_error/release、已知分配与 stream probes，以及 online/expanded 各一份 latency/memory 小型 study worker。四个 study workers 的 CUDA init、设备身份、INT8/FP64 priming、completion sync 子阶段均有真实 GPU checkpoint；正常退出、release 和前后资源证据完整。

已知分配探针再次验证 canonical aliases 2 MiB、owned persistent 4 MiB、run transient 8 MiB，重复 views 不重复计数；当前/显式回接 stream 的 Event 有效，未回接声明的负对照保持 `not_measured/null`。Events 在 prepare 前空记录初始化，latency 与 allocator 测量分 pass。

**GPU 实际走通**：正常初始化/细分 checkpoint、PID/退出/资源边界记录、计时和分阶段内存、正常/注入 run 异常后的 release。**仅 CPU 回归**：故意 timeout 的进程树清理/checkpoint、未结算 ledger 拒绝、伪造/缺失/损坏资源证据等负路径；没有故意制造 GPU hang。不能声称 GPU timeout 清理已被完整实测。

## 3. 完成覆盖、资格与预算

Gate 1 重验证北京时间 **13:26:43–13:27:28**，Gate 2 **13:28:19–13:32:10**。全前台 controller 墙钟分别 46.487、233.040 秒，加首轮失败 25.560 秒，累计 **305.087 / 1800 秒**；Gate 1 累计 72.047 / 300 秒。完整 controller 账本包含子进程 import、初始化和结束资源观察；内层 study 账本另存，不混称 GPU latency。

| 临时 workload | paired C1/C2 latency | memory | 结论 |
|---|---|---|---|
| `(1,4096,4096)` | 每 task 六个 blocks，AB/BA 各三 | 每 task 两策略各一份独立 pass | 完成、合格 |
| `(64,4096,4096)` | 同上 | 同上，包含之前缺失的 C2 expanded | 完成、合格 |
| `(1,8192,8192)` | 未执行 GPU | 未执行 GPU | 不在本次授权范围 |

共 **56/56 records：48 latency、8 memory；2880 timed samples**。全部正常退出/release；112 份资源边界快照及退出附件通过严格核对，无缺失或不合格记录。29 份快照的历史 utilization 非零（最高 3%），原值保留，没有据此推断瞬时占用；相同设备的低 live memory、无 context 和正常退出证据齐全。阶段结束资源再次 clear。

CPU 离线对 **216 次完整 Y、28,753,920 元素**重查原 gate，全部 **0 ULP、绝对误差 0**。这是完整 exact reference 检查及固定抽样独立 scalar oracle：比较的四组 target 抽样 288 个输出，保留完整 K；六份准备好的 CPU fixtures 共复查 320 个抽样输出。**没有对所有大矩阵输出执行完整独立 scalar oracle**。paired C1/C2 分别对 oracle 检查，不要求实际 Y bitwise 相同。

## 4. Online / expanded 的 latency 与不确定性

同 fixture、独立 worker；prepare、fresh-context first run 在 warmup 前；5 warmup、3×20 calls。GPU-ready 输入/预分配 Y、reference、H2D、哈希及 correctness 均在计时外。自然 warmed cache，不 flush、Graph、autotuning 或时钟调整。先求每 block 的 sample median，再求跨 block 的描述性统计。

GPU flow 时间单位为 μs；区间为六个 paired blocks、seed 0、2000 次 paired bootstrap 的描述性 95% 区间。IQR、GPU/wall 的差值和比值区间完整保留在[新派生摘要](https://github.com/yilin-610-c/quant-bench/blob/archive/pre-cleanup/provenance/milestone4_followup_summary.json)。

| M / task | online GPU | expanded GPU | online−expanded，95% 区间 | online/expanded，95% 区间 | online / expanded wall，μs |
|---|---:|---:|---:|---:|---:|
| 1 / C1 | 715.024 | 188.752 | 526.592 [524.408,529.032] | 3.790 [3.761,3.808] | 731.569 / 204.034 |
| 1 / C2 | 791.752 | 270.312 | 520.336 [511.792,523.600] | 2.926 [2.815,2.981] | 808.588 / 286.521 |
| 64 / C1 | 731.808 | 205.536 | 526.272 [522.984,527.632] | 3.561 [3.549,3.566] | 748.386 / 221.264 |
| 64 / C2 | 810.144 | 284.776 | 527.232 [506.016,540.592] | 2.848 [2.715,2.925] | 827.613 / 301.520 |

Event 为 GPU 时间线上的完整 flow 起止间隔，包含空隙；wall 还含 host dispatch、事件记录与设备完成同步，均非 kernel 活跃时间之和。独立实验单位为 paired block，不能将 2880 次调用当成独立 repeats。只有一个 shared-node 会话、一个 seed；窄区间不描述跨日变化。资源快照不是预约，也不能排除查询之间短暂出现的其他 context；CPU 资源未独占，L2 residency 未控制。

## 5. Memory、setup、first-run 与 R 成本

四组 canonical W4 均为 **8,667,136 bytes**，两策略下由 caller 保持存活。owned prepared storage：online **32,768 bytes**，expanded **16,809,984 bytes**，差额为 16 MiB W8。借用 aliases 排除重复计数，不表示 canonical 免费。

| M / task | online steady transient，MiB | expanded，MiB |
|---|---:|---:|
| 1 / C1 | 128.03125 | 0.62500 |
| 1 / C2 | 128.03564 | 0.62939 |
| 64 / C1 | 128.03125 | 5.00049 |
| 64 / C2 | 128.28174 | 5.25098 |

这里只是 **PyTorch allocator 可观察临时分配峰值**：run 前后 allocated 一致才以 peak−baseline 派生。每策略/workload 一份 memory pass，不给 memory 统计置信区间。allocated/reserved 前后值及绝对峰值逐阶段保留；不是全部 VRAM、context/library footprint 或完整资源合规证明。

expanded 的 prepare peak 增量为 134,250,496 bytes，prepare 后保留 16,809,984 bytes；online prepare 增量为 32,768 bytes。prepare 前后 allocated 不等，prepare transient 仍为 `not_measured/null`。**不能把阶段 peak 增量与 owned storage 相加，也不能只报告 run 较小而隐藏 setup。**

| M / task | online prepare / first wall，ms | expanded prepare / first，ms |
|---|---:|---:|
| 1 / C1 | 8.313 / 41.574 | 47.300 / 0.461 |
| 1 / C2 | 8.522 / 77.581 | 53.303 / 39.054 |
| 64 / C1 | 8.411 / 51.375 | 54.243 / 0.933 |
| 64 / C2 | 11.044 / 89.398 | 52.004 / 39.780 |

first 指已初始化 GPU worker 中的新 context 首次调用，可能包含具体算子首次加载；不是进程冷启动。环境初始化、candidate load、caller staging 的 wall 成本另存，不计入下式。

逐 block 计算 `C(R)=[prepare+first+(R−1)×steady_wall]/R`；以 **M=1 C2** 为例，单位 ms/call：

| R | online | expanded |
|---:|---:|---:|
| 1 | 86.1033 | 95.0670 |
| 10 | 9.3392 | 9.7670 |
| 100 | 1.6627 | 1.2370 |
| 1000 | 0.8945 | 0.3882 |

全部四组 R 曲线、IQR、bootstrap 区间和分阶段 GPU/wall 数据在摘要中。先对每 block 求和再取 median，因此不等于各阶段 median 的和。这里展示复用假设的成本关系，不冻结 R、score 或正式 break-even 结论。

## 6. CPU 回归、原始证据与复现

- 本地最终 **245 passed**，其中计量/supervisor 测试 40 项；原 122 条 diagnostic 为 116 pass、6 个预期拒绝，全部 controls 符合预期。
- 3465 个受保护源码/历史 evidence hashes 不变；另核对 4475 个迁移存档 hashes。部署后 82 个源码/fixture 文件 hash 未变，回传 838 个证据文件及 112 个 worker artifact 引用逐项通过。
- 一次 CPU-only 辅助读数脚本误用 `max_abs_error` 字段而报 KeyError，改读现有 `max_absolute_error` 后复核为 0；没有重跑 GPU、修改 raw records 或容差。失败说明保存在新 ignored 归档。
- 新 [证据索引](https://github.com/yilin-610-c/quant-bench/blob/archive/pre-cleanup/provenance/milestone4_followup.json) 分开记录首轮失败、最终 GPU source、预算、archive hashes、CPU 验证及 CI。原始命令、环境、fixtures、actual Y、samples、各阶段内存和资源查询均留在新的 ignored run 目录；公开文件仅含脱敏派生统计。

CPU 复现：

```bash
PYTHONPATH=src python -m pytest -q
PYTHONPATH=src python -m c1c2_prototype --device cpu --suite diagnostic
PYTHONPATH=src python -m c1c2_prototype.measurement_study --phase summarize \
  --comparison RETAINED_COMPARISON --output NEW_ANALYSIS_DIRECTORY
python tools/check_repository.py
```

GPU 入口仍要求显式执行开关、已确认分配的 UUID、allocation note、独立 output 与同一 budget ledger。`--weight-size 4096` 选择本次范围；没有执行开关不会运行 GPU。新 source/profile 不能继承旧版本 Phase A 成功。

## 7. 对 compressed-W4 和下一轮的意义

本轮获得了**所列四组输入与观测口径内可用的受控 latency / allocator 比较**，补齐了之前缺失的内存覆盖；没有发现新的 candidate 数值失败或未解释 GPU 执行异常。原始 timeout 根因仍未知，不能宣称修复了驱动或集群故障。

expanded 的 steady flow 更短、run transient 更低，但把完整 W8 和重建成本移入 prepare。online 的约 0.52–0.53 ms paired flow 差值同时涉及重建、多次 launches、分配与 cache 路径，**不是孤立 reconstruction kernel 时间**；C2−C1 也不是独立 quantization 成本。

这支持把 fused compressed-W4 consumer 作为下一轮候选研究：它可能减少当前 staged 解包及完整 W8 workspace。不过本次没有实现/测量这种 kernel，不能预测其速度、数值可靠性或 8192² working-set 行为；不能将 PyTorch staged overhead 当成 QServe 方法的固有成本。建议先做少量明确计量范围的 fused feasibility，不开展大规模调优。本轮已停止 GPU 执行，不实现 energy、agents、leaderboard 或 fused kernel；workload、资源 cap、R、统一 score 与正式 tolerance 仍未冻结。
