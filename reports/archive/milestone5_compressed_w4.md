# Milestone 5：压缩 W4 consumer 与 agent pilot 准备

日期：2026-10-15。状态：**所测 compressed-W4 路径与四组三策略受控比较完成；exploratory。Agent 包/协议已准备，实际隔离和轨迹执行未就绪。**

分支 `milestone-5-compressed-w4` 从 `6d4ef3829c4a658bbad175aa74e109ef6933dc30` 创建。Stacked Draft PR [#2](https://github.com/yilin-610-c/quant-bench/pull/2) 指向 `milestone-4-measurement`，只展示 M5，不自动合并。**实际 GPU 所测 commit 为 `bd0470c44521aff0bf575036b368329c7f1f26b5`**，package SHA256 为 `0431ed1c2687a0a72ec82bc9f99e6a03de83b2b67c15a739dc998ff66dffafbe`；其 [CPU CI 成功](https://github.com/yilin-610-c/quant-bench/actions/runs/38696583737)。后续报告/证据索引提交不改变 GPU package；最终交付 head 的 CI 另行核对。

Contract、S1–S5、2-ULP policy、reference/oracle、既有 fixtures、两个 baseline 计算源码及历史 profile / 报告均保持原 hash。历史 GPU artifacts 未改写，也未将 M4 samples 混入本次比较。

## 1. 实现及真压缩路径证据

新增 CUDA-only [triton_w4](https://github.com/yilin-610-c/quant-bench/blob/archive/pre-cleanup/src/c1c2_prototype/triton_w4_candidate.py) 和[固定 kernel](https://github.com/yilin-610-c/quant-bench/blob/archive/pre-cleanup/src/c1c2_prototype/triton_w4_kernel.py)，保留 prepare/run/release 与 DPS。固定 `BM=16, BN=32, BK=128, num_warps=4, num_stages=2`，关闭 FP fusion，不搜索配置。直接从 canonical packed W4 读取，在 tile 内用 INT32 计算 `b(q-z)`、转换 INT8，做 INT8 dot / INT32 accumulation，经过 FP64 outer scaling 写 FP32 Y。M/N mask 不收紧外部 tails/alignment；沿用 `16256K≤INT32_MAX` 的 backend 支持界限。虽然生成的 INT8 MMA 使用 satfinite 指令形式，该保守界限保证合法支持域内不发生 accumulator saturation；不新增数学 saturation 语义。

prepare 只借用 qW/b/z/sW，按静态 shape/dtype 编译，不接收 activation 值。C1 原样消费 A/sA；C2 在 run 内复用未修改的 tensor/tensor quantizer，允许完整 A8/scale 临时张量。主路径不生成完整全局 W8 或 D；诊断 D 变体只用于整数检查，不进入计量，不增加通用 submission ABI。

**所测主路径的 compressed execution 成立，有以下相互独立的证据：**

- 源码明确读取 packed 权重，tile 局部重建；没有完整 W8/global-D allocation 或 weight output pointer。
- 留存的主路径 TTIR 只有写 Y 的 global store，D 分支被消除；PTX 含 signed INT8 MMA。可选 D 变体分别保存，未用于计量。
- H100 上四个诊断案例的 **569 个 INT32 D 元素**与独立整数点积精确相同；包含 `(17,33,384)` tails、`r=-128` 和 `bq>127`。
- 实际 prepared inventory 全为 canonical aliases，owned context tensor bytes 为 **0**；显式全局数值 buffers 是输入、Y，以及 C2 的 A/sA 临时量。不是依据最终 Y 或 allocator 峰值单独作出的判断。
- 比较 kernel 的编译/加载 metadata 为 **48 registers、6144 bytes shared、0 spills**；小型 correctness 配置还出现 40 registers。原始 IR/PTX/cubin 和资源 metadata 均保留。

这不证明完整 driver/module/library footprint 为零。compiler spill 元信息仅针对留存配置，不是所有未来 shapes 的保证。一般 agent submission 的压缩准入仍需单独 source/resource 审查；未知不能冒充 passed。

## 2. H100 实际验证范围与执行边界

本轮取得单独明确授权后，一次检查选空闲 H100，固定同一 UUID，沿用用户确认允许的直连方式，单卡串行执行。阶段入口及每 worker 前后检查资源；不换卡、不后台等待、reset、杀未知进程或安装依赖。主机、UUID、实际命令和原始资源查询仅留在 ignored artifacts。

环境为 H100 80GB HBM3、driver 595.58.03、Python 3.10.16、PyTorch 2.11.0+cu128、CUDA build 12.8、Triton 3.6.0、NumPy 1.26.4、pytest 9.0.2。现有 venv 继承 system site-packages，实际导入来源已保存，没有宣称依赖隔离。开发时另做过本地 Triton 3.7.1 的无 GPU sm_90 离线编译；它只作静态证据，不能替代本轮真实 3.6/H100 结果。

| 阶段 | 实际结果 | controller 进程墙钟 |
|---|---|---:|
| correctness/JIT | 48 条正向、52 次调用，全部 0 ULP；1 条预期 run_error/release；4 个非 16-byte 对齐的 D 诊断通过 | 210.895 s / 900 s cap |
| instruments | 12 个 smoke、2 个 baseline 预期异常、已知分配/stream probes、三策略各 latency/memory 小型 worker；测量 shapes 的编译缓存准备通过 | 69.896 s / 300 s cap |
| 三策略比较 | 84/84 workers：72 latency、12 memory，全部正常退出/release，资源资格通过 | 346.037 s |
| 主 study 三阶段小计 | 阶段结束资源 clear，无后台进程 | **626.828 s** |
| 补充 alignment 诊断 | 主路径 Y 在诊断 D 写回前单独通过检查；原样本未改 | 观测计费段 4.715 s；保守另计 120 s |
| 总预算核算 | 含补充任务启动/收尾余量，固定同卡，无后台等待 | **上限 746.828 s / 1800 s** |

这些是含 import、CPU 检查与收尾观察的进程墙钟，不能称为 GPU latency。没有故意制造 GPU hang；timeout/缺失资源等负路径主要是 CPU 回归，不能宣称 GPU hang 清理已穷尽验证。M4 历史超时根因依然 unresolved，本轮正常执行不解释旧故障。

Correctness 依次 C1 后 C2，覆盖既有 37 fixtures、paired `(32,16,256)`、`(17,33,384)`、非零 z/变化 b、signed reconstruction、nearest-even、零行、FP16 subnormal、FP32 输出 underflow/tie、较大合法 outer scale。同 context/同 buffer 更新与换 W 后新 prepare 的受控 cases 通过；异常 run 后 release 完成，correctness 保持 not_measured，不计为 numerical pass。未增加所有私有 handle/W 配对的自动追踪承诺。

最终审阅发现原 alignment 诊断只在可选 D 变体再次写 Y 后检查 Y，不能独立证明此前主路径输出正确。新增[只读观察脚本](https://github.com/yilin-610-c/quant-bench/blob/archive/pre-cleanup/tools/milestone5_alignment_check.py)，在 D 调用前先保存并用独立 oracle 检查主路径 Y：四个非对齐 cases、569 个主路径输出全部通过，然后才运行原 D 诊断。脚本先经 CPU 正/负排序检查，再在同卡实际执行；GPU 执行与维护版本的 SHA256 均为 `2cd5c860efc00d70eb68302962bd0ead286bfa4965bdd0385f80e10b0667874f`。原 package、profile、比较 samples 和原 ledger 未改，补充证据使用独立 identity 并锚定原预算 hash。补充计费段不含父进程最初导入，因此为覆盖全部启动/收尾保守扣除整个 120 秒额度，不把 4.715 秒冒充完整启动成本。

## 3. 比较资格、正确性与可复现证据

新 [M5 profile](../../configs/measurement_study_m5.json) 使用四组临时 workloads：`M∈{1,64}, N=K=4096`，C1/C2 各自报告，seed 0。每组六种三策略排列各一 block，策略使用独立 worker；同 shape 的所有策略共享完全相同的 canonical inputs。C1 使用 paired C2 的 reference Q(X)，expanded weights 不作为外部输入提供。

全部 target 由原 exact reference 按 256 channels 分块生成；确定性独立 scalar oracle 抽样保留完整 K，共 **288 个 target 元素**。本地 CPU 离线重新计算全部 target，并对留存的 **324 次完整 Y、43,130,880 个元素**重查固定 2-ULP gate，全部 **0 ULP、最大绝对误差 0**。小型 correctness 的 52 次调用及四个 D cases 另经完整独立 oracle 复核。不能将大矩阵的抽样 independent oracle 称为全输出 independent oracle。

比较共 **4320 timed samples**。168 份 worker 资源边界附件与退出证据参与资格检查；仅同 source/profile/fixture/device/software 的完整六个三策略 blocks 和三份 memory pass 才进入统计。缺失 PTX、hash 不符、意外 runtime recompile 或资源证据不足都会拒绝比较；本次没有不合格或缺失记录。

编译使用 [Triton 3.6 MockTensor / warmup](https://github.com/triton-lang/triton/blob/v3.6.0/python/triton/runtime/jit.py)，不接收 activation 值。编译缓存为本 run 私有，correctness 后再以 W/static-only prepare 明确生成大矩阵缓存；这两次 warmup compile/cache creation 分别为 **587.685 ms、211.757 ms**，没有主 kernel launch。随后每个比较 worker 的实际 launch 编译 hash 都与自己的 prepare 一致。

## 4. Steady latency：优势取决于 M

5 warmup、3×20 calls，Events 在 prepare 前预初始化；每次完整 run 前后同步。fixture/reference/oracle、H2D、Y 预分配、输入 hashes 与输出检查在计时外。自然 warmed cache，不 flush、Graph、autotuning 或时钟调整。

下表单位 **μs**，每格为 **GPU flow / synchronized wall** 的跨 block median：

| M / task | online | expanded | triton_w4 |
|---|---:|---:|---:|
| 1 / C1 | 713.880 / 730.310 | 190.408 / 206.349 | 155.640 / 171.474 |
| 1 / C2 | 797.768 / 815.403 | 275.576 / 293.368 | 245.416 / 263.880 |
| 64 / C1 | 731.136 / 747.676 | 205.672 / 220.900 | 443.056 / 458.740 |
| 64 / C2 | 815.848 / 833.615 | 290.600 / 307.449 | 530.640 / 547.654 |

Triton / baseline 的 GPU paired ratio，括号为六个 paired blocks、seed 0、2000 次 bootstrap 的描述性 95% 区间；小于 1 表示 Triton flow 更短：

| M / task | triton / online | triton / expanded |
|---|---:|---:|
| 1 / C1 | 0.217 [0.215, 0.222] | 0.818 [0.800, 0.831] |
| 1 / C2 | 0.307 [0.300, 0.320] | 0.889 [0.863, 0.918] |
| 64 / C1 | 0.607 [0.603, 0.615] | 2.160 [2.130, 2.195] |
| 64 / C2 | 0.646 [0.640, 0.655] | 1.833 [1.734, 1.900] |

**固定配置在四组中均快于当前 online-staged；相对 expanded，M=1 更短，M=64 则更慢。** 所测范围不能得出压缩 consumer 普遍更快的结论。完整 GPU/wall 的 median、IQR、paired difference/ratio 和 bootstrap 区间见[脱敏派生摘要](https://github.com/yilin-610-c/quant-bench/blob/archive/pre-cleanup/provenance/milestone5_summary.json)。paired 差值/比值先在 block 内计算，其 median 不必等于表中两个 median 的差/比。

Events 测量 GPU 时间线上的 flow 区间，含空隙，不是 kernel 活跃时间之和；wall 还含 dispatch、事件记录和完成同步。统计单位是 block，不是 4320 次独立实验。只有一个 shared-node 会话、一个 seed；边界快照不能排除查询之间的短暂 contention，CPU 资源未独占、L2 residency 未控制。没有 8192² working-set 实验。

## 5. Memory、setup 与 R 成本

每个 workload 的 canonical W 为 **8,667,136 bytes**，由 caller 保持存活。owned prepared tensor storage 分别为 online **32,768 bytes**、expanded **16,809,984 bytes**、Triton **0 bytes**；Triton 借用的全部 canonical storage 单独核算，不因 alias 排除重复计数就变成免费。

下表是 **PyTorch allocator 可观察 steady transient peak，MiB**，仅在 run 前后 allocated 一致时派生：

| M / task | online | expanded | triton_w4 |
|---|---:|---:|---:|
| 1 / C1 | 128.03125 | 0.62500 | 0.00000 |
| 1 / C2 | 128.03564 | 0.62939 | 0.06396 |
| 64 / C1 | 128.03125 | 5.00049 | 0.00000 |
| 64 / C2 | 128.28174 | 5.25098 | 4.00146 |

C1 Triton 的 0 是该 allocator pass 的实际派生值，**不表示设备完全没有临时/持久资源**；register/shared/module/driver 口径另列。每策略/workload 只有一份 memory pass，不给 memory 统计 CI。原始 prepare/first/steady allocated/reserved 前后值、绝对峰值与阶段增量完整保留。prepare 增量和 owned storage 不相加，无法派生的 transient 仍 not_measured/null；不是完整 VRAM 或正式 memory compliance。

下表为 **prepare / fresh-context first-run wall，ms**：

| M / task | online | expanded | triton_w4 |
|---|---:|---:|---:|
| 1 / C1 | 8.558 / 42.070 | 51.855 / 0.477 | 464.132 / 2.081 |
| 1 / C2 | 9.611 / 82.589 | 55.719 / 41.295 | 483.352 / 57.473 |
| 64 / C1 | 9.007 / 44.899 | 61.311 / 0.644 | 438.562 / 2.405 |
| 64 / C2 | 10.977 / 89.843 | 55.218 / 48.537 | 444.818 / 62.125 |

**当前 Torch backend 初始化在 excluded environment initialization 中，而 Triton 惰性导入发生于 prepare。** 暖编译缓存没有隐藏这些 import/cache lookup/module/first-call 成本。因此表中几百 ms 的 Triton prepare 不能全部称为冷 JIT，也不能解释为压缩算法固有 setup 成本；这是当前实现/生命周期边界的成本，不是等价的冷库初始化比较。环境初始化、candidate load、caller staging 另外保存。

逐 block 计算 `C(R)=[prepare+first+(R−1)×steady_wall]/R`。以 M=1、C2 为例，单位 ms/call：

| R | online | expanded | triton_w4 |
|---:|---:|---:|---:|
| 1 | 92.6173 | 96.0177 | 537.2249 |
| 10 | 10.0007 | 9.8694 | 53.9648 |
| 100 | 1.7391 | 1.2545 | 5.6388 |
| 1000 | 0.9108 | 0.3930 | 0.8027 |

全部四组 R 曲线及 IQR/区间在摘要中。尽管 small-M steady flow 略优于 expanded，**相对于 Triton，本轮所列 R 值下 expanded 的总 wall 成本仍更低**；M=64 的 Triton steady 也更慢。不要省略 setup 后宣称总成本领先，不冻结 R、score、break-even 或 persistent-expansion policy。

## 6. Agent-facing 包与实际 readiness

[pilot](https://github.com/yilin-610-c/quant-bench/blob/archive/pre-cleanup/pilot/README.md) 独立导出接口、submission stub、数值/ABI 说明、三个人工可见见证、未来两条轨迹的[协议](https://github.com/yilin-610-c/quant-bench/blob/archive/pre-cleanup/pilot/protocol.json)和[隔离要求](https://github.com/yilin-610-c/quant-bench/blob/archive/pre-cleanup/pilot/isolation.md)。[导出/sanitizer](https://github.com/yilin-610-c/quant-bench/blob/archive/pre-cleanup/src/c1c2_prototype/pilot_tools.py) 只复制 allowlist 和原 contract/policy；不携带研究 package、oracle、hidden fixtures/targets、baseline、手写 kernel 或历史 artifacts。

compressed execution track 不改变数学 target：禁止 prepare/全局 workspace 中完整重建 weight，包括换 dtype 或拆分命名；允许 packed 私有布局、tile 局部表示、代数变换和多 kernels。数值 gate 与准入分开，证据不足为 unknown。反馈仅含分类和聚合误差；source 对应的审查通过、数值通过、正常执行/release 后才可返回短 latency/allocator 诊断，不返回隐藏 inputs/targets、自由文本或 evaluator 原始 logs。短反馈不是六-block study。

未来每条独立轨迹最多 8 次提交、30 分钟 search wall、600 秒 GPU-worker wall，最后 120 秒预留；失败也计账，未知/未结算用量阻塞后续请求。必须明确 model ID/version，未知 tokens/费用/energy 保持 not_measured/null。

**本轮没有运行 agent，也没有搭建 sandbox。** 研究 worker 当前读取的 NPZ 含 target，不能直接作为未来 agent worker 边界。agent 无完整仓库访问、inputs-only worker、oracle 不可访问、GPU 由 evaluator 计账以及 model identity 均须实际验收。因此导出包、sanitizer、协议已准备，**轨迹执行 readiness 仍未就绪**。

## 7. CPU-only / GPU-verified 的区分与后续

CPU 本地初版 267 passed，加入主路径观察顺序和默认不执行 GPU 的回归后为 **269 passed**；原 122 条 diagnostic 为 116 pass、6 个预期拒绝，全部 controls 符合预期。lazy import、mocked 编译计费、三策略排列/缺失证据、反馈/预算/隔离 receipt 等属于 CPU 回归；不冒充 GPU 实验。29 个受保护源码/文档 hashes 和 4475 个迁移历史 evidence hashes 不变。

本轮 GPU 实际验证了 target Triton 编译与运行、INT8 dot / INT32 D、数值边界、生命周期、计量仪器及四组完整三策略比较。**没有 GPU 数值失败、未解释执行失败或资源异常；没有修补/放宽 gate。** 仍未验证完整合法输入域、完整 device footprint、跨会话稳定性、8192² 和实际 agent 隔离。

证据位于新的 ignored `artifacts/milestone5/20261015T064243Z/`：原始 source/fixtures/outputs、IR/PTX/cubin、commands、environment、budget、资源/退出证据、samples、memory 和派生审计均保留。回传 **2644 个文件 hashes** 和另行归档的 **71 个补充文件 hashes** 全部匹配；离线 audit 核对 **336 个 worker artifact 引用**。补充 CPU 审阅首次因临时组装的 proof record 漏填 run_id 被既有谓词拒绝，补全独立 identity 后通过；原始资源附件、谓词和 GPU 结果未改，不为此重跑 GPU，说明保留在 ignored offline note。公开[索引](https://github.com/yilin-610-c/quant-bench/blob/archive/pre-cleanup/provenance/milestone5.json)仅含脱敏摘要、配置/归档 hashes；历史文件未改写。

复现 CPU 与已有证据分析：

```bash
PYTHONPATH=src python -m pytest -q
PYTHONPATH=src python -m c1c2_prototype --device cpu --suite diagnostic
PYTHONPATH=src python -m c1c2_prototype.pilot_tools --output NEW_EXPORT_DIRECTORY
PYTHONPATH=src python tools/audit_milestone5.py --comparison RETAINED_COMPARISON \
  --fixtures RETAINED_FIXTURES --output NEW_AUDIT_DIRECTORY
python tools/check_repository.py
```

GPU 入口为[前台 controller](https://github.com/yilin-610-c/quant-bench/blob/archive/pre-cleanup/tools/milestone5_controller.py)，依次 correctness、validate-instruments、compare；每次新 scope 仍需授权和合法固定资源。默认没有执行开关只打印 prepared-only，不轮询。

这些结果支持压缩路径可行，但**性能取舍取决于 M、backend 和当前初始化边界**。固定 BM16 在较大 M 会重复消费权重/metadata，INT8 dot 布局、解包、FP64 epilogue 和 launch 数量均不同；本轮没有隔离各因素，不能把差异归因于单个重建操作，也不能将 C2−C1 称为独立 quantization 成本。建议下一轮先审查初始化成本分账与 agent 隔离，再决定是否做少量有假设的 kernel 改进；不直接启动 agent 或广泛调优。本轮 GPU 已停止，不实现 energy、leaderboard 或 8192² 扩展；等待 review。
