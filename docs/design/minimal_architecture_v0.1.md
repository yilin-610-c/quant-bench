> 早期设计资料。此处的接口、题卡或评分选项应结合原型版本阅读；当前执行链见[运行说明](../../benchmark/README.md)。

> 历史研究材料的派生副本；已调整路径并脱敏。原始文件和 hash 见 [来源索引](https://github.com/yilin-610-c/quant-bench/blob/archive/pre-cleanup/provenance/archives.md)。本文件不覆盖当前 contract 或新实验记录。

# C1/C2 最小评测架构 v0.1

日期：2026-10-14。状态：**PROPOSAL，未授权实现**。所有接口是设计草案，不是新冻结的 runtime policy。

## 1. 最小范围与 authority

采用 [基础设施比较](infrastructure_options.md) 中的薄 harness 方案：两个 task adapters、一个 candidate 生命周期、一个顺序 evaluation driver、一套 metric/result 记录。agent orchestration 在 harness 外部，首版输入直接是人工提供的 candidate artifact。

[Semantic Contract v0.1](../../contracts/c1_c2_semantic_contract_v0.1.md) 是语义草案来源，**S1–S5 仍待批准**。本设计只引用其版本与 hash，不复制一份可悄悄偏离的 quantizer。正式 evaluation 必须绑定人工批准的 contract、workload manifest 和 correctness policy；缺项应报 `blocked`，不得采用上游默认 tolerance。

本文读取时 contract SHA256：`aa47cc6c068a4390335edd27f4addaa221de115373cf4f981c321fd3572125a3`。这是文件内容标识，不代表已冻结；格式编辑也会改变 hash，语义版本与内容 hash 必须同时保存。

## 2. 结构：只做首 pilot 必需的几个模块

| 逻辑模块 | 责任 | 刻意保留的边界 |
|---|---|---|
| Task spec / C1、C2 adapter | contract reference、ABI、合法域、input recipes、oracle/checker binding | 不设计通用 task DSL；不选择 workload shapes |
| Candidate manifest + loader | candidate ID/source hash、build 信息、prepare/run/release 符号 | 不管理 agent 搜索，不自动安装依赖 |
| Evaluation worker | build/load、prepare、run、阶段状态、超时和清理 | 首版可顺序执行；不做集群 scheduler |
| Correctness adapter | 输入独立验证、oracle、输出/只读输入检查、故障归因 | oracle 与 candidate 隔离；不强制返回内部 A/r |
| Metric helpers | prepare/run 计时、内存快照与观测覆盖率 | 记录方法和边界；energy 只保留数据接口 |
| Result writer | 一次尝试一条 JSONL、samples/logs/artifacts 关联 | 不做数据库服务或 leaderboard |

这些是职责边界，可以只有少量文件，不要求每项一个类、插件或独立进程。只有 candidate worker 需要执行隔离；oracle artifacts 可以由 harness 管理。

```mermaid
flowchart LR
  T[Task + approved contract] --> I[Fixtures + input validation]
  I --> O[Independent oracle]
  C[Candidate artifact] --> W[Isolated evaluation worker]
  I --> W
  W --> P[Prepare fixed weights]
  P --> R[Run complete GPU flow]
  R --> V[Correctness gate]
  O --> V
  V --> M[Latency and memory observation]
  M --> J[JSONL + artifacts]
  V --> J
  E[Optional external energy record] -.-> J
  A[Optional external agent metadata] -.-> J
```

图是逻辑依赖，不要求在同一个已被 correctness/warmup 污染的实例上测 setup。具体阶段实例隔离见下文。

## 3. Task spec 与 workload representation

Task spec 最少持有 `task_id`（C1/C2）、contract version/status/hash、ABI reference、oracle/checker revision，以及输入/输出名称。性能 baseline 是另外一个 artifact，不能把最易编写的 oracle 自动升级为性能参照。

Workload manifest 的一个逻辑实例包含：

- workload ID 与内容 hash；M/N/K、已批准 G=128；dtype/layout 使用获批 ABI；small-M/larger-M 可作标签，具体阈值与集合保持未定。
- fixed-weight fixture ID/hash、generation recipe/version、weight seed；activation recipe/version 与独立 seed。
- paired C1/C2 的 pair ID：W 完全相同，C1 的 A/sA 由所绑定 quantizer 从配对 X 生成。
- correctness cases 与 performance cases 的引用；前者可有定向边界例，后者不默认为同一套值或分布。
- 实际 experiment 使用的 protocol profile、correctness policy 和 baseline references；本轮只有待填项。

单独的 shape 不是 workload 身份。相同 M/N/K 但不同 weight values、quantizer、准备范围或 input recipe 必须能区分。seed 也不保证跨框架/版本字节一致；需记录 RNG 算法/版本与最终 fixture hash，必要时保留输入 artifact。

## 4. Candidate prepare/run/release 接口提案

以下为接口记号，不是 runnable code，也不冻结具体 Python/C++ API：

| 操作 | 参数与结果 | 约束 |
|---|---|---|
| load/build | candidate artifact + environment → executable module | 单列 import/JIT/build 成本及 cache 状态，不能藏 W-dependent preprocessing |
| prepare | canonical fixed W + 允许的静态 workload 描述 → opaque prepared context + allocation inventory | 不接收本次或未来的 X/A/sA 值；可以多 kernel、重排/packing、私有 layout |
| run C1 | context + 当前 A/sA + 输出 Y → 完成该次 linear | 候选内部可多 kernel、workspace、合法 split/fusion；不要求 r materialization |
| run C2 | context + 当前 X + 输出 Y → 完成 quantization 与 linear | 当前 X-dependent quantization/conversion 必须在本次 flow 内 |
| release | context → 释放候选持有资源 | 成功/失败均清理；driver 可通过终止 worker 回收异常状态 |

推荐首版采用 caller 提供 Y 的 DPS 形式，方便统一输出分配边界；这是 **接口提案**，不是 semantic ABI 修改。run 也可经薄 adapter 接受返回 tensor 的候选，但必须记录输出分配是否计时，不能让两种模式获得不同隐藏福利。

context 可以持有 prepared weight 和 reusable scratch storage。即使 scratch 中的 activation 内容不跨调用使用，**只要 storage 跨调用存活，就属于 persistent allocation**，不可因命名为 workspace 而从持久内存账本消失。每调用必要的 scratch 清零/初始化属于 run。

prepare 的 key 至少包含 candidate/build、W 的值和 shape、ABI/contract、设备及所有影响准备的静态 specialization。若允许按 M 准备，须把 M 纳入 key 并重新收费；不能把某个 shape 的 setup 复用到不同准备范围却省略记录。是否允许这类 specialization 由后续 protocol 决定。

不限制 kernel 数量。候选可在实现层使用多个 stream，但测量必须覆盖全部 work 和依赖。建议首版提供明确的 completion boundary（所有内部流回接计时流或由完整设备同步包围）；具体 stream 规则待 protocol review，不复制 SOL 的策略为本项目新限制。

## 5. 输入生成、合法性与 oracle

先生成并验证 fixture，再交给 candidate。input validator 是独立于 candidate 的 harness 组件，不接受 candidate 的“输入合法”声明作为证据。

- W4 生成必须尊重冻结后的实际 `r=b(q-z)` signed INT8 约束；可从每组合法 code 集合采样或使用定向 fixtures。不能把越界 r 饱和到 INT8 来修复输入。
- 生成器与 validator 分开表达条件；无效 fixture 属于 `invalid_input`，不记为候选 numerical failure。验证所有 weight 元素，不只验证被非零 activation 使用的位置。
- C2 quantizer 的 scale、rounding、零行与 dtype 只能来自获批 S1/S2；C1 是否允许更宽 representation 域由 S4 决定，不能在 harness 暗中收窄。
- C1/C2 oracle 共用 weight 解码与 mathematical target 的规范，但需独立于 candidate 实现。正式 oracle 设计须防 INT32 overflow、浮点乘法的提前舍入、rounding tie 和 underflow 误判；不能仅凭“FP64 很准”断言等价于精确 oracle。
- correctness 覆盖 group index、zero correction、A8 bypass、量化 tie/zero row、不同 scale 广播和输入不被修改。对成对输入验证同一 target；不要求 candidate materialize 内部 representation。

reference 输出及验证所需副本不应与 candidate 共享可写 buffer。计时阶段应移走或隔离 oracle 的 GPU allocation，避免它改变候选的可用内存、cache 或 OOM 情况。测试输入的物理拷贝、输出预分配与 H2D 的成本归属必须写入 protocol；candidate 自己的每调用转换不能伪装成 fixture 生成。

## 6. Evaluation 生命周期

建议一次 evaluation record 对应 **candidate × task × workload × protocol × repetition**；同一 fixed-W setup 的复用范围用 lifecycle ID 关联。

1. **Preflight**：验证版本/审批状态、环境兼容性、输入与 candidate artifact；未冻结政策产生 blocked/draft record，不产生正式 pass。
2. **Oracle/correctness phase**：在隔离的 candidate context 上 prepare、使用多个当前输入 run、检查输出与输入只读条件；oracle 出错要区别于 candidate 出错。
3. **Measurement phase**：用新的 context，显式测量 prepare，并分别观测首调用与 steady-state flow。记录 build cache、lazy init、warmup 及 autotune 的发生位置；具体重复次数、cache policy、graph policy 保持未定。
4. **Memory phase**：如 instrumentation 会干扰 latency，可用匹配的独立 repetition 测量内存，记录同一 artifact/workload/protocol 与 measurement mode。不要将不同运行的数据伪称同时测得。
5. **Finalize**：保留失败阶段、已获得的合法诊断数据和原始 logs/samples；清理 context/worker，原子写出结果。

如果采用新的 measurement context，应在它的测量前后进行不计入 latency 的输出 spot check；诊断/check 的调用与正式 workload 次数分开记账。若 lazy preprocessing 只在 warmup 首次出现，应重新分类并记录其成本，或把相应 first-run 成本单列；不得让它消失在 discarded warmup 中。

顺序执行、一候选一受控 subprocess 是建议起点。它能隔离异常、全局 cache 和污染，但 **不是对恶意提交的安全 sandbox 保证**。完整 agent/不可信代码隔离后续另做；首轮不引入服务或调度平台。

## 7. Latency：支持口径，不替人选择口径

| 可记录量 | 定义与适用性 | 不能混淆的地方 |
|---|---|---|
| build/load wall time | 含实际发生的 import/JIT/build；记录 cache hit/miss | 不等于 fixed-W prepare；是否摊销待决定 |
| prepare wall time | 从 W-ready 边界进入 prepare，到其全部 CPU/GPU 工作完成 | 要等待异步 GPU 工作；不能只计 host enqueue |
| prepare GPU time | prepare 的 GPU 部分，方法另记 | 不能与 prepare wall 相加，二者可能重叠 |
| first-run latency | 新 context 第一次完整 run | 揭示 lazy init；不直接混为 steady-state median |
| run GPU flow latency | 一次调用所有所需 GPU work 的完成跨度 | 不是最后一个 kernel 的耗时，也不是有重叠 kernel duration 之和 |
| run wall latency | 从 host 调用到结果可用 | 包含 host launch/同步影响，与 GPU span 不互换 |

建议 future exploration 同时保留 GPU flow 与 synchronized wall 的可比记录，优先保证 measurement boundary 可解释。选择 CUDA events、CUPTI、是否 graph capture、暖/冷 cache、warmup/iters、summary statistic、是否 include H2D/output allocation，全部放进显式 protocol profile，**本轮不给默认数值**。

任何 backend fallback 都要记录实际 method；不允许不同方法的结果共享一个看似相同的 protocol ID。外部 GPU 负载、MIG、频率/power 状态和 measurement perturbation 是环境证据，不把“目标是 H100”写成实测环境。

## 8. Persistent / temporary memory accounting

至少保留以下不同口径，缺少可信观测的字段标 not_measured：

| 字段 | 推荐定义 |
|---|---|
| canonical weight bytes | 外部 qW/b/z/sW storage，按获批 ABI 与实际 fixture 计算 |
| persistent extra device bytes | 相对 harness-owned canonical inputs/outputs，候选跨调用持有的独立 device storage：私有权重、expanded W、reusable scratch、其他缓存 |
| peak candidate device live bytes | 在 prepare 或 run phase 中候选同时存活的 storage 峰值，分别记录；包括该时刻 persistent 与 transient |
| peak transient workspace bytes | 本次 phase 临时且不会跨调用存活的 storage 峰值；与 retained scratch 分开；不能仅用全程峰值减一个事后 persistent 值猜测 |
| allocator allocated / reserved peaks | 实际 allocator 的观测量，标签中注明 PyTorch 或其他 provider；不把 reserved 当作 live payload |
| process/device observation | 额外诊断，含 runtime/context/其他 allocator，可能有采样遗漏；不能混称精确 candidate bytes |

candidate inventory 记录用途、owner、唯一 allocation identity、实际 storage bytes、生命周期与 host/device/pinned 所在位置；共享 storage/views 去重。声明值只是 declared evidence，allocator/profiler 观测另记。host 或 pinned staging 若出现，也应单列，不能从“只报 GPU bytes”推断其免费。

PyTorch allocator 统计通常不能覆盖直接 CUDA 分配、部分库内部分配或采样间的短寿命 allocation。报告 `coverage` 与 `untracked_allocators`；无法观测全部分配时，数值可作局部测量，但不能标为完整资源合规。没有 cap 不代表没有 memory 成本；有 cap 也不代表仅凭 candidate inventory 就能执法。

例如 fixed-W INT8 expansion 可能数值正确、运行更快、persistent bytes 更大。其是否允许仍是 contract 的 R1/R2 OPEN 项；本架构只确保成本可见，不自行禁止或批准。

## 9. Energy 与 agent 的最小扩展点

**只预留 energy record 接口，不实现测量。** evaluator 将来可向外部 measurement provider 提供 record/lifecycle/trial ID、phase 名称和约定测量区间；provider 返回 versioned metric record。接口字段包含 J 单位、setup/run 范围、方法/设备/覆盖范围、样本 artifact、次数与 normalized quantity、uncertainty/validity，以及是否在独立重复中采集。

采样频率、传感器、功耗积分、idle subtraction 等由 energy 负责人决定；本轮不指定算法，不把 TDP×latency 当作 energy。没有 provider 时显式 `not_measured`，energy 缺失不影响已完成的 numerical correctness。

agent 只作为外部 metadata：search ID、attempt ID、生成者/model/toolchain 标识、已观测的 token/wall/GPU search 成本和日志引用。harness 不调用模型、不选择候选、不管理 retry/search budget。

## 10. 结果与实施前 gate

结果按 [schema 提案](result_schema_v0.1.md) 保存；[评分文档](scoring_options.md) 只消费结果，不反向改变 evaluator 行为。保留 numerical correctness、runtime compliance 和 measurement validity 三个状态，失败不被成功样本汇总覆盖。

首版开始执行前至少需人工批准：contract S1–S5、首批 fixtures/workloads、数值 checker policy、一次具体 exploration 的 prepare/timing/memory profile。统一评分、energy instrumentation、agent 协议可后置；不因这些后置项未定而设计大型框架。当前交付至此停止，等待 review 后再实现。
