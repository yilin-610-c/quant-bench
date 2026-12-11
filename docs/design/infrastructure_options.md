> 早期设计资料。此处的接口、题卡或评分选项应结合原型版本阅读；当前执行链见[运行说明](../../benchmark/README.md)。

> 历史研究材料的派生副本；已调整路径并脱敏。原始文件和 hash 见 [来源索引](https://github.com/yilin-610-c/quant-bench/blob/archive/pre-cleanup/provenance/archives.md)。本文件不覆盖当前 contract 或新实验记录。

# 首个 C1/C2 pilot 的基础设施选项

日期：2026-10-14。状态：设计研究 / 待人工 review。本文没有修改或冻结 [Semantic Contract v0.1](../../contracts/c1_c2_semantic_contract_v0.1.md)。

## 1. 建议与研究边界

**建议首 pilot 使用一个小型独立 evaluation harness，借鉴现有框架的数据组织，并有选择地复用组件。暂不 fork 一个完整 benchmark 平台。** 核心理由是 C1/C2 需要显式记录 fixed-W prepare、持久存储与完整 run flow，而这些不能通过给现有单一 entrypoint 外包一层计时器就可靠表达。

这不是断言现有框架不能承载 C1/C2：两种重点框架的 callable 都可以启动多个 kernels。我们的适配成本主要来自生命周期、合法输入生成、数值 oracle、资源口径和未测量值的表示。若后续任务数量增多，FlashInfer-Bench 的 evaluator/runner 扩展路线值得重新评估。

本轮只查已调研框架中的相关路径，不做领域 survey。没有安装框架、编译候选、连接 HPC 或运行 GPU；可复用性判断是源码审查所得，未完成 H100 集成验证。

相关交付：[最小架构](minimal_architecture_v0.1.md)、[评分选项](scoring_options.md)、[结果 schema](result_schema_v0.1.md)、[实施优先级](implementation_priorities.md)。

## 2. 证据版本与可追溯性

以下固定版本来自本地 `benchmark_audit/sources/manifests/`。本轮直接检查核心源码；下列核心证据文件的 SHA256 与 manifest 一致。版本范围仅限这些快照，不声称覆盖最新 upstream 行为。

| 框架 | 固定 repository / commit | 本轮重点 |
|---|---|---|
| SOL-ExecBench | `NVIDIA/SOL-ExecBench` / `a9fa0804c793d438e70850c33fe34426e66d53dd` | definition/workload/solution/trace 文档、correctness、timing、SOL score |
| FlashInfer-Bench | `flashinfer-ai/flashinfer-bench` / `15618a67e8d7b7f49ca61b5ba3b9f26a876d0bee` | data schemas、DefaultEvaluator、timing、PersistentRunner、win@p 示例 |
| KernelBench | `ScalingIntelligence/KernelBench` / `423217d9fda91e0c2d67e4a43bf62f96f6d104f1` | ModelNew 初始化/forward 计时边界、结果字段、score 函数 |
| ATReX-Bench | `alibaba/atrex-bench` / `22d6a57b98ebb45c8db76e98815158d820c1dca3` | staged evaluation、mutation correctness、artifact 和失败结果组织 |

SOL 的上述 **framework commit** 与前轮使用的 HF **dataset revision `63699402f003496acc3af4eb534a5304a8ac1ea9`** 是不同对象，不可互换。

证据标记：**[S]** 固定源码/文档可直接支持；**[I]** 适配推断；**[P]** 本项目提案，待 review。没有发现某接口时，只表述“所查路径未提供”，不推断整个生态没有此能力。

## 3. SOL-ExecBench

| 方面 | 源码观察 [S] | 对 C1/C2 的适配判断 [I] |
|---|---|---|
| Task / workload | Definition 包含 axes、I/O、reference；支持 const/var/expr axes。Workload JSONL 存 axes、inputs、tolerance；输入可为 random/scalar/safetensors/custom。[S1]、[S2] | 适合表达形状与 canonical 输入；需要自定义合法 W4 generator，不能各自随机生成 q/b/z 后假设 r 合法 |
| Candidate | Solution 存源文件、build spec、entrypoint；DPS 支持输出参数。entrypoint 的代码不限于一个 kernel。[S3] | 可容纳多 kernel linear；fixed-W handle 不能直接冒充 external ABI tensor |
| Oracle / correctness | 使用 reference；数值检查含非有限值、matched ratio、可选最大绝对误差 cap。[S4] | checker 的比较思路可借鉴，但不能继承其 tolerance 默认值；reference 也不能取代冻结 contract 的 authority |
| Timing | `time_runnable` 默认 CUPTI/median，可选 CUDA events；allocator/input cloning 的 setup 不计入调用计时。[S5] | 该 setup 是计时器内部准备，不等于我们的 candidate weight prepare；必须分名、分账 |
| 多 kernel 时间 | 所查 CUPTI 路径发现一次调用的 activity 序列，计时为选中序列最早 start 到最晚 end；活动种类包含 kernel、memcpy、memset。[S5] | 是一次调用的 GPU activity span，不是单一 GEMM kernel time，也不是简单把每个 kernel duration 相加；序列变化的合法候选仍需适配验证 |
| Prepare / persistent | 所查 Solution/Trace 没有我们需要的独立 weight-prepare time、prepared bytes 和 R-lifecycle 字段。[S3]、[S6] | 用第一次调用或模块全局缓存做 prepare 会混入 warmup，并隐藏成本；需改 evaluator/result 或外接生命周期层 |
| 结果 / reproducibility | Trace 关联 definition、solution、workload、evaluation/environment，支持分类型失败。[S6] | 可借鉴身份和 artifact 关联，但需要补 content hashes、protocol revision、memory/energy 状态 |
| Score | `sol_score.py` 使用候选时间、优化 baseline 时间和理论 SOL 时间的锚定公式。[S7] | 当前没有本 task 的 H100 SOL 模型与认可 baseline，不适合直接采用 |

计时源码与文档措辞可能存在层级差异：Trace 文档称 mean，`time_runnable` 的默认汇总是 median。新结果必须记录实际 estimator 和原始 samples，不能只复制字段名称。SOL 的硬件/软件默认环境也不是本项目 H100 环境的已验证兼容性结论。

## 4. FlashInfer-Bench

| 方面 | 源码观察 [S] | 对 C1/C2 的适配判断 [I] |
|---|---|---|
| Task / workload | Definition 包含 const/var axes、TensorSpec、reference 和 constraints；Workload 含 axes、uuid、random/scalar/safetensors inputs。[F1]、[F2] | 在所查 schema 中没有 SOL 那样的 custom input descriptor；合法 W4 可用 safetensors fixture 或定制生成/evaluator 路径承载 |
| Candidate | Solution/BuildSpec 提供 entrypoint、多源文件、语言/依赖、DPS 或 value-returning；有 source hash。[F3] | callable 可执行多 kernels；选择整个框架会同时带入 builder 和依赖约定 |
| Oracle | DefaultEvaluator 构建 reference runnable，保存 trials 的输入/输出，可选 profile baseline。[F4] | 可复用 evaluator 分层思路；我们的 correctness oracle 与性能 baseline 应明确拆开 |
| Correctness | DefaultEvaluator 检查输出 shape/dtype、nonfinite、数值误差；LowBitEvaluator 按 `moe_fp8_block_scale` 名称匹配。[F4]、[F8] | “LowBitEvaluator”不是任意低比特 contract 的正确性保证；C1/C2 仍需自己的冻结规则与输入覆盖 |
| Timing | 包装器调用 `flashinfer.testing.bench_gpu_time_with_cupti`，传 `cold_l2_cache=True`、`use_cuda_graph=False`，取 median。[F5] | 这些默认值不能直接继承；fallback 和 activity 口径还依赖实际安装的 flashinfer-python 版本，需另行 pin/验证 |
| PersistentRunner | 复用每设备 subprocess、baseline handles 和编译结果，并管理 worker health。[F6] | **persistent worker 不等于 prepared weight state**；仍需显式 prepare/run/release 与资源计量 |
| Trace | Evaluation 包含 status、correctness、performance、environment；Performance 某些字段默认 0。[F7] | 可保留组织方式；未 profile baseline 时 DefaultEvaluator 置 0，迁移到我们 schema 必须转换为 not_measured，不能解释成零延迟 |
| Aggregation | `examples/win_at_p.py` 是示例脚本：按 author/workload 取最小时间；缺指定 baseline 可退到最快解；分母取可用组。[F9] | 不能把这些方便统计的默认行为当成我们的固定 benchmark policy，否则有幸存者偏差和 baseline 漂移 |

这是较合适的后续整框架扩展方向：保留 Definition/Workload/Solution，定制 evaluator 与 runner 生命周期，并外接完整结果记录。但如果为两个 pilot 引入 evaluator registry、服务 API、tracing/apply、builder 全套，会增加首轮调试范围。其声明依赖包括 PyTorch 与 FlashInfer；本轮未验证环境能否直接满足。[F10]

## 5. 其他已调研框架的有限对照

**KernelBench。** `ModelNew(*init_inputs)` 初始化与后续 model callable 计时分开，适合表达“构建对象后多次 forward”的结构；但不能因此认为固定权重准备已被收费。其结果使用 `runtime=-1.0` 等 sentinel，本项目应改用显式缺失状态。评分源码同时提供 correct-only geometric mean、correct-and-faster-only mean 与 fast_p：前两者的样本筛选不能无说明地用于比较覆盖率不同的候选。[K1]、[K2]

**ATReX-Bench。** staged correctness/performance、独立 subprocess 返回结构化失败、按 case 保存 input artifact，以及 declared/unexpected mutation 的结果字段值得借鉴。C1/C2 首版只需检查输出和只读输入，无须现在引入完整 stateful task 系统。它的 ABBA 等性能选项可作为未来 protocol 比较项，不在此采用其具体默认参数。[A1]、[A2]

前轮 [本地单任务审计协议](https://github.com/yilin-610-c/quant-bench/blob/archive/pre-cleanup/provenance/archives.md) 还提供一个直接经验：skipped、未运行、环境错误不能被汇总成 correctness passed；返回值正确也不能证明 mutation/write-set 合规。这是有限单任务经验，不是对框架整体的漏洞断言。

## 6. 复用与独立 harness 的可行性比较

| 方案 | 能直接借用 | 必须新增或适配 | 主要代价 | 首 pilot 判断 |
|---|---|---|---|---|
| 整体采用 SOL | 数据包、build/execute、correctness、timing、trace | weight lifecycle、memory/energy 记录、我们的 oracle 和输入、去除默认 score 假设 | 框架政策/依赖与研究政策耦合，改动面较广 | 可行，但当前不是最小路径 |
| 整体采用 FlashInfer-Bench | 数据 schema、builder、evaluator/runner、trace | prepare lifecycle、合法 fixtures、资源账本和结果扩展 | 外部计时依赖与 persistent worker 状态需一起审计 | 中期备选 |
| 独立薄 harness，少量组件复用 | JSONL/manifest 思路、错误统计结构、隔离/计时组件的已审查片段 | task adapter、prepare/run driver、metric/result writer | 我们承担 timing/oracle 验证和维护责任 | **推荐**，范围严格限制在 C1/C2 |
| 从零做通用 benchmark 平台 | 无 | task DSL、插件系统、服务、排行榜、agent orchestration 等 | 很难证明首 pilot 需要这些抽象 | 暂不做 |

建议立即借鉴数据结构与 protocol 思路；源码复用应等 runner 获准后逐函数进行，记录 upstream commit、许可证/NOTICE、local patch 和验证结果。**本轮没有复制任何 upstream 执行代码。** 尤其不建议直接导入一个 timing helper，然后默认其 setup、cache、stream、allocator 和统计口径与我们相同。

若未来出现多语言构建维护负担、多个已冻结任务、部署替换需求，再比较完整 framework adapter；当前不要为可能的迁移预建抽象层。保留清晰的 candidate manifest 和结果 export 已足够。

## 7. 核心证据定位

以下链接均固定 commit。文内 [S]/[F]/[K]/[A] 对应所读路径，不要求读者接受卡片总结来代替源码。

[S1]: https://github.com/NVIDIA/SOL-ExecBench/blob/a9fa0804c793d438e70850c33fe34426e66d53dd/docs/definition.md
[S2]: https://github.com/NVIDIA/SOL-ExecBench/blob/a9fa0804c793d438e70850c33fe34426e66d53dd/docs/workload.md
[S3]: https://github.com/NVIDIA/SOL-ExecBench/blob/a9fa0804c793d438e70850c33fe34426e66d53dd/docs/solution.md
[S4]: https://github.com/NVIDIA/SOL-ExecBench/blob/a9fa0804c793d438e70850c33fe34426e66d53dd/src/sol_execbench/core/bench/correctness.py
[S5]: https://github.com/NVIDIA/SOL-ExecBench/blob/a9fa0804c793d438e70850c33fe34426e66d53dd/src/sol_execbench/core/bench/timing.py#L112-L360
[S6]: https://github.com/NVIDIA/SOL-ExecBench/blob/a9fa0804c793d438e70850c33fe34426e66d53dd/docs/trace.md
[S7]: https://github.com/NVIDIA/SOL-ExecBench/blob/a9fa0804c793d438e70850c33fe34426e66d53dd/src/sol_execbench/sol_score.py
[F1]: https://github.com/flashinfer-ai/flashinfer-bench/blob/15618a67e8d7b7f49ca61b5ba3b9f26a876d0bee/flashinfer_bench/data/definition.py
[F2]: https://github.com/flashinfer-ai/flashinfer-bench/blob/15618a67e8d7b7f49ca61b5ba3b9f26a876d0bee/flashinfer_bench/data/workload.py
[F3]: https://github.com/flashinfer-ai/flashinfer-bench/blob/15618a67e8d7b7f49ca61b5ba3b9f26a876d0bee/flashinfer_bench/data/solution.py
[F4]: https://github.com/flashinfer-ai/flashinfer-bench/blob/15618a67e8d7b7f49ca61b5ba3b9f26a876d0bee/flashinfer_bench/bench/evaluators/default.py
[F5]: https://github.com/flashinfer-ai/flashinfer-bench/blob/15618a67e8d7b7f49ca61b5ba3b9f26a876d0bee/flashinfer_bench/bench/timing.py
[F6]: https://github.com/flashinfer-ai/flashinfer-bench/blob/15618a67e8d7b7f49ca61b5ba3b9f26a876d0bee/flashinfer_bench/bench/runner/persistent_runner.py
[F7]: https://github.com/flashinfer-ai/flashinfer-bench/blob/15618a67e8d7b7f49ca61b5ba3b9f26a876d0bee/flashinfer_bench/data/trace.py
[F8]: https://github.com/flashinfer-ai/flashinfer-bench/blob/15618a67e8d7b7f49ca61b5ba3b9f26a876d0bee/flashinfer_bench/bench/evaluators/lowbit.py#L21-L42
[F9]: https://github.com/flashinfer-ai/flashinfer-bench/blob/15618a67e8d7b7f49ca61b5ba3b9f26a876d0bee/examples/win_at_p.py#L135-L205
[F10]: https://github.com/flashinfer-ai/flashinfer-bench/blob/15618a67e8d7b7f49ca61b5ba3b9f26a876d0bee/pyproject.toml
[K1]: https://github.com/ScalingIntelligence/KernelBench/blob/423217d9fda91e0c2d67e4a43bf62f96f6d104f1/src/kernelbench/eval.py
[K2]: https://github.com/ScalingIntelligence/KernelBench/blob/423217d9fda91e0c2d67e4a43bf62f96f6d104f1/src/kernelbench/score.py
[A1]: https://github.com/alibaba/atrex-bench/blob/22d6a57b98ebb45c8db76e98815158d820c1dca3/src/atrex_bench/eval/correctness.py
[A2]: https://github.com/alibaba/atrex-bench/blob/22d6a57b98ebb45c8db76e98815158d820c1dca3/docs/run_eval_cli_contract.md
