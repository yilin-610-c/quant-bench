> 早期设计资料。此处的接口、题卡或评分选项应结合原型版本阅读；当前执行链见[运行说明](../../benchmark/README.md)。

> 历史研究材料的派生副本；已调整路径并脱敏。原始文件和 hash 见 [来源索引](https://github.com/yilin-610-c/quant-bench/blob/archive/pre-cleanup/provenance/archives.md)。本文件不覆盖当前 contract 或新实验记录。

# 首个 C1/C2 pilot：实施优先级与风险

日期：2026-10-14。状态：**实施建议，等待人工 review；本轮不实现 runner**。

## 1. 建议人工批准的最小方向

建议采用 [最小架构](minimal_architecture_v0.1.md)：**薄的独立 harness + 显式 prepare/run/release + JSONL/artifacts**。两个 task adapter 共享获批的 weight semantics，C2 保留 runtime A8 quantization；agent orchestration 与 energy instrumentation 均留在外部。

权衡是我们需要自行验证 oracle、计时与内存口径，但可避免为两个仍在 freeze 阶段的任务改造一整套框架。SOL/FlashInfer 的数据组织、错误分类、builder/worker/timing 片段是可复用资源，采用前须逐项审查；不把其默认 tolerance、cold-cache 或评分策略直接带入本项目。详见 [framework comparison](infrastructure_options.md)。

## 2. 分阶段优先级

| 优先级 | 需要的组件/决定 | 完成标准 | 当前授权状态 |
|---|---|---|---|
| P0：runner 之前 | 人工 review 本设计；批准 contract S1–S5、首批 fixtures/workload、checker policy；选一次 exploration 的 runtime profile | identity/hash 与审批状态明确，未决项不靠默认补齐 | 本轮仅提出，等待人工 |
| P1：先建立可信 correctness | task/ABI adapter、合法输入 generator/validator、独立 oracle、输出/只读检查、C1/C2 pairing | 手算见证与边界条件可验证；oracle/fixture 错误不归罪于 candidate | 未实现 |
| P1：候选生命周期 | artifact loader、prepare/run/release、context key、失败阶段/清理 | 任意多 kernel flow 可调用；X-dependent 工作留在 run；fixed W 变更导致重新准备 | 未实现 |
| P1：记录先于评分 | versioned record、raw logs/artifacts、失败/未测状态、环境/profile 身份 | 缺失不是 0；contract 或 profile 更改可追溯 | 仅 schema 草案 |
| P2：开始性能 exploration 前 | prepare/first-run/steady-state timing、独立 memory observation、measurement method 身份 | setup 不被 warmup 吞掉；完整 flow 计时；persistent/peak 值有 coverage | 未实现、未运行 |
| P2：baseline | 独立、满足同 contract 的可解释性能 baseline | 同 workload、环境和生命周期口径；oracle 不自动充当优化 baseline | 未选择 |
| 后置 | 能耗 provider 接入 | 由负责成员提供方法与证据，通过预留 record 接口接入 | 本轮不实现 instrumentation |
| 后置 | agent search-cost metadata / orchestration | 搜索预算与尝试记录独立于单次 evaluator | 不运行 agent |
| 后置 | 多语言 builder、强 sandbox、分布式调度、正式聚合/leaderboard、完整状态任务接口 | 由真实需求触发单独设计 | 首 pilot 不做 |

P1/P2 是后续工作顺序，不是本轮自动开始的授权。正式 correctness 判定依赖数值规则获批；性能 exploration 至少要有一次明确 profile，不要求为了 exploration 先决定永久 score、memory cap 或全部 workload 集合。

## 3. 具体复用边界

| 组件 | 可以复用什么 | 首轮需自行保留什么 |
|---|---|---|
| Definition/Workload/Solution | SOL/FlashInfer 的 spec/instance/artifact 分离；JSONL 与 source identity | contract approval/hash、weight fixture/lifecycle identity、C1/C2 pairing |
| 输入 | SOL custom input descriptor 思路、FlashInfer safetensors 方式 | actual-r INT8 合法域、量化边界/负值/zero cases 的生成与独立验证 |
| Correctness | shape/dtype/nonfinite/error-stat 结构；ATReX 输入 mutation diagnostics | 冻结 quantizer/oracle、真正需要检查的写集合、待批准 tolerance；不能让通用 float cast 掩盖 exact 外部表示差异 |
| Worker | FlashInfer/ATReX subprocess、timeout、阶段错误和恢复结构 | 固定 W prepare context 与它的成本；persistent worker 不能冒充 prepared W |
| Timing | 经审查的 event/CUPTI measurement primitives 与 sample 记录 | 完整多 kernel/多流完成边界、setup/first-run、实际 method/fallback、cache/profile 的显式选择 |
| Result | upstream trace 的 definition/solution/workload/evaluation 关联 | 分开的数值/资源/测量状态、nullable metrics、setup/memory/energy/search 字段 |
| Aggregation | KernelBench 的明确分母思想，SOL headroom 作为未来研究参照 | 自己的 workload coverage 与 baseline 身份；首轮不套用任何 unified score |

复用实现前记录许可证/NOTICE、upstream commit、local patch 和依赖版本。源码比较已完成，不等于兼容性验证已完成；本轮没有安装或执行这些组件。

## 4. 主要风险及最小应对

| 风险 | 会产生的错误结论 | 最小应对提案 |
|---|---|---|
| fixed-W expansion 在 import/首 run/warmup 中发生 | 认为低比特 reconstruction 在线免费 | 追踪 W-ready→prepare→first-run→steady-state；任何 W-dependent work 有归属，记录 storage 和 lazy-init |
| 只计最终 GEMM | C2 activation quantization/conversion 被省略 | timed boundary 覆盖本次 X-dependent 完整 flow，多 kernel 合法但不能漏计 |
| 编译/设备初始化与 prepare 混合 | 难以解释成本归因或重复收费 | build、prepare、first-run 分列；注明包括/排除项，wall 与 GPU 视角不相加 |
| candidate 用 bytes 声明代替实际内存 | 在未观测 allocator 上藏 expansion | 声明与观测分列、记录 coverage；不能据部分证据强制/证明完整 memory cap |
| workspace 长期存活却不算 persistent | 低估每个 prepared context 的占用 | 按 allocation 生命周期分类，retained scratch 计 persistent，views 去重 |
| 从峰值减期末值估算临时内存 | 使用不同阶段/口径得到假峰值 | 同步阶段边界、保持同一 allocator/scope；不可靠时字段 not_measured |
| oracle 与计时共占 GPU | candidate 因 reference memory/cache 污染显得慢或 OOM | 预生成/移走 oracle artifacts；独立 measurement phase 和受控输入 |
| exact target 的 reference 被普通浮点 matmul 替代 | 双方共享 rounding/overflow bug，却都“通过” | 依据获批数学定义设计 oracle，手算与独立边界验证；reference failure 单列 |
| C2 fixture 给入已量化 X 或始终可精确量化的值 | bypass A8 也能过 | 保留量化敏感 fixtures，与 C1 pairing 同时验证 |
| 默认容差/shape 从框架悄悄进入 | architecture 实际替人 freeze contract | 必填 policy references；缺少批准则 blocked |
| 比较协议不一致或发生 silent fallback | speedup 反映 cache/graph/method 差异 | protocol hash 包含实际方法与边界；不匹配不自动计算可比 speedup |
| fixed W 数值变化但只按 shape 命中 cache | 返回错误权重结果或省掉应付 setup | context key 包含 W content hash 与 specialization；跨值重新准备 |
| 同一调用的后台 stream 未完成 | 时间偏低、错误延后出现 | 规定可观测 completion boundary；异步 work 不得逃出计时区 |
| 只聚合正确/更快样本 | 有大量失败的候选看起来最佳 | 全部预定 workload coverage、失败类别保留；conditional aggregate 明确命名 |
| 能耗空字段写 0 或 TDP 估算混入实测 | 获得虚假能耗优势 | not_measured+null；provider/method/scope 显式记录，不在本任务补测 |
| 把 worker 隔离称为安全 sandbox | 对未来不可信 agent 提交过度承诺 | 首轮限制为受控研究执行；agent 阶段另行设计权限/进程/文件边界 |

**数值正确与 runtime compliance 必须分开。** 一个提前展开 W 的候选可能完全符合 C1/C2 数学语义；是否违背 memory policy 取决于将来真正批准的政策及观测证据。相反，低内存或快的候选也可能漏掉 group zero correction。当前 R1/R2 未定，不能用“QServe 没这么实现”判错。

## 5. 后续实现应具备的最小验证，而非本轮实验

获准实现后，先用少量人工受控候选验证 harness：合法实现、wrong group index、missing zero、C2 bypass A8、只读输入被修改、prepare/run 异常、timeout 与未测 metric。正确候选先通过；不能通过放宽 tolerance 来让基础设施自测成功。

生命周期验证需要一个已知固定 W 预处理的受控候选：setup 时间可见，私有 storage 可见，换 activation 不重复错误使用旧值，换 W 重新准备。完整 flow 的计时验证要能发现漏掉前置 quantization、异步完成和 workspace 初始化的情形。这里定义的是将来验收所需证据，不写 kernel、不运行性能实验。

memory 校验先建立可追踪 allocation 的有限可信范围。若跨 allocator 完整计量难以实现，首轮可以诚实报告局部观测与资源政策未评估；不能用不可靠总量执法。energy 的正确性/校准验证由负责成员另做。

## 6. 人工 review 决策清单

1. 是否采用薄 harness 而暂不整体依赖 SOL/FlashInfer？
2. 是否采用三操作生命周期与建议 DPS adapter，并将语义与接口版本分开？
3. 是否接受 correctness、runtime compliance、measurement validity 分开，以及缺失 metric 显式 null？
4. 哪些 contract S1–S5 和一次 exploration 的 checker/workload/profile 可批准进入实现？本轮没有替人选择。
5. 是否以 R-lifecycle 分项报告作为第一轮产出，暂不建立统一 score、leaderboard 或 agent orchestration？

建议批准前 1–3、5 的方向，再逐项确认第 4 项的具体实验政策。五份文件构成本轮全部交付；[semantic contract](../../contracts/c1_c2_semantic_contract_v0.1.md) 保持原样，energy 只预留接口，等待人工 review 后再实现 runner。
