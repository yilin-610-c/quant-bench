> 早期设计资料。此处的接口、题卡或评分选项应结合原型版本阅读；当前执行链见[运行说明](../../benchmark/README.md)。

> 历史研究材料的派生副本；已调整路径并脱敏。原始文件和 hash 见 [来源索引](https://github.com/yilin-610-c/quant-bench/blob/archive/pre-cleanup/provenance/archives.md)。本文件不覆盖当前 contract 或新实验记录。

# C1/C2 评分与报告选项

日期：2026-10-14。状态：**比较方案，未冻结 score、workload、tolerance 或 runtime policy**。本轮不建设 leaderboard。

## 1. 首轮建议：有效性门与分项报告

先报告每个 workload 的 correctness、setup/run latency、persistent/peak memory、可选 energy；有合法配对 baseline 才计算 speedup。**correctness 是有效性门，性能/资源维度保持分列。** 不通过数值检查的结果不能因快而成为有效解；环境失败也不能伪装成 numerical failure。

建议保留三个独立结论：

| 结论 | 可回答的问题 | 不能替代什么 |
|---|---|---|
| numerical correctness | 是否满足所绑定冻结 contract 和 checker policy？ | 不证明没有隐蔽预处理、超内存或越过计时边界 |
| runtime compliance | 是否满足已明确的生命周期/资源/库等规则，证据覆盖是否足够？ | 没有冻结规则时不能声称全面合规；内存未观测也不是零内存 |
| measurement validity | 本次测量是否成功、边界一致、环境与方法可解释？ | 不能凭 correctness pass 假定所有性能数据有效 |

contract/tolerance 尚未批准时，只能产生 planned/blocked 或明确批准的 draft diagnostic 记录，不作正式 correctness pass。任何通用框架默认 tolerance 都不能补这个空缺。

报告中的 `eligible_for_comparison` 是派生标记：需要明确的 correctness pass、适用 protocol 下足够的合规证据与相关 metric 的有效测量。缺少 energy 可以不妨碍 latency 比较，但不能支持 latency-energy Pareto 判断。

## 2. Correctness pass/fail 与失败处理

最终 checker 的误差公式、atol/rtol、逐元素或 matched-ratio 规则仍待批准。架构应记录所用 policy/version/hash、完成的 case 数和误差证据，而不是预先偏向某种宽松比例。某 case 拒绝后可 fail-fast，但未执行的其他 cases 要保留 not_measured/skipped 状态。

| 事件 | 推荐记录 | 对性能报告的处理 |
|---|---|---|
| shape/dtype/numerical mismatch、非法 input mutation | correctness fail + 细分类别 | 耗时如已获得只作诊断，不计有效 speedup |
| compile/prepare/run error 或 timeout | 失败阶段、异常类型、已完成检查 | 未检查 correctness 不填 fail 的数值结论；不能填 pass |
| candidate OOM | workload、phase、已观测内存与覆盖 | 作为实际能力/资源失败保留；不能丢弃该 workload |
| oracle error / invalid generated input | harness/reference failure | 不归罪于 candidate；修复后另建 attempt，不覆盖旧证据 |
| 环境不可用、测量受干扰 | environment/measurement failure | 相关 metric 无效或未测；允许保留已独立完成的 correctness |
| 缺 tolerance/contract approval | blocked | 不声称已得到有效 benchmark 结果 |
| 没有 baseline latency / energy provider | 相应 metric not_measured | correctness 和其他已测 metrics 可独立保留 |

建议报告 `planned / attempted / correctness-passed / failed / blocked / not-measured` 覆盖数量。未运行不是成功；错误方案也不应有“无限大 speedup”。

## 3. 每 workload 的 latency 与 speedup

若 baseline B 与 candidate C 使用相同 contract、workload/input family、硬件环境、统计方法和计时边界，可定义：

$$
S_w=\frac{T_{B,w}}{T_{C,w}}.
$$

前提是两者 correctness 有效，时间为有效正值且 method 匹配。GPU flow span 与 synchronized wall latency 分别计算；steady-state 与 amortized 也分别计算。不能把 baseline 的一次完整 flow 与 candidate 的最终 GEMM 相比。

缺 baseline 不自动取“当前最快候选”作为 baseline，也不拿 mathematical oracle 的任意慢实现充当公认优化 baseline。可以报告“相对 reference implementation”的比值，但必须标清其角色，不等同于优化程度或硬件效率。

原始 samples、重复次数、estimator 和 dispersion 应可追溯。mean 反映累计成本，median 更耐少数异常，最小值倾向选择理想状态；本轮不固定使用哪一个，也不靠反复测试挑最小结果而隐藏次数。

## 4. Setup 与 R-lifecycle

建议将 actual prepare 成本和 run 成本分别保存，再根据待定 R 派生：

$$
C(R)=\frac{T_{\mathrm{prepare}}+\sum_{i=1}^{R}T_{\mathrm{run},i}}{R}.
$$

若 future profile 声明 build/load 也在部署成本中，再在分子加入其独立成本；不能同时把已经包含的 JIT 再加一次。prepare wall 与 prepare GPU time 是两个视角，不能直接相加。first-run 若包含 lazy preparation，需使用实际序列或显式 cold-start 分项；不能用一个 warm median 代表它。

对于 steady-state 近似，A/B 两种候选的 break-even reuse count 可由下式讨论：

$$
R_{\mathrm{break}}=
\frac{T_{\mathrm{prepare},A}-T_{\mathrm{prepare},B}}
     {T_{\mathrm{run},B}-T_{\mathrm{run},A}}.
$$

只有分母非零、方向与正 R 有意义且计时口径相同时，这个值才有解释；它是理想化估计，不是正式 score。R 取值不在本轮决定。

权重 expansion 可能用 setup/bytes 换 run latency。只排名 warm run 会使这种成本不可见。按 lifecycle ID 记录一次 setup 的实际复用范围，跨多个 workload 的总成本要对 lifecycle 去重；不能重复收费，也不能给每个 workload 都独立假设无限 R。

## 5. 跨 workload 聚合选项

| 选项 | 优点 | 风险/需要批准的事项 |
|---|---|---|
| 完整逐 workload 表 + 覆盖率 | 最透明，适合少量 pilot shapes | 表较长，但首轮无需压成单一 score |
| 同一可比集合的 geometric mean speedup | 比值对称、较少受单个极大 speedup 支配 | 只对正且有效的比值定义；必须公布集合、失败和遗漏，不做 faster-only 筛选 |
| 总运行时间比 / traffic-weighted aggregation | 能反映具体服务分布的累计收益 | 需要真实或明确假设的 workload 频率，不能任意配权重 |
| median / 分位数 speedup | 展示典型及尾部变化 | 不反映总成本，可能掩盖少数失败 |
| fast@p / win@p 曲线 | 展示有多少指定 workloads 正确且达到某 speedup | 需固定分母与阈值严格/非严格约定；不同缺失策略结论不同 |
| SOL/headroom anchored score | 可将结果联系理论上限与优化 baseline | C1/C2 尚无认可 H100 上限模型，reconstruction/setup/memory 也难由单一 GEMM roofline 表示 |

若使用 geometric mean，可定义在公开的相同集合 V 上：

$$
S_{\mathrm{geo},V}=\exp\left(\frac{1}{|V|}\sum_{w\in V}\log S_w\right).
$$

`V` 为空时结果为 not_applicable，不是 0 或 1。只在通过项上计算的值必须命名为 conditional diagnostic，并报告其 coverage；两个候选各自不同的通过集合不能据此直接排名。若要求全套 workload 才给 aggregate，则失败时 aggregate 缺失并给理由，不用伪造的 zero latency。

若未来选择 fast@p，可用全体预定 workloads 为分母，将 correctness fail 视为未解决；环境失败可报告上下界或 pending coverage，不能无说明地剔除。是否将失败计零是**聚合政策**，不意味着结果 schema 把失败 metric 写成数值 0。

C1 与 C2 先分开报告，避免把同一个 weight consumption 的 control 和 primary task 双重计入总成绩。small-M 和 larger-M 若后续成立，也先分层展示；本轮不规定二者形状阈值或权重。

## 6. 现有评分设计中可借鉴与不应默认复制的部分

固定版本见 [基础设施证据](infrastructure_options.md#2-证据版本与可追溯性)。

- [KernelBench score.py](https://github.com/ScalingIntelligence/KernelBench/blob/423217d9fda91e0c2d67e4a43bf62f96f6d104f1/src/kernelbench/score.py) 明确区分 correct-only、correct-and-faster-only geometric mean 与以 n 为分母的 fastp。我们应保留这些集合差别，首轮不采用 faster-only 汇总。
- [FlashInfer win@p 示例](https://github.com/flashinfer-ai/flashinfer-bench/blob/15618a67e8d7b7f49ca61b5ba3b9f26a876d0bee/examples/win_at_p.py#L135-L205) 会按 author 选最小时间，指定 baseline 缺失时可使用最快解。它是示例统计策略，不是我们研究 protocol 的默认 authority。
- [SOL score 函数](https://github.com/NVIDIA/SOL-ExecBench/blob/a9fa0804c793d438e70850c33fe34426e66d53dd/src/sol_execbench/sol_score.py) 的典型分支为 `1 / (1 + (Tk−Tsol)/(Tb−Tsol))`。需要 Tb/Tsol 的可解释来源；代码没有统一 clamp 低于理论上限的结果，因此不能无条件把其函数值当成已校准的 [0,1] 质量分。

## 7. Latency、energy、memory 多目标

推荐初期保留向量：setup cost、steady-state run、选定 R 的 amortized cost、persistent bytes、prepare/run peak bytes、可选 energy。没有任意加权总分。

可供后续 review 的方式：

- **Pareto frontier**：仅在相同指标覆盖、相同 workload 与协议下判断支配；energy 未测的候选不能凭空优于已测候选。接近的结果需考虑噪声与不确定性。
- **约束下比较 latency**：未来若批准 memory budget 或部署 R，可对满足约束的候选比较速度；当前没有 cap，不能先按任意阈值淘汰。
- **energy-delay product 等组合**：可作为具明确研究意义的派生图，但自身包含偏好和量纲选择；本轮不选为 score。

energy 数据由其他成员提供。只接受具有方法、范围、phase、单位与测量有效性描述的记录；没有实测 energy 时不通过 TDP 或平均功率猜补。

## 8. Agent search cost 与 kernel quality 分离

首轮不运行 agent。结果允许附带外部 search metadata，后续可研究：time/tokens/GPU-seconds to first correct、到某性能目标的累计搜索成本、best-so-far performance 随预算的曲线、不同 seed 的成功率。

比较搜索效率需同时固定任务信息、反馈权限、模型/toolchain、尝试/时间/token/GPU 预算和停止条件。失败 attempts、编译、验证、benchmark 调用都不能从累计 search cost 消失；但多个任务共享初始化/模型服务的费用如何分摊仍待决定。

未达到目标的搜索是 censored/unsolved，不把搜索成本写成 0。并发 wall time 与各 worker GPU-seconds 不相等。candidate evaluation latency 不等于 agent search GPU cost，candidate 的一次 prepare 也不自动代表所有搜索尝试的准备成本。

## 9. 首轮报告格式提案

一行对应一个 candidate/workload/protocol，数值用链接关联 raw samples，不在表内伪造本轮未测的数据：

| Task / workload / candidate | Correctness / coverage | Runtime compliance | Setup wall / scope | Run GPU / wall / method | Baseline / speedup | Persistent / peak / coverage | Energy | Failure / missing reason |
|---|---|---|---|---|---|---|---|---|
| C2 / 待批准 / 未执行 | not_measured | policy_unfrozen | not_measured | not_measured | not_measured | not_measured | not_measured | 尚未执行 |

另附 workload coverage、失败分类、版本/环境/protocol 身份，以及按 R 绘制成本曲线所需的 setup/run 原始数据。首轮推荐交付这种分项报告；聚合公式和总评分在看到证据后再由人工决定。
