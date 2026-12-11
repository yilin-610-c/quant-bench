# Agent 结果记账规则（2026-12-08 批准）

> 保留当时的记账背景；R4 阶段、选优与实际预算口径见[执行协议](../../reports/quantbench/r4/protocol.md)。

用于汇总 DeepSeek / Luna 等被测 agent 的结果。**四类判定必须分列，不能合并成"通过/失败"。**

## 1. 四类判定

| 类别 | 含义 | 证据来源 |
|---|---|---|
| **dev 用例通过** | 官方 dev 25 例按 2-ULP 判定全过 | 每轮 `feedback` 的 `c2: PASS/FAIL` 与逐例行 |
| **性能输入正确性通过** | 两个性能 workload（M=1/64，N=K=4096）的输出也逐位/容差通过 | 同一 `feedback` 末尾的 `workload-*` 行；`sol_ratios` 非 null |
| **最终 hidden 通过** | 最佳正确 dev 候选在 hidden 上 8/8 | run summary `final` 与 hidden 记录 |
| **唯一源码** | 按源码哈希去重后的提交数 | 每轮 `round-*.py` 哈希 |

- "dev 通过" **不等于** "实现正确"：性能 workload 使用不同 shape 与输入，可能单独失败。
- "hidden 通过" 只针对最终候选，不能回推中间轮次。
- 报告任何比例时，同时给"轮次口径"和"唯一源码口径"；Luna 的 24 轮中有 11 次重复源码。

## 2. 已验证案例：DeepSeek 第 3 次运行第 2、3 轮

来源：`artifacts/pilot_v2/run3-diagnostics/20261104T165244-fa5ed157/trajectory.jsonl`（commit `f06316e`，`valid_for_analysis=true`）。

| 轮 | dev 25 例 | `workload-1-4096-4096` | `workload-64-4096-4096` | `sol_ratios` | 类别 |
|---|---|---|---|---|---|
| 2 | 全过 | PASS | **FAIL numerical_mismatch** | `[0.01225, null]` | candidate |
| 3 | 全过 | PASS | **FAIL numerical_mismatch** | `[0.01522, null]` | candidate |

- 两次的 `audit_flags=[]`、`requires_manual_review=false`、`failure_source=candidate`，不是基础设施问题。
- 意义：dev 小 shape 全过，但 M=64 的性能输入算错。这正是 T09 要量化的"输入集覆盖"问题的一个真实样本；不能把这种轮次记作"通过"或"数值负例之外的无效轮"。
- 记账方式：计为"dev 通过、性能输入失败"，在失败统计中单列；其 SOL 不计入任何成绩。

## 3. 汇总时必须给出的表

1. 每次运行：轮数、dev 通过轮数、性能输入通过轮数、最终 hidden 结果、唯一源码数、重复源码数。
2. 失败分类：build_error / runtime_error / numerical_mismatch / 其他，并区分 `failure_source`（candidate vs infrastructure）。
3. 作废运行与早期 T04 轮次单独列出，不混入正式统计。
