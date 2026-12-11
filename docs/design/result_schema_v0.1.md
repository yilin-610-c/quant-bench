> 早期设计资料。此处的接口、题卡或评分选项应结合原型版本阅读；当前执行链见[运行说明](../../benchmark/README.md)。

> 历史研究材料的派生副本；已调整路径并脱敏。原始文件和 hash 见 [来源索引](https://github.com/yilin-610-c/quant-bench/blob/archive/pre-cleanup/provenance/archives.md)。本文件不覆盖当前 contract 或新实验记录。

# 最小结果 schema v0.1

日期：2026-10-14。状态：**JSON-style schema 提案，未实现 serializer/validator**。本文只规定建议的数据含义，不冻结实验参数或 semantic contract。

## 1. Record 粒度与版本

推荐 `schema_version="0.1.0-draft"`。一条 evaluation record 对应一个 candidate、task、workload、protocol 和 repetition；case 明细、latency samples、大日志放 artifact。多次复用 fixed W 用同一个 `lifecycle_id` 与唯一 `prepare_record_id` 关联，避免 setup 重复记账。

第一版用 JSONL + 本地 artifact 目录即可，不需数据库。原记录 append-only；重试写新 `record_id` 并引用 `retry_of`。结果派生汇总带输入 record IDs，不能覆盖原始 measurement。

字段含义破坏兼容时更新 schema major version；增加可选 metadata 可升级 minor version。task contract、ABI、checker、runner、protocol 都各自有 version/hash，不能用 schema version 代替。

## 2. 通用 Metric envelope

每个 metric 都使用以下字段；不省略状态来表示缺失：

| 字段 | 类型 | 规则 |
|---|---|---|
| `status` | enum | `measured`、`derived`、`estimated`、`not_measured`、`not_applicable`、`error`、`invalid` |
| `value` | finite number 或 null | measured/derived/estimated 时为有限数；其他状态为 null；失败前的原始样本保留 artifact |
| `unit` | string | `ms`、`bytes`、`J`、`count`、`s`、`ratio` 等；单位不靠字段名猜测 |
| `reason` | string 或 null | 缺失/错误/无效时必填；实测值可为空 |
| `method` | object 或 null | provider/version、method ID、statistic、scope、sampling/aggregation 说明；具体方法不得暗中 fallback |
| `evidence` | object 或 null | declared/allocator/profiler/external 等 evidence kind、coverage、artifact IDs；derived 要列父 record/metric IDs 与公式版本 |

所有 latency/bytes/energy/count 的测量值应非负；speedup 的分母必须严格正。零只用于真正测得/推导出的零，不用作缺失 sentinel。低于仪器分辨率应记录 measurement resolution/limit，不能把 rounded zero latency 用于除法。

`estimated` 不能伪称 `measured`；候选自报 bytes 应标为 declared evidence，不能升级成完整 allocator 观测。allocator 覆盖不全时 metric 可以记录已观测范围，但 evidence 必须说明 partial coverage，runtime compliance 不得据此声称全部 memory 合规。

禁止 JSON `NaN`/`Infinity`；nonfinite 输出由 correctness 的 `has_nan/has_inf` 和 failure category 描述，无法计算的 error metric 为 null。没有 energy provider 时记录 not_measured，不记录 0 J。

## 3. 顶层字段

| 字段 | 最小内容 | 条件 |
|---|---|---|
| `schema_version`, `record_id`, `record_kind` | schema 版本、唯一 ID、`planned` 或 `evaluation` | 必填 |
| `created_at`, `retry_of`, `repetition_id` | ISO8601 含时区的实际时间、前次 record ID 或 null、测量重复标识 | 执行记录需时间与重复标识；planned 模板可 null |
| `task` | task ID/version，contract version/status/content hash/path，ABI revision | 执行前完整；draft 身份不能装成 frozen |
| `candidate` | ID、source/build artifact hashes、interface version、entrypoints、依赖/flags manifest | 不以可变文件名代替 source identity |
| `runner` | runner revision/source hash、invocation artifact | 每次执行可追溯 |
| `environment` | 实测 GPU 型号/UUID/显存/MIG、driver/runtime/toolchain/libs、OS、频率/功耗状态与并发负载 | 区分 target hardware 与 observed hardware；未知字段为 null 并说明 |
| `workload` | ID/hash、axes、dtype/layout、W/input fixture hashes、recipe/RNG 版本与 seeds、pair ID、case manifest | 不只保存 shape；不在此冻结正式 shape 集合 |
| `protocol` | version/hash/status、correctness/timing/memory profiles、cache/graph/autotune/library policy、计时边界 | 未批准项显式 unresolved；执行使用的 profile 必须归档 |
| `lifecycle` | lifecycle/prepare IDs、weight key、specialization scope、复用次数观测与假设 R | observed reuse 与 hypothetical R 分开 |
| `execution` | status、last stage、failure category/detail、timeout/exit diagnostics | 即使失败也写结果 |
| `correctness` | status、policy/oracle IDs、case counts、输出/只读检查与误差 artifacts | 未执行不默认 pass |
| `runtime_compliance` | status、policy reference、checked rules、evidence coverage、violations/unknowns | 数值通过不填充这一状态 |
| `comparison` | eligible 标记、适用的 metric keys、理由、baseline record ID、可选 speedup Metric | 不默认取最快候选为 baseline；缺 energy 不自动否定独立有效的 latency 比较 |
| `metrics` | 明确命名的 Metric map | 各指标各有状态，避免整体 failed 丢掉已测诊断 |
| `energy` | status/reason + 外部 provider metadata 与 phase Metric records | 本轮预留，默认 not_measured |
| `agent` | status/reason + 可选 search/attempt/model/budget/cost metadata | 人工候选可 not_applicable；来源未知不能假定人工 |
| `artifacts` | `{id, role, path, sha256}` 列表 | 保存 raw inputs/samples/logs/profile 等；引用必须可解析 |

可选扩展放 `extensions`，使用清楚的 owner/version；不要为每种 metric 建独立插件系统。

## 4. 执行与有效性状态

推荐 `execution.status`：`not_run / blocked / completed / failed / interrupted`。completed 只表示评测流程结束，不代表 correctness pass。

推荐 failure categories：`invalid_input`、`invalid_candidate`、`contract_unfrozen`、`compile_error`、`prepare_error`、`run_error`、`timeout`、`oom`、`incorrect_shape`、`incorrect_dtype`、`incorrect_numerical`、`input_mutation`、`oracle_error`、`runtime_policy_violation`、`measurement_error`、`environment_error`、`interrupted`。详情携带 `phase`、责任归属（candidate/harness/environment/unknown）和 artifact，不用类别替代证据。

推荐 correctness.status：`pass / fail / not_measured / blocked / error`。推荐 runtime_compliance.status：`pass / fail / not_assessed / policy_unfrozen`；pass 仅针对记录中明确列出的规则与足够证据，不表示无限范围的安全性证明。

每个 metric 的 method/evidence 内记录 measurement validity；无效数据保留 raw artifacts，value=null。若某一 metric 的测量失败，可保留已完成 correctness 的 pass。不能用全局 failed 抹去信息，也不能用全局 completed 将所有字段变成成功。

## 5. 最少要命名的 metrics

以下是数据槽位，不表示全部必须在一次运行中测得。实施优先级见 [实施文档](implementation_priorities.md)。

| Metric key | Unit | 口径 |
|---|---|---|
| `build_load_wall` | ms | 实际发生的 build/import/load，cache 状态归档 |
| `prepare_wall` | ms | prepare 完整 CPU/GPU 完成；含哪些传输由 profile 说明 |
| `prepare_gpu` | ms | GPU prepare 视角；不与 wall 相加 |
| `first_run` | ms | 新 context 首调用，method 中注明 GPU span 或 wall |
| `run_gpu_flow` | ms | 完整本次 GPU flow；statistic/sample_count 在 method |
| `run_wall` | ms | 同步后结果可用的 host wall 时间 |
| `canonical_weight_bytes` | bytes | harness-owned canonical W storage；通常 derived |
| `persistent_extra_device_bytes` | bytes | 候选跨调用独立存活 allocation，含 retained scratch |
| `peak_prepare_device_live_bytes` | bytes | prepare phase 中候选同时存活 device storage 峰值 |
| `peak_run_device_live_bytes` | bytes | run phase 中候选同时存活 device storage 峰值 |
| `peak_transient_workspace_bytes` | bytes | 单次 run 的 transient storage 峰值，不含 retained scratch；不能由不相容统计相减冒充 |
| `allocator_reserved_peak_bytes` | bytes | 带 allocator/provider 范围的 reserved peak，非 live payload |
| `host_persistent_bytes`, `pinned_persistent_bytes` | bytes | 候选 host/pinned 存储；出现时单列，pinned 与 host 总量是否包含关系由 scope 说明 |
| `amortized_latency` | ms | derived；附 R、父 lifecycle records、包含的成本项与公式版本 |

最小报告必须有 prepare/run latency、persistent/peak memory 槽位；测不了也保留字段与原因。工具覆盖不够时不得填写“精确总峰值”。baseline 本身也使用独立 evaluation record，同样有 prepare、correctness、protocol 和 memory 字段。

## 6. 未执行记录示例：合法 JSON，不含假实验结果

以下是 `planned` 模板，M/N/K、实际环境、policy、candidate hash 都未选择。`G=128` 仅来自已批准设计。执行记录不得保留这些必需身份字段的 null；模板不代表 runnable 配置。

```json
{
  "schema_version": "0.1.0-draft",
  "record_id": "example-not-executed",
  "record_kind": "planned",
  "created_at": null,
  "retry_of": null,
  "repetition_id": null,
  "task": {
    "id": "C2",
    "version": "pilot-draft",
    "contract": {
      "version": "0.1",
      "status": "draft",
      "path": "../c1_c2_semantic_contract_v0.1.md",
      "sha256": "aa47cc6c068a4390335edd27f4addaa221de115373cf4f981c321fd3572125a3"
    },
    "abi_revision": null
  },
  "candidate": {
    "id": "unassigned",
    "source_sha256": null,
    "build_artifact_sha256": null,
    "interface_version": "0.1-draft",
    "entrypoints": null,
    "build_manifest_artifact": null
  },
  "runner": {"revision": null, "source_sha256": null, "invocation_artifact": null},
  "environment": {
    "status": "not_measured",
    "reason": "本轮未访问执行环境",
    "target_gpu": "NVIDIA H100",
    "observed_gpu": null,
    "gpu_uuid": null,
    "device_memory_bytes": null,
    "mig": null,
    "driver": null,
    "cuda_runtime": null,
    "software_manifest_artifact": null,
    "clock_power_load_artifact": null
  },
  "workload": {
    "id": "unassigned",
    "sha256": null,
    "axes": {"M": null, "N": null, "K": null, "G": 128},
    "dtype_layout_manifest": null,
    "weight_fixture_sha256": null,
    "activation_fixture_sha256": null,
    "recipe_version": null,
    "rng_version": null,
    "weight_seed": null,
    "activation_seed": null,
    "pair_id": null,
    "case_manifest_artifact": null
  },
  "protocol": {
    "id": null,
    "sha256": null,
    "status": "draft",
    "correctness_policy_artifact": null,
    "timing_profile_artifact": null,
    "memory_profile_artifact": null,
    "unresolved": ["tolerance", "workloads", "timing", "cache", "graph_autotuning", "libraries", "memory_policy", "R"]
  },
  "lifecycle": {
    "id": null,
    "prepare_record_id": null,
    "weight_key": null,
    "specialization_scope": null,
    "observed_reuse_count": null,
    "hypothetical_R": null
  },
  "execution": {
    "status": "not_run",
    "last_stage": null,
    "failure_category": null,
    "reason": "仅提供设计模板，未执行评测"
  },
  "correctness": {
    "status": "not_measured",
    "reason": "contract 与 checker policy 尚未批准",
    "oracle_revision": null,
    "oracle_sha256": null,
    "policy_sha256": null,
    "cases_planned": null,
    "cases_completed": null,
    "cases_passed": null,
    "has_nan": null,
    "has_inf": null,
    "diagnostics_artifact": null
  },
  "runtime_compliance": {
    "status": "policy_unfrozen",
    "policy_sha256": null,
    "checked_rules": [],
    "violations": [],
    "unknowns": ["未执行；未建立资源计量覆盖"]
  },
  "comparison": {
    "eligible_for_comparison": false,
    "metric_keys": [],
    "reasons": ["not_executed", "contract_unfrozen"],
    "baseline_record_id": null,
    "speedup": {"status": "not_measured", "value": null, "unit": "ratio", "reason": "没有有效配对时间", "method": null, "evidence": null}
  },
  "metrics": {
    "build_load_wall": {"status": "not_measured", "value": null, "unit": "ms", "reason": "未执行", "method": null, "evidence": null},
    "prepare_wall": {"status": "not_measured", "value": null, "unit": "ms", "reason": "未执行", "method": null, "evidence": null},
    "prepare_gpu": {"status": "not_measured", "value": null, "unit": "ms", "reason": "未执行", "method": null, "evidence": null},
    "first_run": {"status": "not_measured", "value": null, "unit": "ms", "reason": "未执行", "method": null, "evidence": null},
    "run_gpu_flow": {"status": "not_measured", "value": null, "unit": "ms", "reason": "未执行", "method": null, "evidence": null},
    "run_wall": {"status": "not_measured", "value": null, "unit": "ms", "reason": "未执行", "method": null, "evidence": null},
    "canonical_weight_bytes": {"status": "not_measured", "value": null, "unit": "bytes", "reason": "ABI 与 workload 待批准", "method": null, "evidence": null},
    "persistent_extra_device_bytes": {"status": "not_measured", "value": null, "unit": "bytes", "reason": "未执行", "method": null, "evidence": null},
    "peak_prepare_device_live_bytes": {"status": "not_measured", "value": null, "unit": "bytes", "reason": "未执行", "method": null, "evidence": null},
    "peak_run_device_live_bytes": {"status": "not_measured", "value": null, "unit": "bytes", "reason": "未执行", "method": null, "evidence": null},
    "peak_transient_workspace_bytes": {"status": "not_measured", "value": null, "unit": "bytes", "reason": "未执行", "method": null, "evidence": null},
    "allocator_reserved_peak_bytes": {"status": "not_measured", "value": null, "unit": "bytes", "reason": "未执行", "method": null, "evidence": null},
    "host_persistent_bytes": {"status": "not_measured", "value": null, "unit": "bytes", "reason": "未执行", "method": null, "evidence": null},
    "pinned_persistent_bytes": {"status": "not_measured", "value": null, "unit": "bytes", "reason": "未执行", "method": null, "evidence": null},
    "amortized_latency": {"status": "not_measured", "value": null, "unit": "ms", "reason": "缺 setup/run 数据且 R 未选择", "method": null, "evidence": null}
  },
  "energy": {
    "status": "not_measured",
    "reason": "energy instrumentation 由其他成员负责，本轮仅预留接口",
    "provider": null,
    "provider_version": null,
    "measurement_session_id": null,
    "records": []
  },
  "agent": {
    "status": "not_measured",
    "reason": "未运行 agent，也未接收外部搜索记录",
    "search_id": null,
    "attempt_id": null,
    "model_version": null,
    "metadata_artifact": null,
    "costs": {}
  },
  "artifacts": [],
  "extensions": {}
}
```

## 7. Energy 与 agent 的扩展字段

energy.records 的每一项建议为：`phase`（prepare/run/lifecycle）、`metric`（Metric envelope，unit=J）、`measurement_session_id`、`paired_latency_record_id`、`call_count`、`quantity`（total/per_call）、`scope`（GPU/board/system，由 provider 定义）、`protocol_artifact`。provider metadata 记录时间窗、时钟域、是否独立重复、方法版本、精度/不确定性和原始 evidence。接口不规定传感器或测量算法。总量转 per-call 时 call_count 必须有效且大于零。

agent metadata 可含 generator type（human/agent/unknown）、model/version、prompt/tool protocol hash、search/attempt/parent IDs、开始结束时间、预算与实际成本。成本统一用 Metric envelopes，例如 `input_tokens/output_tokens` 为 count，`search_wall` 和 `search_gpu_time` 为 s；外部费用若记录需带币种与来源日期，不与 kernel latency 混合。未知成本不得填 0，人工候选的 agent cost 可明确 not_applicable。

## 8. 未来 validator 最小不变量

这里只列规则，不实现 validator：

1. evaluation 身份完整、引用的 artifacts/hash 可核对；planned 模板不能参与性能汇总。
2. 未测量值必须为 null 且有 reason；实测/派生数值不得为 NaN/Inf，单位明确。
3. correctness pass 要有获批 policy/oracle 身份及完成的非空 case 集合；`cases_passed≤cases_completed≤cases_planned`。partial suite 不伪装成 full coverage。
4. `eligible_for_comparison=true` 必须说明适用 metrics，满足对应数值/政策/测量 gate；speedup 需要可比且有效的 baseline record。
5. setup 关联同一 candidate、W、specialization、device/profile；shared lifecycle 的 setup 只归账一次。实际发生的 lazy setup 必须有记录。
6. memory evidence 标识 allocator/ownership/coverage；不能把 candidate 声明、allocator 部分值或 device 全局值互相冒充。
7. contract/protocol/library/environment 变更使比较 key 变化；重复 attempt 不覆盖旧 record。
8. energy/agent 模块缺失不删除其他结果；失败阶段已经获得的数据可保留为诊断，但不能进入有效速度成绩。

本文 schema 在人工 review 后可进一步精简或变为正式 JSON Schema；当前只有 Markdown 中的结构提案与可解析 JSON 示例。
