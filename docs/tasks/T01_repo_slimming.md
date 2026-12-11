# T01 仓库瘦身

> 早期原型任务书。本文保留立项时的验收条件；当前任务选择见[研究计划](../PLAN.md)，新增任务见[接入指南](../../benchmark/adding-a-task.md)。

**预计**：0.5–1 天 **分支**：`chore/slim-repo` **依赖**：无

## 背景

M6–M9 期间加入了大量与研究问题无关的基础设施：bubblewrap 隔离、API 网关、预算账本、审批流程、Meta KernelAgent 补丁适配。核心 benchmark 代码只有约 1200 行，但被约 3000 行基础设施和 3.5 万行 provenance JSON 淹没了。项目方向已调整（见 `docs/PLAN.md`），这些代码从 main 移除。完整旧版本保存在 git tag `archive/pre-cleanup`，随时可以找回。

## 目标

main 上只保留核心 benchmark 代码、核心测试和必要文档，CPU 测试全部通过。

## 具体要求

**1. 保留**（核心依赖闭包，已经用 import 分析核对过）：

`src/c1c2_prototype/` 中的 `spec, reference, oracle, fixtures, numerics, int8_ops, int8_candidate, torch_candidate, triton_w4_candidate, triton_w4_kernel, candidates, runner, results, verdict, summary, environment, measurement, worker, __init__, __main__`

**2. 删除**模块：`agent_cli, agent_evaluator, agent_protocol, agent_studies, api_gateway, api_gateway_bootstrap, gpu_agent, gpu_agent_bootstrap, gpu_namespace, isolated_bootstrap, isolation, luna_preflight, measurement_study, meta_agent_bootstrap, meta_integration, milestone3_cases, milestone5_cache_prepare, milestone5_cases, milestone5_diagnostics, milestone5_validation, pilot_tools, resource_evidence, study_fixtures, study_probes, study_summary, study_telemetry, study_worker, submission`

- 例外：如果 `tests/test_int8.py` 中有价值的 INT8 正确性用例依赖 `milestone3_cases`，就把用到的用例数据移进 `fixtures.py` 或新的 `int8_cases.py`，然后删除原文件。

**3. 测试**：
- 保留 `test_math.py`、`test_harness.py`、`test_followup.py`、`test_int8.py`（去掉依赖已删模块的部分）。
- `test_milestone5.py` 里只保留不依赖已删模块的 triton_w4 正确性测试，没有 CUDA 时 skip；文件改名为 `test_triton_w4.py`。
- 删除其余测试文件，以及 `tests/fixtures/bwrap_0_4_options.json`。

**4. 其他目录：**
- 删除 `third_party/meta_kernelagent/`、`provenance/`、`tools/` 下的 milestone 脚本和 `h100_readiness_probe.py`，以及 M6–M9 相关的 configs（`agent_measurement_m6, api_*, h100_agent_smoke_m7, meta_*, real_pilot_m8`、两个 `.lock`）。
- `tools/check_repository.py`：如果它主要在检查 hash 或 provenance，就删除；如果有简单有用的检查（比如 markdown 链接），可以保留精简版。
- `configs/` 保留 `exploratory_policy.json`、`measurement_profile.json`、`measurement_study_m5.json`（M5 的 workload 设置，T03 会参考）。
- `reports/`：把 `milestone3_int8_validation.md`、`milestone4_followup.md`、`milestone5_compressed_w4.md`、`numerical_differences.md` 移到 `reports/archive/`（这些是实际实验结果）。其他报告全部删除，包括 `reports/history/`、M6–M9 报告、`next_execution_preparation.md`、`reviewed_h100_smoke_preparation.md`、`h100_smoke_preflight_fixes.md`、`m9_network_followup.md`、`*.json`。
- `docs/`：删除 `agent_evaluator.md`、`meta_agent_integration.md`、`real_api_m8.md`。`dependencies.md` 精简为 10 行以内。保留 `design/`、`research/`、`primer_zh.md`、`PLAN.md`、`LOG.md`、`DECISIONS.md`、`tasks/`。
- `pilot/`：暂时保留（T02 会迁移），只删除 `isolation.md`。
- `CONTRIBUTING.md`：删除（规则已在 `AGENTS.md`）。
- 本地 `.venv-m7`、`.venv-m8` 目录删除（它们被 gitignore，只是清理磁盘）。

**5. README.md 重写**，一页以内，包含：这是什么（3 行）、目录结构、怎么跑 CPU 测试、当前状态（指向 `docs/PLAN.md`），并注明旧代码在 tag `archive/pre-cleanup`。

**6. CI**：`.github/workflows/cpu.yml` 改为只跑保留下来的测试。

## 不要做

- 不修改 contract、reference、oracle、fixtures 的数值逻辑和 2-ULP 容差。
- 不重命名包、不重构模块，这些是 T02 的工作。
- 不写长报告。

## 验收标准

- `python -m pytest -q` 全部通过（skip 的只能是需要 CUDA 的用例）。
- `python -m c1c2_prototype --device cpu --suite diagnostic` 仍然得到 122 条记录（116 pass + 6 个预期拒绝）。
- `git grep -nE "bwrap|bubblewrap|ledger|approval|luna|meta_integration"` 在 `src/ tests/` 下没有结果。
- PR 描述列出删除的行数和保留的模块，10 行以内。
- `docs/LOG.md` 追加一条。
