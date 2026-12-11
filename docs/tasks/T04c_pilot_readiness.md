# T04c Pilot v2 前的准备：隔离、失败分类、固定配置

> 早期原型任务书。本文保留立项时的验收条件；当前任务选择见[研究计划](../PLAN.md)，新增任务见[接入指南](../../benchmark/adding-a-task.md)。

**预计**：1–1.5 天 **分支**：`feat/pilot-readiness` **依赖**：PR #14 已合并
**动手前**：先给出不超过 10 行的实现计划，确认后再写代码。

## 背景

Pilot v2 是第一次"正式"的 agent 试点（DeepSeek 思考模式 × C2 × 3 次）。Claude 和用户审阅后发现，有几处会影响**公平性**或**可复现性**的问题必须先处理。原则：只修影响实验有效性的问题，不重建 M6–M9 式的隔离基础设施。

Claude 已在 H100 上完成 CUDA C++ smoke test：一个完整的朴素 CUDA C++ 实现（`~/year4courses/fyp/smoke/cuda_naive.py`）通过 C1 26/26、C2 25/25，没有 `stream_escape`，`custom_kernel=true`；编译约 35 秒，一次 dev 评测约 42–52 秒。

## A. agent 提交与仓库内实现隔离

1. `Session` 增加开关（例如 `include_baselines`），**默认不复制** `qkbench/baselines/` 到候选运行环境；只有可信的 baseline 评测（`benchmark.py`、baseline 相关测试、显式 CLI 参数）才打开。agent 评测路径始终关闭，不能由 agent 控制。
2. 静态审计（只打标记，不判失败）：agent 路径评测前扫描提交源码，出现以下内容时在结果中记录 `audit_flags`：`qkbench`、`kernel-agent-bench`、对 `sys.path` 或 `PYTHONPATH` 的修改、`importlib`、指向 home 目录或仓库的绝对路径、读取环境变量。反馈给 agent 时不提这些标记。
3. 原因写进 DECISIONS：候选以同一用户身份运行，理论上仍可通过绝对路径读取仓库文件；完全阻止需要文件系统隔离，本项目不做。所以采用"去掉现成路径 + 静态审计 + 人工复查所有通过且带标记的提交"。

## B. 运行记录与可复现性

1. 每轮记录 API 响应中的 `model` 字段，以及 `system_fingerprint`（如果有）；汇总里记录 `served_models`。供应商没有提供不可变的版本号时，明确记为 `null` 并说明原因，**不能把请求时用的别名当作固定版本**。
2. 汇总中记录实际发送的 system 提示词和题面的 SHA256。
3. 正式运行（`--allow-api` 并使用 pilot 配置）时：本机 commit 必须干净；`--backend h100` 时还要通过 SSH 读取远端 `~/kernel-agent-bench` 的 commit 和 dirty 状态，两边必须一致且都干净，否则拒绝启动。保留 `--allow-dirty` 供调试，但这样的运行在汇总里标记为 `formal=false`。

## C. 失败来源分类（不做自动重试）

评测结果增加 `failure_source ∈ {candidate, infrastructure, unknown}`：

| 来源 | 情况 |
|---|---|
| candidate | code_extraction、build_error、runtime_error（候选代码抛出的异常）、单次 prepare/run 超过 120 秒、numerical_mismatch、nonfinite、wrong_shape_dtype、input_mutation、stream_escape、suspicious_timing、CPU 兜底 |
| infrastructure | SSH 连接或远端命令在 harness 运行前就失败；GPU 预检拒绝（卡忙）；harness 自身异常（traceback 不在候选代码中）；答案生成或 oracle 错误；模型 API 报错或缺少回复 |
| unknown | 整次评测超过 eval_timeout 且无法判断原因；CUDA OOM；其他无法归类的情况 |

runner 的处理规则：
- 遇到 infrastructure 或 unknown：**立即停止这次运行**，`stop_reason` 记为 `infrastructure` 或 `unknown_eval_failure`。保存这一轮的候选代码和全部记录。**不把失败反馈给模型，也不再调用模型**。汇总标记 `valid_for_analysis=false`。
- 这样的运行事后整次重跑，不计入 agent 的成绩。不需要实现"中途恢复"或"重新评测同一份代码"的工具。
- candidate 失败照常反馈给模型，继续下一轮。

## D. Pilot 固定配置文件

新增 `configs/pilots/c2_pilot_v2.json`，runner 支持 `--pilot-config`，读取后强制使用其中的设置，并把配置原文写进每次运行的汇总。字段至少包括：
- `pilot_id`、`task`（c2）、`agent_config`（`configs/agents/deepseek_flash_thinking.json`）、`runs`（3）；
- `rounds`（8）、`seconds_per_run`（3600）、`cost_soft_cap_usd`（1.0，**每次回复后检查的软上限，不保证不超支**）、`eval_timeout`（600）、单次调用超时 120 秒；
- `feedback_level`（standard）、`info_level`（I0）、`backend`（h100）、hidden 规则（最好的正确 dev 提交只评一次 hidden）；
- `infrastructure_policy`（C 节规则的文字说明）。

GPU 编号在启动时由用户指定，记录进汇总，不写死在配置里。增加一个简单的"按 pilot 配置连续跑 N 次"的入口：前一次结束后才开始下一次；任何一次因基础设施问题停止，就停止整个批次并打印原因。

## E. 合同状态说明（只改说明，不改数学）

在 `contracts/c1_c2_semantic_contract_v0.1.md` 开头加一段"试点状态"：2026-11-03 用户决定，S1–S5、2-ULP 验收和 §6 的 ABI 在试点阶段**暂定采用**；R1–R11 按当前 harness 的实现暂定（列出：允许完整展开权重并记录、计时口径、性能 shape M∈{1,64} N=K=4096、允许 GPU 库算子并禁止 CPU 计算、编译和 autotune 计入 prepare、主指标为 SOL 比例、T04 的 agent 协议）；以后可以调整，调整时升版本并在 DECISIONS 记录。不修改任何公式或合法输入范围。

## F. 加入朴素 CUDA baseline

把 `~/year4courses/fyp/smoke/cuda_naive.py` 加入 `src/qkbench/baselines/c1c2/cuda_naive.py`（可以整理代码风格，但不改算法），作为"朴素 CUDA"参照，也作为 CUDA C++ 路径的回归用例。加测试：没有 nvcc 的机器上 skip。

## 不要做

- 不加容器、namespace 或文件系统隔离；不做自动重试或中途恢复。
- 不改合同数学、reference、oracle、容差。
- 不发真实 API 请求，不在 H100 上跑 agent。

## 验收（CPU / 假模型，本机）

1. 完整 pytest 通过。
2. 隔离：agent 路径下，`import qkbench.baselines...` 和 `importlib.import_module(...)` 两种写法的提交都失败；baseline 路径下现有 baseline 照常通过；带可疑写法的提交出现对应的 `audit_flags`。
3. 失败分类：用假模型和假评测器分别模拟 SSH 失败、GPU 预检拒绝、harness 异常和 API 错误，验证运行立即停止、`valid_for_analysis=false`、候选代码已保存、**没有额外的模型调用**；candidate 失败仍然反馈给模型并继续。
4. 可复现：有 `model` 字段和没有 `model` 字段两种情况都正确记录；工作区有未提交改动、或本机与远端 commit 不一致时，正式运行拒绝启动。
5. pilot 配置：设置被强制使用，配置原文出现在汇总中；批次入口在遇到基础设施失败时停止整个批次。
6. DECISIONS 记录 A、C、E 三项决定；LOG 追加一条；`docs/agent.md` 写明如何按 pilot 配置启动批次。PR 描述不超过 10 行，开 PR 不合并。
