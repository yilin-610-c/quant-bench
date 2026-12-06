# C2 Pilot：GPT-6 Luna 三次有效运行

2026-12-05。问题：在同一 C2 协议下，第二个模型（OpenAI GPT-6 Luna）能否生成通过 C2 的 GPU kernel，性能、成本与失败分布与 DeepSeek Pilot v2 有何差别？

**设置与口径。** [配置](../configs/pilots/gpt6_luna_pilot.json)：gpt-6-luna，`reasoning_effort=medium`、`max_completion_tokens=16000`、不发送 temperature（推理模型不支持）；I0/standard；每次 8 轮、5400 秒、$0.30 软上限，最佳正确 dev 候选额外评一次 hidden（600 秒）。除模型与 API 参数外，题面、system prompt、反馈档位、轮数/时限、判定（2-ULP）、hidden 流程与 DeepSeek Pilot v2 相同。源码为 `015160d`（分支 `chore/gpt6-luna-pilot-launch`），本机/H100 一致且干净。

按用户授权，本次**不启用总预算拦截**（配置记录 $1.0，`supervision.json` 中 `total_budget_enforced=false`）；单次 $0.30 软上限仍生效。实际总费用按请求日志核算。

性能均来自 H100 SXM 80GB，驱动 595.58.03、PyTorch 2.8.0、Triton 3.4.0、NumPy 1.26.4。workload 为 M=1/64、N=K=4096；设备预热 200 ms、5 次 warmup、60 次 CUDA event 采样，每次清 2×L2，取中位数。SOL 比例为理论耗时下界/实测耗时，最终值取两个 hidden workload 的几何均值，越大越好。

| 运行 | 最终正确 / 最佳轮 | 最终 SOL | 轮数 / 停止原因 | token：输入 / 思考 / 总输出（含思考） | 估费（美元） | served model |
|---|---|---:|---|---:|---:|---|
| 1 | 是 / 1 | 9.0667% | 8 / round_limit | 150824 / 6973 / 17972 | 0.0240684 | gpt-6-luna |
| 2 | 是 / 3 | 7.0645% | 8 / round_limit | 71653 / 5336 / 15465 | 0.0148978 | gpt-6-luna |
| 3 | 是 / 7 | 10.4457% | 8 / round_limit | 72523 / 7297 / 18083 | 0.0162938 | gpt-6-luna |

三次均 `valid_for_analysis=true`、`formal=true`，hidden 正确性 8/8、两个性能 workload 通过；usage 完整，无未知用量尝试。费用按配置单价（输入 $0.10/M、输出 $0.50/M）估算，思考 token 已包含在输出内，不重复计费；三次合计 **$0.0553**，约 $0.018/次。

**失败、审计与基础设施。**

- 24 个 dev 轮次中 23 轮通过；唯一失败为运行 1 第 3 轮 `build_error`（failure_source=candidate），之后恢复。无 runtime_error、numerical_mismatch、code_extraction 或其他类别。
- 三次 `audit_flags` 均为空，`requires_manual_review=false`；无需人工复查的通过提交。
- 三次 `measurement_contended_count=0`，无计时剔除；GPU 等待均为 0 秒；有效墙钟 348.9 / 327.1 / 350.2 秒。
- 原始评测 JSON 已回收至 `artifacts/gpt6_luna_pilot/h100/<run_id>/`；summary 的 SOL 与原始 workload 比例逐项复核一致。

**与 DeepSeek Pilot v2 的对比（同一协议，不同 commit）。**

| | DeepSeek Flash（`8bb0019`/`f06316e`） | GPT-6 Luna（`015160d`） |
|---|---|---|
| 最终 SOL | 8.4472% / 7.9981% / 4.7241% | 9.0667% / 7.0645% / 10.4457% |
| 三次均值 | 7.06% | 8.86% |
| 单次费用 | $0.23–0.29 | $0.015–0.024 |
| 单次墙钟 | 1328–1834 秒 | 327–350 秒 |
| 输出 token | 134k–202k（思考占大头） | 15k–18k |

Luna 在 C2 上以约 1/14 的费用、约 1/4 的墙钟取得相当或略高的 SOL，输出长度约为 DeepSeek 的 1/10。

**结论与局限。** 两个模型在同一协议下都能在 hidden 上通过，Luna 的性能与成本表现在本题上更好，但**不能据此宣称模型的一般能力**：

- 每侧仅 3 次运行、单一任务（C2）、单一模型快照（模型别名与响应均不提供不可变版本保证）。
- 两侧 commit 不同（Luna 侧含 OpenAI adapter 与监督入口适配），agent 可见的题面/反馈/判定相同，但传输与日志层有差异。
- 模型输出长度相差近一个数量级，提示词的对话历史增长速度不同，输入 token 分布不可直接比较。
- 7.06%–10.45% 的 SOL 仍远低于 roofline；本 pilot 只检验"能否正确生成并优化"，不评价模型检索/规划能力。

运行 ID、原始结果和启动元数据见 [LOG](../docs/LOG.md)；原始记录留在本机 `artifacts/gpt6_luna_pilot/`，未提交到 Git。
