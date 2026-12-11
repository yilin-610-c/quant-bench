# T04 参考 agent v1

> 早期原型任务书。本文保留立项时的验收条件；当前任务选择见[研究计划](../PLAN.md)，新增任务见[接入指南](../../benchmark/adding-a-task.md)。

**预计**：2–3 天 **分支**：`feat/reference-agent` **依赖**：T02
**动手前**：先给出不超过 10 行的计划，确认后再写代码。

## 背景与定位

这个 agent 是 **benchmark 的测量工具**（见 `docs/PLAN.md` 第 3 节），不是研究对象。要求简单、透明、可复现，写好后冻结，**不要为了提高分数去调它**。它的价值是提供可控基线，并且能做受控对照（反馈档位、信息档位）。

## 要求

1. **模型接口**：只用 OpenAI 兼容的 Chat Completions（OpenAI、DeepSeek 等都支持）。在 `configs/agents/*.json` 中配置 `base_url`、`model`、`api_key_env`（环境变量名，**不是 key 本身**）、`temperature`、`max_tokens` 和每百万 token 的价格。
2. **循环**：
   - 首轮 prompt = 固定的 system prompt（放在 `src/qkbench/agent/prompts/` 下的文件里）+ `task.md` + `contract.md` + solution 接口说明和骨架；
   - 模型输出一个完整的 Python 文件（从 code block 中提取）；
   - 调用 T02 的 harness 在 **dev** 用例和 dev workload 上评测，把反馈拼进对话；
   - 最多 N 轮（默认 8），在超时或预算用尽时停止；
   - 维护 best-so-far：正确的版本里最快的那个；
   - 结束后对 best 跑一次 **hidden** 评测，作为最终成绩。
3. **对照开关**（先实现前两个，第三个留接口）：
   - `feedback_level ∈ {minimal, standard}`，默认 `standard`；
   - `info_level ∈ {I0, I1, I2}`，先只实现 I0（只给规格），I1/I2 需要的论文摘录文件以后再补。
4. **记录**：每次运行写到 `results/agent_runs/<run_id>/`，包含：
   - `trajectory.jsonl`：每轮的 prompt 摘要、完整回复、代码、反馈、token 数、耗时；
   - `summary.json`：配置、轮数、是否正确、最终 SOL 比例、总 token、估算费用、失败类别序列；
   - 用到的代码 commit。
5. **安全**：API key 只在 agent 进程中读取，评测子进程的环境变量里不能出现（由 T02 sandbox 保证，这里加一个测试）。

## 不要做

- 不做多候选并行、树搜索、反思等"增强"策略。
- 不做审批或账本。费用只需要 token × 价格的估算。
- 不在没有用户确认的情况下发真实 API 请求。

## 验收标准

1. 用脚本化的假模型（不联网）完成单元测试：正常收敛、编译错误后修复、超出轮数、代码提取失败。
2. 用户提供 key 并确认之后，用一个便宜的模型在本机 4060 上对 C2 跑 3 次，在 `docs/LOG.md` 记录：正确次数、最终 SOL 比例、平均 token 和费用、典型失败类别。
3. `docs/agent.md` 一页以内：怎么跑、配置字段、输出文件说明。
4. PR 描述 10 行以内。
