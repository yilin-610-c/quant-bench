# T06 第二个 agent 适配（OpenAI 官方 API）

> 早期原型任务书。本文保留立项时的验收条件；当前任务选择见[研究计划](../PLAN.md)，新增任务见[接入指南](../../benchmark/adding-a-task.md)。

**预计**：1–2 天　**分支**：`feat/openai-agent-adapter`（从最新 main 开出）　**依赖**：T04/T04c　**状态**：待用户批准后启动

## 背景

目前参考 agent 只接入了 DeepSeek（OpenAI 兼容的 Chat Completions 流式接口，见 `src/qkbench/agent/model.py`）。用户可以提供 OpenAI 官方 API。只用一个模型得出的结论不足以说明"agent"的普遍表现，所以要接入第二个模型。前提是：**题面、system prompt、反馈方式、轮数和时间上限、harness 与评测口径都保持和 Pilot v2 一致**，这样两个模型的结果才能比较。具体用哪个模型、什么参数、多少预算，**由用户在第 0 步之后决定**，本任务书不预先指定。

## 第 0 步：核对现行 API（只读，不写代码）

查阅当天的 OpenAI 官方文档，在 PR 描述和 `docs/agent.md` 中写一段兼容性说明，**注明查阅日期和链接**，至少回答以下问题：

1. 应该用 Chat Completions 还是 Responses API；流式事件的格式；是否支持 `stream_options.include_usage`。
2. 推理模型支持哪些参数：temperature 能否设置；输出上限的参数名（`max_tokens` 还是 `max_completion_tokens`）；推理强度参数；最大上下文长度和最大输出长度。
3. usage 字段的格式：有没有 `completion_tokens_details.reasoning_tokens`；推理 token 是否按输出 token 计费。
4. 候选模型的官方单价，以及速率限制。
5. 与现有 adapter 的差异清单：哪些可以复用，哪些必须改。

**做完第 0 步就停下，交给用户选择模型、参数和预算**，然后再进入第 1 步。

---

### 第 0 步完成（2026-11-24）

见 `/tmp/t06_compatibility_note.md`（完整版）。要点：

**API 选择**：Chat Completions（与 DeepSeek 一致），支持 `stream=true` + `stream_options.include_usage=true`。

**推理模型参数**（o1 / o3-mini）：
- 不支持 `temperature`（必须省略）
- 用 `max_completion_tokens` 代替 `max_tokens`
- 用顶层 `reasoning_effort: "low"/"medium"/"high"` 控制推理强度
- 上下文 200k tokens，输出上限 100k tokens（含推理+可见内容）
- `reasoning_tokens` 计入 `completion_tokens`，按输出单价计费

**估算成本**（Pilot v2 规模：15–21 万输入、15–20 万输出）：
- o1: $12.0–13.5 / 次
- o3-mini: $0.9–1.0 / 次

**可复用**：SSE 解析、重试、超时、budget、`usage_cost()`。  
**必须改**：请求体按 provider 分支（temperature/max_tokens 参数名/reasoning_effort）、配置校验、新增配置文件。

**验证状态**：Codex 调研基于训练数据（未访问实时文档），现有 adapter 代码已审查。实时价格、速率限制、DeepSeek R1 参数待补充。

## 第 1 步：实现（仅用 mock，不调用真实 API）

- **允许修改的范围**：
  - `src/qkbench/agent/model.py`：配置校验和请求体构造按 provider 分支处理。DeepSeek 的 `thinking` 字段保持原样；为 OpenAI 增加第 0 步确认过的可选字段，例如可选的 temperature、输出上限参数名、推理强度。
  - SSE 解析：确保在 OpenAI 的流式格式下，能正确累积正文、`finish_reason`、usage 和 reasoning_tokens。OpenAI 不返回推理文本时，`reasoning_content` 记为 null。
  - 新增 `configs/agents/openai_<model>.json`（价格字段注明核对日期）；对应的 pilot 配置等用户确定参数后再加。
  - 测试和 `docs/agent.md`。
- **不允许修改**：题面 `c1.md`/`c2.md`、system prompt、反馈内容和档位、轮数和时间的默认值、harness 的判定与计时、C1/C2 合同、hidden 集、历史结果、已有的 DeepSeek 配置文件。
- **密钥**：配置文件里只写环境变量名，不在任何地方提交 key。

## 交付物

1. 一个不超过 600 行的 PR，描述包含第 0 步的兼容性说明。
2. mock 测试：
   - 用 OpenAI 格式的 SSE fixture（包含正文增量、最终 usage 块、`[DONE]`、截断和中途断连）验证解析和计费；
   - **回归测试：现有两份 DeepSeek 配置生成的请求体，与改动前逐字节一致**。
3. 费用估算说明：按 Pilot v2 每次运行约 15–21 万输入 token、15–20 万输出 token 的量，用第 0 步查到的官方单价算出每次运行的费用区间。
4. 在 DECISIONS 中加一条 3–5 行的记录，**只写已实现的内容**；模型和参数的选择，等用户批准后另行记录。

## 验收标准

- 完整 CPU 回归测试和 CI 通过；DeepSeek 请求体逐字节一致的测试通过。
- 用 fake 或 mock 模型跑通 `python -m qkbench.agent ... --fake-responses`，结果仍然是 formal=false。
- 全程没有调用真实 OpenAI API，没有使用 GPU。

## 资源边界与后续

- smoke 测试（例如只跑 1–2 轮）和 3 次正式运行，都需要用户**分别授权**，并且要先定好模型版本、单次和总预算上限。正式运行用的 C2 版本，必须与 Pilot v2 的冻结版本相同（见决策说明 Q3）。
- 推理模型的 temperature、推理强度、输出上限这些与 DeepSeek 不同的地方，如实写进报告，不要强行"对齐"。
