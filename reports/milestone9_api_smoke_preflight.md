# M9-A：GPT-6 Luna 单次真实 API Smoke 预检

日期：2026-10-15。**准备阶段：CODE_READY=true；AUTHORIZED=false；EXECUTED=false；真实模型请求数=0。** 从 M8 `e2543dd5cb9c2155a1236aa9da0a4d872ad7d85a` 创建 `milestone-9-api-smoke`，Draft PR 以 M8 为 base；不合并已有 PR。

## 官方兼容性与代码

使用 OpenAI Docs 技能检查了 [Luna 模型页](https://developers.openai.com/api/docs/models/gpt-6-luna)、[价格表](https://developers.openai.com/api/docs/pricing)与 [Chat Completions 参数](https://developers.openai.com/api/reference/resources/chat/subresources/completions/methods/create)。确认 ID `gpt-6-luna`、`https://api.openai.com/v1/chat/completions`、`reasoning_effort=none`；标准短上下文文本 Input/Output 分别为 0.10/0.50 USD 每百万 tokens。模型别名不是不可变后端版本；真实响应的 model/fingerprint 才能提供执行时可用的身份信息。**公开文档不证明本账户有模型访问权限。执行前须重新核对价格、处理模式和条件。**

只修改 Gateway 薄适配，不修改固定 Meta 源码或升级 SDK。[新配置](../configs/api_smoke_m9.json) 独立保留 M8 配置。Luna 使用 `max_completion_tokens`；`none` 只对已核对的 Luna 放行，不对所有模型放行。[预检](../src/c1c2_prototype/luna_preflight.py)无网络、无凭据、无 SDK client。固定 OpenAI SDK **2.53.0**、HTTPX **0.28.1** 的真实序列化 JSON 经内存 Mock transport 检查，body 仅有：

```json
{
  "model": "gpt-6-luna",
  "messages": [{"role": "user", "content": "Reply with a short acknowledgement. This is an explicitly authorized API connectivity smoke, not an Agent capability experiment."}],
  "max_completion_tokens": 256,
  "reasoning_effort": "none",
  "service_tier": "default"
}
```

没有旧 `max_tokens`、temperature、top_p、tools、stream 或多回复；n 使用默认1。`service_tier=default` 是费用控制所需的额外参数：显式选标准层，避免默认 auto 继承 Project 的处理层。[接口文档说明 default 对应标准定价](https://developers.openai.com/api/reference/resources/chat/subresources/completions/methods/create)。发送前再次对**实际序列化 body**逐字段核对，保存 body hash，不保存 headers。Gateway 仍复用 Meta Provider；不自动更换模型、endpoint、Provider 或 fallback。

## 单请求费用上界

10 USD 是**待独立执行授权的最大额度**，本 Prompt 不是调用许可。固定短提示和最多256 completion tokens；该上限包括 reasoning。没有安装/假设精确 tokenizer，也不把字符数当 token 数。为避免未知 chat framing 的低估，使用官方 1,050,000 context 容量作为全输入的极保守界限；再对全部输入同时收取长上下文 Input **0.20** 与 Cache write **0.25**，输出含 reasoning 按长上下文 **0.75**。这刻意高于本次短文本通常适用的费率，也不取缓存折扣。

`B = [1,050,000 × (0.20 + 0.25) + 256 × 0.75] / 1,000,000 = 0.472692 USD < 10 USD`。

这是标准、全球端点、纯文本 **API token 费用的保守准入上界**，不是短提示预计账单、不是准确 prompt token 计数，也不是账户级硬扣费保证。没有工具或特殊处理调用费；对可能的缓存写入故意重复计费以保守覆盖。账户税费、外部服务或其他并行请求不在本请求 token 口径内。若账户/处理模式或最新报价不满足已审查假设，拒绝，重新 review 后才能更新配置与授权，不能继续使用旧 bound。

真实执行要求独立 approval 的官方报价复核时间距启动不超过1小时，并确认报价仍匹配此配置、balance/model access/spend controls/standard global text 范围；同时提供报价证据文件 hashes。parent 在 import/build/发送前持久化一次性预约、scope 和 computed bound。approval 绑定源码、固定消息、配置、SDK lock 与唯一 ledger；更换 output 或失败后仍不能重用。SDK/HTTP retries=0；发送状态未知不重试。成功且 clean exit 才结算；缺 usage 保留响应、`incomplete_usage` 与 reserved。actual billing 始终 `not_measured/null`，没有把报价当实测费用。

## 安全与账户责任

沿用独立 Gateway、只读私有 credential FD、禁网 coordinator/candidate 和有界 JSON。只把合成凭据用于本轮 Mock/namespace 验收；没有查找、读取、要求粘贴或记录真实 Key。错误是固定分类，不包含原始 body/traceback。保留 model、response/request ID、finish_reason、service_tier、可用 fingerprint、usage及其 reasoning/cache细节，未知值不填零。

审查另发现 live namespace 原来没有 DNS resolver 配置。仅在 live 命令增加只读 `/etc/resolv.conf` 挂载，Mock 仍完全禁网；这是静态修复，**没有用真实网络/API 验收 DNS、TLS、账户权限或模型行为**。不开放 coordinator 网络，也不挂载整个 `/etc`。

用户需在自己的 OpenAI API Project 确认余额/计费状态、Luna 权限、处理/区域条件和可用消费限制。**月度提醒不是硬上限。** [官方 spend controls 文档](https://developers.openai.com/api/docs/guides/spend-limits)区分 alert 和 hard limit，且硬限制的消费统计/执行可能有延迟；本地0.472692 bound不能替代账户控制。Codex 不需要获得密钥明文。

## 默认关闭命令与独立授权

在仓库根目录运行以下命令只输出准备信息，不发送请求：

```bash
PYTHONPATH=src python -m c1c2_prototype.luna_preflight --config configs/api_smoke_m9.json
PYTHONPATH=src python -m c1c2_prototype.api_gateway --config configs/api_smoke_m9.json
```

下列是**未来单独授权后**由用户控制的可信 launcher 执行的完整命令模板，**本轮没有执行**：

```bash
PYTHONPATH=src python -m c1c2_prototype.api_gateway --execute-real-api \
  --config configs/api_smoke_m9.json --gateway-runtime .venv-m8 \
  --approval "$M9_APPROVAL_JSON" --ledger "$M9_LEDGER_PATH" \
  --output "$M9_NEW_OUTPUT" --credential-fd "$M9_CREDENTIAL_FD"
```

上述 `python` 为已有CPU量化环境的解释器；`.venv-m8` 为M8固定SDK的Gateway环境，本轮未安装/升级依赖。FD 必须是可信 launcher/secret manager 已打开并显式继承的 descriptor（≥3）；变量只含FD编号，不含Key。不要在 shell 中输入 Key、导出 Key 到环境或写 Key 文件。output 必须全新。上述变量不由程序自动寻找，不将命令模板或预检输出当 approval。

approval JSON 必须由独立授权后的人工作业生成，不能在本轮伪造。沿用 [M8 格式](../docs/real_api_m8.md)：`scope` 来自本次 `luna_preflight` 输出，`ledger_sha256` 为 ledger 绝对路径UTF-8的SHA256；`approval_id`、`explicit_authorization_note`、`valid_until_utc`、`cost_bound.evidence` 的路径/hash需真实填写。M9 还要求 `official_pricing_rechecked_at_utc`、`cost_bound.maximum_request_cost_usd="0.472692"`、非空 basis，以及 `account_checks` 的五项真实确认：`balance_reviewed`、`model_access_reviewed`、`spend_controls_reviewed`、`standard_global_text_confirmed`、`pricing_unchanged_confirmed`。源码或报价变化使 scope/approval 失效，须重新 review。

## 实际验收与停止条件

完整本地 CPU 回归 **380 passed、10 skipped**（M7/M8 opt-in 未启用）；另行执行 M8 的4项 Gateway namespace 回归全部通过。完整回归包含13项M6、6项M9真实离线namespace，合计23个独立namespace案例；M8的4项虽在完整回归中skip，已在单独命令补测。M7的4项和M8的2项Meta轨迹本轮没有启动，不把skip算通过。M9专项29项全部通过。原122-record diagnostic为116 pass、6个预期拒绝，全部controls符合预期。普通CI预计361 pass、29个namespace skip，精确head的push/PR结果在交付回执与Draft PR核对。

169个既有tracked文件hash不变，仅修改2个Gateway基础设施文件；M6/M7/M8分别13,318／11,725／7,217条封存hash与4,475条外部历史hash均核对。SDK lock、数学合同、reference/oracle、三种kernel、既有fixtures及M3–M8报告/原始证据未改。原始命令、SDK body/response、JUnit、合成凭据测试、保护清单与seal位于ignored `artifacts/milestone9/`；[脱敏provenance](../provenance/milestone9.json)记录source/profile与证据hash。

初次push/PR CI还发现静态命令构造测试意外依赖CI安装bwrap：生产入口正确地fail closed，测试因此失败。仅修正单元测试的工具发现mock，并同一测试断言无bwrap仍拒绝；没有改生产代码或将CI当真实namespace。保留首轮失败日志，修复后对最终test source复跑普通CPU全套为 **361 passed、29 skipped**；生产package hash与真实namespace所测版本一致。精确head的CI重新核对。

两项离线辅助问题如实保留：普通HTML下载出现IncompleteRead，因此改留实际浏览工具的官方文档证据；第一次保全脚本误把M6的flat seal当成nested格式，修正读取格式后通过。均没有真实API、数值或策略失败。固定Meta源码的Pydantic `.dict()`弃用warning保留，没有升级SDK或修改上游消警告。

新增 [测试](../tests/test_luna_smoke.py)覆盖 SDK 实际 body、model/usage/fingerprint/finish_reason、401/429/timeout/截断/缺 usage、无重试、凭据回显、报价与一次性账本。真实 namespace 全部是合成 credential + Mock HTTP；不存在真实模型、GPU 或 Agent generation/refinement 轨迹。

**CODE_READY** 仅表示本次代码/Mock验收通过，可以提出独立授权申请。**AUTHORIZED** 要等用户明确批准此次实际请求及可信FD注入、账户/价格复核后才成立。**EXECUTED** 仅由实际发送及留存响应/使用量证据决定。本轮后两者始终 false。网络/TLS和账户条件尚无实测证据，真实 smoke 本身才用于验证这些条件；它不构成 Agent 能力或 H100 readiness 证据。
