# 参考 agent 与 Pilot v2

> 早期 Agent 和 C2 Pilot 操作记录。R4 的提交次数、开发反馈、公开选优及私评按[R4 协议](../reports/quantbench/r4/protocol.md)解释。

固定单对话、每轮一个候选。模型仅收到英文 system、完整题面、自身回复和 harness dev feedback；无文件工具，工作目录是临时目录，results/答案缓存只供研究者。取最后一个含 prepare/run/release 的完整 Python 块，多块仅记 format_note；提取失败和截断原因以英文反馈。

## 模型支持

当前支持两个 provider：
- **DeepSeek**（Pilot v2 默认）：Chat Completions 兼容 API，支持 `thinking` 字段控制推理内容暴露
- **OpenAI**（2026-11-24 新增）：官方 Chat Completions API，支持 GPT-6 Luna / o1 / o3-mini 等推理模型

### 参数差异

| 参数 | DeepSeek | OpenAI（推理模型） | 说明 |
|------|----------|-------------------|------|
| **temperature** | 必需 | 不支持（必须为 null） | OpenAI 推理模型通过 reasoning_effort 控制质量 |
| **max_tokens** | 使用 | - | DeepSeek 用此字段限制输出 |
| **max_completion_tokens** | - | 使用 | OpenAI 用此字段（含推理+可见内容） |
| **thinking** | 可选 `enabled`/`disabled` | - | DeepSeek 专有，控制是否返回推理文本 |
| **reasoning_effort** | - | 可选 `none`/`low`/`medium`/`high`/`xhigh`/`max` | OpenAI 专有，控制推理强度 |
| **reasoning_content** | 有（thinking=enabled 时） | 无（不暴露推理文本） | OpenAI 推理模型不返回推理过程文本 |
| **reasoning_tokens** | 计入 completion_tokens | 计入 completion_tokens | 两者都按输出单价计费 |

配置文件格式见 `configs/agents/example.json`（DeepSeek）和 `configs/agents/openai_gpt6_luna.json`（OpenAI）。

## 本机调试
```bash
QKBENCH_PY=~/miniconda3/envs/quantdec-vllm-sm89/bin/python
CUDA_VISIBLE_DEVICES='' PYTHONPATH=src "$QKBENCH_PY" -m qkbench.agent --config configs/agents/example.json --fake-responses /tmp/replies.json --backend local --rounds 2
```
正式试点需用户授权 API 调用，设置 `DEEPSEEK_API_KEY`，先按 [hpc.md](hpc.md) 同步已提交代码。API 在本机调用，H100 只评测候选；每次评测自动选卡：
```bash
PYTHONPATH=src "$QKBENCH_PY" -m qkbench.agent --pilot-config configs/pilots/c2_pilot_v2.json --allow-api
```
Pilot 配置强制覆盖 task、agent_config、backend、轮数/时间/费用及反馈设置；固定 DeepSeek Flash 思考模式、C2/I0/standard、顺序 3 次、每次 8 轮/5400 秒有效运行时间、$1 软上限、整次评测 600 秒、单次 prepare/run 120 秒。单次输出上限 65536 token（含思考），不发送 reasoning_effort 或单独思考预算，保留供应商默认行为；文档核对和时间/费用估算见 [DECISIONS](DECISIONS.md)。**费用每次回复后检查，可能超支；usage 缺失记 null 并继续，阈值只能依据已知部分判断。** 可加 `--gpu 4` 限制为单卡。正式启动前每次核对本机和远端 `~/kernel-agent-bench` 均干净且 commit 一致；`--allow-dirty` 允许调试，但 formal=false。CLI 的假模型运行也始终 formal=false。

每次 dev/hidden 评测前，通过 SSH 只查询 nvidia-smi，按配置 gpus 顺序选择第一张无进程、利用率 0%、已用显存 ≤16 MiB 的卡（允许少量驱动占用）；默认 [0,1,2,3,4,5,6,7]，`--gpu` 指定时只检查该卡。全部被占时每 300 秒查询一次，期间不启动 GPU 负载；每次评测最多等待 max_gpu_wait_seconds（默认 7200，0 表示不等待）。查询失败立即按 infrastructure 停止；选卡后、候选执行前的预检遇到抢占则返回同一有限等待流程。没有预留卡或跨用户锁，不能保证后续不被抢占。

逐轮及 final 记录 gpu、gpu_state（评测前后快照和选卡快照）、gpu_wait_seconds；汇总单独累计等待（含 hidden），elapsed_seconds 是墙钟时间，active_elapsed_seconds 为扣除等待后的时间。GPU 等待不消耗 5400 秒搜索预算，也不进入单次 600 秒评测超时；实际墙钟完成时间可能明显超过原 2–5 小时估算。

单次入口仍支持 `--rounds`、`--seconds`、`--cost-budget`、可选 `--token-budget`（默认不限制）、minimal/standard 与 I0；I1/I2 留接口。agent 配置含 base_url、model、api_key_env（只填变量名）、temperature、max_tokens、美元输入/输出单价及可选 thinking。DeepSeek 思考/非思考配置沿用 T04 的保守估价，非账单；max_tokens 限制单次回复。

候选错误照常反馈；GPU 等待到期、SSH/harness/oracle 等 infrastructure、可用性以外的预检故障，以及 OOM/整次评测超时等 unknown，停止本次运行和批次，不反馈给模型，valid_for_analysis=false。API 仅对下述传输中断有限重试，仍失败才作废；不实现中途恢复。搜索正常结束时，正确 dev 版本按 M=1/64 的可用 SOL 几何均值选 best，同分保留较早版本；若所有正确候选都没有可用分数，保留最早正确版本。额外限时评一次 hidden；无正确候选则最终 SOL 为 null。hidden 不反馈给模型。

结束快照发现其他计算进程时，记录 measurement_contended=true，汇总 measurement_contended_count（dev+hidden）；正确性和已生成的 agent feedback 保持原样，不自动重评。研究者侧 score/sol_ratios 及原始结果中的 workload.sol_ratio 置 null、score_eligible=false，原始比例保留为 raw_sol_ratio，计时样本仍保留。结束状态无法观测时标记 null，同样不采用这些计时。统计 SOL 时只使用未受干扰的可用分数；受干扰的 hidden 可以 passed=true，但 final_sol_ratio=null。

正文为空或提取不到完整候选且 finish_reason=length，记为 truncated_no_code/candidate，英文反馈为 “Your response reached the output token limit before producing code”，在剩余轮数、时间和费用预算内继续。若截断时已经有完整候选，仍正常评测。HTTP 错误、响应结构异常、非截断的缺失回复及重试耗尽后的传输中断仍按 infrastructure 停止。

API 使用 stream=True、stream_options.include_usage=true；分别累积 delta.content 与 delta.reasoning_content，最终 usage、finish_reason、served model 和思考 token 仍按原口径记录。完整最终块前连接中断、IncompleteRead 或读超时，以相同请求最多重试两次，分别等待 30/120 秒；HTTP 错误和格式异常不重试。失败片段不反馈、不评测、不计轮数，重试及退避计入现有有效时限。requests.jsonl 即时记录每次尝试及耗时、usage（未知为 null）；trajectory 中仅完整回复进入后续对话，附研究者可见的 reasoning_content 和 request_attempts。

每次尝试另存 `streams/round-NN-attempt-NN.request.json`（请求正文，不含请求头）和 `.sse`（解析器实际读取的 SSE 字节，逐行写入并刷新；遇到 [DONE] 即结束，不额外读取尾随空行）。已知 API key 若意外出现在记录中会脱敏并计数。request_attempts 中的 stream_diagnostics 保存响应 id、白名单响应头中的 request/trace id、HTTP 状态、SSE/JSON 事件数、非空正文/思考增量数、收到字节数及 finish/usage/[DONE] 标记；明确区分 done、eof 和 transport_error，保留最终块后发生但不影响完整回复接受的连接异常。响应文件仅在本机研究者结果目录，不反馈给模型；原有空正文判定、重试条件及计时口径不变。

用户已批准 Pilot v2 累计最多 3 次整批重启、所有尝试总计 $5（见 [AGENTS](../AGENTS.md)）；可加 `--supervise --prior-cost-bound <历史费用保守上界> --restarts-used <历史重启数>` 在后台执行。监督器保留原批次，基础设施失败后从头重启三次运行；HTTP 4xx、预算不足或重启额度用完则停止。每次发送前按官方最大上下文和完整输出上限预留费用，未知失败费用保留预留，不用零代替；此全局授权检查不改变每次 $1 软上限。supervision.json 显示状态、累计费用上界、重启次数及被选入报告的批次；结果目录 LOG.md 记录故障/处置，结束后并入 docs/LOG.md，运行时不改源码。

用户另行授权只重做某一次时，可用 `--pilot-run 3 --prior-cost-bound <全部历史费用保守上界>` 代替 --supervise；只执行编号 3，从初始提示词和第 1 轮开始，不恢复失败对话、不重复已完成的编号 1/2。保留原 pilot 配置原文（runs=3），summary 的 pilot_run=3；仍要求干净且相同的两端 commit。此入口不重置历史重启次数，也不自动启动新批次，需使用新的 output 目录；budget.json 在每次尝试前后保存全局 $5 费用预留/结算。跨提交保留的结果须在报告中分别披露 commit。

`results/agent_runs/<run_id>/` 每轮即时保存 trajectory.jsonl、round-N.py、best.py 和 summary.json。汇总含配置原文、GPU、代码状态、实际提示词 SHA256、served_models、用量/费用/有效性；每轮记响应 model/system_fingerprint，未提供的字段及不可确定的不可变版本均为 null，绝不以请求别名冒充版本。FakeModel 用量为合成值。远端原始结果在同名目录的 evaluations/，可用 `rsync -az --exclude .cache/ h100:~/kernel-agent-bench/results/agent_runs/ results/agent_runs/` 回传。

每轮保留原始 usage，并提取 completion_tokens_details.reasoning_tokens（兼容 usage.reasoning_tokens）为 reasoning_tokens；answer_tokens 仅在计数有效时按 completion_tokens − reasoning_tokens 推导。未提供或无效的计数记 null，不能据此假设没有思考；汇总中任一尝试未知则对应合计也为 null。费用只按 prompt_tokens 和 completion_tokens 计算，思考不重复计费。known_estimated_cost 单列已知用量的估费；失败尝试 usage 未知时 estimated_cost=null、cost_note="可能有未计入的失败尝试费用"，不能把已知小计当全部费用。

agent 路径不提供内置 baselines，可信评测可在 harness CLI 显式加 `--include-baselines`。源码审计 audit_flags 仅供研究者；所有通过且带标记的提交必须人工复查，评测结果和最佳提交汇总标记 requires_manual_review。同用户绝对路径访问仍可能发生，本项目不提供完整文件系统隔离。计时外 profiler 的 custom_kernel 及常见 CPU 兜底检测保持原口径，均为诊断。
