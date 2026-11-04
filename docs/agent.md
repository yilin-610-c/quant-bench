# 参考 agent 与 Pilot v2

固定单对话、每轮一个候选。模型仅收到英文 system、完整题面、自身回复和 harness dev feedback；无文件工具，工作目录是临时目录，results/答案缓存只供研究者。取最后一个含 prepare/run/release 的完整 Python 块，多块仅记 format_note；提取失败和截断原因以英文反馈。

本机 CPU／假模型调试，`/tmp/replies.json` 为回复字符串数组：
```bash
QKBENCH_PY=~/miniconda3/envs/quantdec-vllm-sm89/bin/python
CUDA_VISIBLE_DEVICES='' PYTHONPATH=src "$QKBENCH_PY" -m qkbench.agent --config configs/agents/example.json --fake-responses /tmp/replies.json --backend local --rounds 2
```
正式试点需用户授权 API 调用，设置 `DEEPSEEK_API_KEY`，先按 [hpc.md](hpc.md) 同步已提交代码、选空闲卡；将 `4` 改为卡号。API 在本机调用，H100 只评测候选：
```bash
PYTHONPATH=src "$QKBENCH_PY" -m qkbench.agent --pilot-config configs/pilots/c2_pilot_v2.json --allow-api --gpu 4
```
Pilot 配置强制覆盖 task、agent_config、backend、轮数/时间/费用及反馈设置；固定 DeepSeek Flash 思考模式、C2/I0/standard、顺序 3 次、每次 8 轮/5400 秒、$1 软上限、整次评测 600 秒、单次 prepare/run 120 秒。单次输出上限 65536 token（含思考），不发送 reasoning_effort 或单独思考预算，保留供应商默认行为；文档核对和时间/费用估算见 [DECISIONS](DECISIONS.md)。**费用每次回复后检查，可能超支；usage 缺失记 null 并继续，阈值只能依据已知部分判断。** GPU 编号必须显式指定。正式启动前每次核对本机和远端 `~/kernel-agent-bench` 均干净且 commit 一致；`--allow-dirty` 允许调试，但 formal=false。CLI 的假模型运行也始终 formal=false。

单次入口仍支持 `--rounds`、`--seconds`、`--cost-budget`、可选 `--token-budget`（默认不限制）、minimal/standard 与 I0；I1/I2 留接口。agent 配置含 base_url、model、api_key_env（只填变量名）、temperature、max_tokens、美元输入/输出单价及可选 thinking。DeepSeek 思考/非思考配置沿用 T04 的保守估价，非账单；max_tokens 限制单次回复。

候选错误照常反馈；SSH/GPU 预检/harness/oracle/API 等 infrastructure，及 OOM、整次评测超时等 unknown，立即停止本次运行和批次，不再反馈或调用模型，valid_for_analysis=false。排障后整次重跑，不计入模型成绩；不自动重试。搜索正常结束时，正确 dev 版本按 M=1/64 的 SOL 几何均值选 best，同分保留较早版本，额外限时评一次 hidden；无正确候选则最终 SOL 为 null。hidden 不反馈给模型。

正文为空或提取不到完整候选且 finish_reason=length，记为 truncated_no_code/candidate，英文反馈为 “Your response reached the output token limit before producing code”，在剩余轮数、时间和费用预算内继续。若截断时已经有完整候选，仍正常评测。HTTP 错误、API 超时、响应结构异常或非截断的缺失回复仍按 infrastructure 停止。

`results/agent_runs/<run_id>/` 每轮即时保存 trajectory.jsonl、round-N.py、best.py 和 summary.json。汇总含配置原文、GPU、代码状态、实际提示词 SHA256、served_models、用量/费用/有效性；每轮记响应 model/system_fingerprint，未提供的字段及不可确定的不可变版本均为 null，绝不以请求别名冒充版本。FakeModel 用量为合成值。远端原始结果在同名目录的 evaluations/，可用 `rsync -az --exclude .cache/ h100:~/kernel-agent-bench/results/agent_runs/ results/agent_runs/` 回传。

每轮保留原始 usage，并提取 completion_tokens_details.reasoning_tokens（兼容 usage.reasoning_tokens）为 reasoning_tokens；answer_tokens 仅在计数有效时按 completion_tokens − reasoning_tokens 推导。未提供或无效的计数记 null，不能据此假设没有思考；汇总中任一轮未知则对应合计也为 null。费用只按 prompt_tokens 和 completion_tokens 计算，思考不重复计费。

agent 路径不提供内置 baselines，可信评测可在 harness CLI 显式加 `--include-baselines`。源码审计 audit_flags 仅供研究者；所有通过且带标记的提交必须人工复查，评测结果和最佳提交汇总标记 requires_manual_review。同用户绝对路径访问仍可能发生，本项目不提供完整文件系统隔离。计时外 profiler 的 custom_kernel 及常见 CPU 兜底检测保持原口径，均为诊断。
