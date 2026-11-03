# 参考 agent v1

固定单对话、单候选，默认最多 8 轮。模型仅收到 system 提示词、英文题面规格（`src/qkbench/tasks/c1c2/c1.md`、`c2.md`，自成一体，含接口与手算例子）和 harness dev feedback；不再附带中文合同全文；没有文件工具，工作目录是独立临时目录。results/答案缓存仅供研究者，不能作为模型附件或工作目录。

在本机仓库根目录运行。`/tmp/replies.json` 是回复字符串数组，每项含一个完整 Python code block；假模型不联网：
```bash
QKBENCH_PY=~/miniconda3/envs/quantdec-vllm-sm89/bin/python
PYTHONPATH=src "$QKBENCH_PY" -m qkbench.agent --config configs/agents/example.json --fake-responses /tmp/replies.json --backend local --rounds 2
```
local 只做 CPU 正确性/流程调试，不给性能分。正式运行先按 [hpc.md](hpc.md) 同步已提交代码并选空闲卡；API 在本机调用，候选经 SSH 在 H100 评测，远端每次先检查 GPU。用户确认后在本机设置 `DEEPSEEK_API_KEY` 环境变量，将下例 `4` 改为所选卡：
```bash
PYTHONPATH=src "$QKBENCH_PY" -m qkbench.agent --config configs/agents/deepseek_flash.json --allow-api --backend h100 --gpu 4 --task c2 --eval-timeout 150
```
配置字段：`base_url`（HTTPS 前缀）、`model`、`api_key_env`（变量名，禁止填 key）、`temperature`、`max_tokens`、`input_price_per_million`、`output_price_per_million`（美元）。可选 `thinking` 为 enabled/disabled，仅对支持此参数的供应商设置。`deepseek_flash.json` 为非思考模式，`deepseek_flash_thinking.json` 启用思考；两者保留 T04 的保守估价，来源见 [DECISIONS](DECISIONS.md)。请求失败不自动重试。

控制开关：`--feedback-level minimal|standard`（默认 standard）；`--info-level I0|I1|I2`（只实现 I0）。默认 `--rounds 8 --seconds 1800`，可加 `--cost-budget 0.15`（美元）；保留 `--token-budget`，默认不限制，仍记录用量，`max_tokens` 仅限制单次回复。**费用/token 按响应 usage 检查，是停止阈值，单请求可能超出；usage 缺失记 null 并继续，阈值只能依据已知用量判断。** 搜索后另留一次 `--eval-timeout` 的 hidden 预算。

从回复中取最后一个同时含 `def prepare/run/release` 的完整 Python 代码块；多个块只记 `format_note`。无合格块才记 `code_extraction`，反馈说明没有完整块或缺少接口函数；`finish_reason=length` 时反馈截断位置和“请只输出完整代码”，已闭合的完整候选仍可评测。

dev 正确版本按 M=1/64 的 SOL 比例几何均值选 best，同分保留较早版本；local 无计时则保留首个正确版本。没有正确候选时不执行 hidden，最终 SOL 为 null；hidden 不再反馈给模型。

本机 `results/agent_runs/<run_id>/` 保存每轮即时写入的 `trajectory.jsonl`、`summary.json`（配置/commit/dirty/用量/费用/成绩）及 `best.py`。`model_adapter: FakeModel` 表示合成用量，不能作为真实实验。H100 原始结果位于相同 run_id 的 `evaluations/`；回传：`rsync -az --exclude .cache/ h100:~/kernel-agent-bench/results/agent_runs/ results/agent_runs/`。

每个 workload 额外 profile 一次，不计入采样。提交声明的 Triton/CUDA 符号占 GPU kernel 时间 >50% 时 `custom_kernel=true`，否则 false；无观测记 null。同时检测常见 CPU tensor/NumPy 兜底；符号归属与 CPU 检查均为诊断，不是完整的安全证明。
