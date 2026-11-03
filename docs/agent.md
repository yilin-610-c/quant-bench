# 参考 agent v1

固定的一条对话，每轮生成一个完整 Python 文件，最多 8 轮。首轮只有 system、题面、合同、接口骨架；后续只追加模型回复和 harness 的 dev feedback。没有文件工具，模型调用的工作目录是独立临时目录；原始结果、hidden 细节及 `.cache` 均保留在研究者目录，不进入模型上下文。

从仓库根目录运行；本机 Python 为 `~/miniconda3/envs/quantdec-vllm-sm89/bin/python`。先用 `--fake-responses` 指定一个 JSON 字符串数组（每项是含单个 Python code block 的回复），完全不联网：
```bash
PYTHONPATH=src ~/miniconda3/envs/quantdec-vllm-sm89/bin/python -m qkbench.agent --config configs/agents/example.json --fake-responses /tmp/replies.json --backend local --task c2 --rounds 2
```
local 只做 CPU 正确性/流程调试，不产性能成绩；CUDA/Triton 正确性另用本机 harness。正式运行前按 [H100 操作说明](hpc.md) 同步已提交代码、`ssh h100 nvidia-smi` 选空闲卡。H100 不联网，API 在本机调用，候选经 SSH 在远端评测；远端每次评测先做 GPU 状态预检。

**用户确认模型并配置 key 后**，复制示例配置到 `private/agent.json`，在本机环境变量中设置 key（不要写进 JSON 或命令行），将下例 `2` 改为所选卡：
```bash
PYTHONPATH=src ~/miniconda3/envs/quantdec-vllm-sm89/bin/python -m qkbench.agent --config private/agent.json --allow-api --backend h100 --gpu 2 --task c2 --feedback-level standard --info-level I0 --rounds 8 --seconds 1800 --token-budget 64000 --eval-timeout 600
```
配置字段：`base_url`（HTTPS，含 `/v1` 等前缀）、`model`、`api_key_env`（变量名）、`temperature`、`max_tokens`、`input_price_per_million`、`output_price_per_million`（同一货币的每百万 token 价格）。可选 `thinking` 为 enabled/disabled，仅对支持此字段的供应商设置；预置 `deepseek_flash.json` 关闭 thinking。示例域名/价格仅用于假模型；正式运行须填写供应商价格。接口使用 [Chat Completions](https://developers.openai.com/api/reference/resources/chat/subresources/completions/methods/create)，不重试请求。

`--seconds` 是搜索阶段预算，token 和可选 `--cost-budget` 按响应 usage 累加，达到后不发下一次请求；单次响应可能跨过预算。usage 缺失即停止，费用/token 记 null。搜索结束后另留一次 `--eval-timeout` 的 hidden 评测预算。dev 正确版本按两个默认 workload（M=1/64）的 SOL 比例几何均值选最高者，同分保留较早版本；local 无计时则保留首个正确版本。支持 minimal/standard 反馈；I1/I2 明确报未实现。

本机 `results/agent_runs/<run_id>/` 保存逐轮即时写入的 `trajectory.jsonl`、配置/commit/dirty/用量/费用/最终成绩的 `summary.json` 和 `best.py`；`model_adapter: FakeModel` 表示假模型及合成 usage，不能作为真实 API 成本或能力结果。H100 原始评测另存同 run_id 下的 `evaluations/`（含答案缓存）；回传：`rsync -az h100:~/kernel-agent-bench/results/agent_runs/ results/agent_runs/`。不要把这些目录作为模型工作目录或附件。

正式评测额外进行一次不计时的 profiler 调用（每个 workload），按提交文件声明的 JIT/CUDA 符号占 GPU kernel 时间 >50% 标记 `custom_kernel`，保留核函数名/时长；无事件或 profiler 不可用记 null。汇总字段仅当所有 workload 都为 true 才是 true，任一未知则为 null。CUDA run 检查 CPU tensor、主机标量回传和常见 NumPy 调用；该诊断不保证发现任意 Python/C 扩展计算，符号归属也不是代码来源的安全证明。
