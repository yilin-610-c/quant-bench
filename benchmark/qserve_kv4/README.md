# KV4 解码任务的运行方法

[任务依据与边界](design.md) · [公开计算要求](problem_body.md) · [状态核对](../../src/qkbench/bench/kv4.py) · [独立计算](../../src/qkbench/bench/kv4_oracle.py)

[当前判据和选版](../../docs/kv4-joint.md) · [早期状态复位试验](../../docs/kv4-validation.md)

使用普通 Llama 和 QServe 模型的投影时，参见[工作负载生成与回放](../../docs/workloads.md)。合成用例仍可单独运行。

本题是第三个可执行任务。独立运行可以核对结果，冻结的 corpus-2 另支持 H100 计时。没有改变前两题的判据。

```bash
export PYTHONPATH="$PWD/src"
out=$(mktemp -d)
task=benchmark/qserve_kv4
python -m qkbench.bench build-problem --task "$task" --out "$out/kv4"
python "$out/kv4/example.py"
python -m pytest -q tests/test_kv4.py
```

题包中的 `solution.py` 是签名模板。用完整实现替代模板后执行以下命令。包装命令默认接收传入 Y 的形式。以下示例在 CPU 运行，GPU 程序需要按[共享节点规则](../../docs/hpc.md)选择空闲 H100 并加 `--device cuda`。

```bash
python -m qkbench.bench package-python "$task" "$out/kv4/solution.py" "$out/submit.json"
python -m qkbench.bench evaluate --task "$task" --solution "$out/submit.json" --out "$out/public.jsonl"
```

- `matched` 和 `accepted` 均合格，分别表示完全吻合和符合允许的变化。`review` 表示写回尚未解释，`failed` 表示明确失败。这两种状态均无选版资格。
- 一条公开 workload 对应两份同形状输入，每份从相同状态回放两次。每次检查当前输出与实际写回缓存。读回时下一步计算由评测端完成。固定模型投影只有一份输入，仍重置两次。
- 使用 `--fresh-seeds` 生成新合成输入。仅在最终提交锁定后使用。使用 `--kv4-projections "$PROJECTED" --split holdout` 可重放已采集的 4 份 Llama 第 0 层 FP16 投影，要求每份有 67 行且每行 6144 列。这里的历史由独立实现重建。
- 默认对照通过 `python -m qkbench.bench package-baseline --task kv4 "$OMNISERVE" "$out/native.json"` 构造。默认 `gpu-v1` 采用中期复测的 [GPU 页表适配器](../solutions/kv4_gpu_v1/)，调用 OmniServe `02b2925` 的原始注意力计算。在本题限定的短序列下，适配器在 GPU 上准备页表和实际长度，用页容量上界选择执行路径，直接返回结果。计时包含适配工作。原始归档需显式指定 `--adapter original`。详见[会话和基线目录](../../src/qkbench/agent/qserve/README.md)。只在受控环境运行审核过的提交，子进程不构成文件系统沙箱。
- [完整套件](../../docs/corpus-2.md)包含 5 个计时场景和 5 个只检查正确性的场景。计分前需准备与当前版本一致的 H100 基线。历史记录仍按当时的诊断协议解释。
