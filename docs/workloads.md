# 从模型输入到三道 QServe 题的工作负载

新一轮三题实验请看 [corpus-2 的输入、场景与复现方法](corpus-2.md)。 下文保留早期回放协议。

从同一批文章出发，各模型分别分词、执行。任务只复用与自己接口相容的数据。生成一次后，多个提交可以反复读取相同的输入。**不带 `--workloads` 时，原题包、合成输入、随机私测和计时流程保持原样。**

## 输入怎样流动

```text
文章清单（先按文章分开发集和留出集）
 ├─ 浮点模型，同次前向中的 Gate 和 Up
 │   ├─ 同行转 FP16 并拼接 ──────────────────→ Task 2 · SwiGLU + A8
 │   └─ Llama-3-8B 第 0 层，宽 14336
 │       由可信计算生成 INT8 码和行尺度，加 G128 权重 → Task 1 · Down GEMM
 └─ Llama 第 0 层，位置旋转前的 Q、K、V
     ├─ 普通 Llama 浮点投影
     └─ QServe 逐通道 W4A8 投影（CPU 重建或原生 CUDA）
         各自从历史位置重建四位缓存，另留下一步读回 → KV4 · 单步解码
```

Task 1 和 Task 2 独立判定。Task 1 接收可信程序算出的码和尺度，避免将一个提交的错误传给另一题。G128 指每 128 个权重一组。现有下投影组合了浮点模型激活与另行核验的 G128 权重，日志标为 `hybrid-coverage`。这里没有重放量化模型的整条计算链。

KV4 题内对当前 Q、K 做旋转位置编码（RoPE）。历史 K 在构建缓存时已经按各自位置旋转，V 保持原值。每组最多 4 篇文章，依次取历史长度 1、32、63、64，保留当前和下一位置。每篇需 67 个投影位置，分组按清单顺序。相同顺序有助于复现相同的页表。仅重建历史，不声称采集了服务端真实页表、流量或预填充写回。

## 已有数据怎么跑

从仓库根目录执行，使用 [benchmark 环境](../benchmark/README.md)。`CORPUS` 指向生成好的目录。每次选择一个分组，`dev` 用于开发，`holdout` 用于留出回放。以下为 CPU 参考自检，无需 Agent、网络或 GPU。

```bash
export PYTHONPATH=src
out=$(mktemp -d)
for task in swiglu gemm kv4; do
  opt=()
  if [[ "$task" = gemm ]]; then opt+=(--hybrid-down); fi
  python -m qkbench.bench evaluate --task "benchmark/qserve_$task" \
    --workloads "$CORPUS" --split dev "${opt[@]}" --check-reference \
    --out "$out/$task.jsonl"
done
```

- Task 1 默认从 `artifacts/weights` 读取已核验的下投影。也可传 `--weights 目录`，见[权重准备](../benchmark/README.md)。`--hybrid-down` 必须显式指定。
- 评测已有提交时，把 `--check-reference` 换成 `--solution 路径.json`。每次使用新的输出文件。切换到留出组用 `--split holdout`。
- 合成和边界用例仍按题目中的 `workload.jsonl` 生成。省略 `--workloads`、`--split` 和 `--hybrid-down`，用 `--set synthetic` 与相同提交分别运行。两组记录按来源分别解释。
- 固定输入不能搭配 `--fresh-seeds`。所有新记录都标有 `scored=false`，不并入正式分数。旧版 [FFN 配对清单](captured-workloads.md) 和 [KV4 投影目录](../benchmark/qserve_kv4/README.md) 仍可单独回放。

## 从头采集和构建

### 1. 准备本地模型与文本

只回放时无需 Transformers。另建采集环境时可安装 `pip install -e '.[capture]'`。采集器禁用远程模型代码，只读取本地权重。不要修改共享环境。文章清单为每行一个 JSON 对象，至少包含 `document_id`、`request_id`、`text` 和 `split`。每条请求有独立编号。文章、文本和同一模型的输入前缀不能跨组重复。原始数据仅保存在私有目录。

### 2. 分别采集需要的输入

下例用 Bash。将 `REQUESTS`、`LLAMA`、`QWEN`、`QSERVE` 指向相应文件或模型目录。输出子目录须为新路径。只做某一道题时，可省略无关采集。

```bash
export PYTHONPATH=src HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES=""
run=$(mktemp -d)
collect() {
  python -m qkbench.bench.collect --requests "$REQUESTS" --threads 4 "$@"
}
collect --kind ffn --model "$LLAMA" --layers 0 16 31 --out "$run/llama"
collect --kind ffn --model "$QWEN" --layers 0 18 35 --out "$run/qwen"
collect --kind llama-qkv --model "$LLAMA" --out "$run/fp"
collect --kind qserve-cpu --model "$QSERVE" --out "$run/quant"
```

- `ffn` 从 Llama 或 Qwen2 架构的前馈网络中同时保存 Gate、Up 和实际下投影输入。默认 32 个预填充位置，再逐次输入 4 个原文后续 token。这个过程称为 teacher forcing。可用 `--prefill`、`--decode` 调整。SmolLM2-1.7B 适用层为 0、12、23 等，已用同一路径验证。
- `llama-qkv` 读取 Llama-3-8B 分片权重，第 0 层以 FP32 计算，再转 FP16。首次复现实验固定为 4 个 CPU 线程。不同线程数可能改变少量舍入结果。
- `qserve-cpu` 读取 Llama-3-8B-Instruct-QServe 逐通道检查点。使用嵌入、输入层归一化、逐 token A8 和实际四位投影权重，按[上游线性层](https://github.com/mit-han-lab/omniserve/blob/02b2925aa6fa3b92b06316a1524b7f38922cd9c8/omniserve/modeling/layers/quantized_linear/w4a8_linear.py)还原布局。归约和舍入可能与 CUDA 不同。若 SmoothAttention 缩放已融入权重，读取投影时会保留其作用，不再施加一次。检查点本身不足以确认具体校准配置。
- `qserve-native` 采用对应环境中已安装的 OmniServe 归一化和逐通道 W4A8 CUDA 算子。按[集群规则](hpc.md)先确认空闲，再用 `CUDA_VISIBLE_DEVICES="$GPU" "$QS_PYTHON" -m qkbench.bench.collect --kind qserve-native --model "$QSERVE" --requests "$REQUESTS" --out "$run/native"`。仅提取第 0 层投影。CPU 重建和原生投影的来源标识始终分开。

**如何选择 QServe 投影。** 需要与上游对齐时，优先选原生采集。命令 `--kind qserve-cpu` 现在标记 `qserve-cpu-v2`。归一化按 [OmniServe 的逐通道路径](https://github.com/mit-han-lab/omniserve/blob/02b2925aa6fa3b92b06316a1524b7f38922cd9c8/kernels/csrc/layernorm_kernels.cu) 执行，分子减均值，分母用原输入的二阶矩。每个线程的局部和按 FP16 累加，再做 FP32 归约。CPU 仍可能有少量舍入差异。旧清单中的 `qserve-cpu` 继续按原值重放，保留为历史近似。三种来源分别分组，不应合并统计。

要将两种新投影放进同一份目录，在下一步同时传入 `--source "$run/quant" --source "$run/native"`。对照同一请求时，检查模型版本、文本与分词标识，保持清单顺序不变。详见 [KV4 独立诊断](kv4-validation.md)。

### 3. 生成可搬移的评测输入

在装有 bench 依赖的环境运行。每个 `--source` 指向一份原始采集目录。也可以直接读取早期 WorkloadLab 生成的 FFN captures 或普通 Llama projected 目录。

```bash
export CORPUS="$run/corpus"
python -m qkbench.bench build-workloads --source "$run/llama" --source "$run/qwen" \
  --source "$run/fp" --source "$run/quant" --out "$CORPUS"
```

生成时先核对 Gate 和 Up 能否复原同次前向的下投影输入，再转为题目所需的 FP16。QKV 必须是旋转前的第 0 层投影。检查维度、有限性、来源、分组和重复记录，最后才写出清单。构建失败后用新目录重试。

| 产物 | 用途 |
|---|---|
| 原始采集目录的 identity.json | 记录模型文件摘要、采集方式和软件版本。仅采集时使用。 |
| corpus/summary.json | 各组可用调用数、KV4 请求步数及清单摘要。 |
| corpus/manifest.jsonl | 每份输入的模型、层、文档编号、分组、来源和内容摘要。 |
| corpus/*.safetensors | 仅含 X 或 QKV。无文章原文、token 序列、参考输出或候选答案。 |
| 评测结果 JSONL | 记录实际任务、输入变换、位置、检查项、程序和环境。KV4 同时检查状态和后继读回。 |

可将整个 corpus 目录搬到评测机。Task 1 的大权重单独保存。构建输入不等于公开输入，原始清单、评测数据和结果不得打进 Agent 题包。

## 性能测量边界

Task 1 和 Task 2 默认只做正确性回放。要在空闲 H100 上试测已审核的提交，使用 `--solution` 并增加 `--device cuda --set performance`。沿用现有预热、计时、冷暖缓存和测后检查。计时外换用同一分组、同模型版本、同层和同位置的另一篇文章，核对输入确实发生变化。缺少第二份数据时拒绝计时。速度比仍要求原有的官方基线、相同输入和干净且匹配的代码环境。KV4 暂不接受性能请求。

模型样本用于观察特定投影的数值和张量关系，合成样本用于扩大形状和边界覆盖。重复使用过的文章留出组可验证重放，不能当作从未查看的最终私测。一次自检通过也无法证明新输入能发现更多 Agent 错误。
