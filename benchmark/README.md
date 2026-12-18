# 运行量化 Kernel Benchmark

[系统目录](../ARCHITECTURE.md) · [公开样例](../examples/quantbench/README.md) · [三题 Agent 流程](../src/qkbench/agent/qserve/README.md)

新一轮三题实验请看 [corpus-2 的输入、场景与复现方法](../docs/corpus-2.md)。

从仓库根目录运行。本目录含 GEMM、SwiGLU 两道原有任务和 [KV4 单步解码](qserve_kv4/README.md)。CPU 验收环境为 Python 3.11、PyTorch 2.11 CPU。H100 沿用 qkbench 环境的 Python 3.10 和 PyTorch 2.8+cu128。在私有开发环境安装本项目及 bench extra；原生提交还需要 Ninja、C++ 编译器，CUDA 提交需要匹配的 nvcc。GPU 共享环境可用 `PYTHONPATH=src`，依赖齐备时直接运行。

模型输入请看[工作负载生成与回放](../docs/workloads.md)。用 build-workloads 生成输入目录，evaluate --workloads 选择任务和分组。

## CPU 快速复现

下例将新结果写入一个空目录。生成的题包带有一个可独立执行的公共数据样例。

```bash
out=$(mktemp -d)
python -m qkbench.bench build-problem --task benchmark/qserve_gemm --out "$out/problem"
python "$out/problem/example.py"
python -m qkbench.bench package-python benchmark/qserve_gemm benchmark/solutions/cpu_gemm.py "$out/cpu.json"
python -m qkbench.bench evaluate --task "$out/problem" --set synthetic --solution "$out/cpu.json" --out "$out/cpu.jsonl"
python -m qkbench.bench package-python benchmark/qserve_swiglu benchmark/solutions/swiglu.py "$out/swiglu.json"
python -m qkbench.bench evaluate --task benchmark/qserve_swiglu --solution "$out/swiglu.json" --out "$out/swiglu.jsonl"
```

`--fresh-seeds` 为本次评测重抽样；实际 seed、输入来源及 policy 写入评测端记录。题包只导出公开样例和 workload 描述。worker 在临时目录中接收物化输入及输出规格，不接收评测端 seed、期望值和 oracle 源码。该协议与现有原型一样，提供进程级隔离。输出 JSONL 使用排他创建，重跑需给出新的文件名。

## 真实权重与 H100

用 R1 已验证的 `artifacts/qserve/layer.pt` 生成三个只含运行时权重的 safetensors 文件。缺少该文件时，可按 R1 的 [20 个 storage 来源与下载步骤](../docs/validation/qserve_real_checkpoint_validation.md) 提取公开检查点。装载器核对原 storage 哈希、融合次序、运行时张量哈希、组参数和合法码域。真实权重遵循发布模型的使用条件，源码仓库内只提供清单。下例的 QSERVE_SRC 指向含固定提交的 OmniServe checkout；准备与生成 native Solution 可在 CPU 机器完成。

```bash
mkdir -p artifacts/weights artifacts/solutions
python -m qkbench.bench prepare-weights "$R1_LAYER" artifacts/weights
python -m qkbench.bench package-baseline "$QSERVE_SRC" artifacts/solutions/official.json
python -m qkbench.bench package-python benchmark/qserve_gemm benchmark/solutions/tiled_gemm.py artifacts/solutions/tiled.json --triton
```

按项目资源规则选一块无其他计算进程的空闲 H100，显式设置单一物理卡号 `CUDA_VISIBLE_DEVICES`。本次实测设置 `TORCH_CUDA_ARCH_LIST=9.0`、`MAX_JOBS=2`、`CUDA_HOME=/usr/local/cuda-12.8`，路径优先使用 qkbench 的 Ninja 和 CUDA 12.8。在该节点使用 GCC 配套 libstdc++ 的进程级 LD_PRELOAD 解决 R1 记录的 ABI 差异。确认两次运行使用同一干净的 Git 提交、设备、软件和 policy。

```bash
python -m qkbench.bench evaluate --task benchmark/qserve_gemm --solution artifacts/solutions/official.json --device cuda --out "$out/baseline.jsonl"
python -m qkbench.bench evaluate --task benchmark/qserve_gemm --solution artifacts/solutions/tiled.json --device cuda --baseline-records "$out/baseline.jsonl" --out "$out/tiled.jsonl"
```

计时在预热后的默认流上用 CUDA events 覆盖整次 run，另存同步墙钟耗时。冷 L2 条件在区间外写过 2×L2 容量的缓冲；热条件重复调用同一组驻留输入。两种均为受控缓存政策。输出预分配、编译、生成、H2D 和外部预检在区间外；候选放进 run 的重排、工作区分配和 kernel 均在区间内。每种条件预热 10 次、采样 100 次，保存原始样本及 p10/median/p90。计时后复核输出，并在相同地址更换数据检查过期缓存。数据相关的跨调用缓存违反题面，该抽检只覆盖可观察的陈旧输出。

评测记录的 `persistent_torch_bytes` 是排除调用方输入输出后的 PyTorch 常驻分配增量；`peak_workspace_torch_bytes` 由独立重放取 allocator 高水位差，返回式提交的返回张量计入峰值。两者的可见范围不含外部分配器、驱动和寄存器。官方基线本身的记录没有比较对象，因此 speedup 为 null；配对候选记录含官方中位数、编译清单摘要和速度比。

## 扩展入口与来源

新任务的文件、接线位置和最小验收见[量化任务接入说明](adding-a-task.md)。已完成的首轮 Pilot 见[R4 提交轨迹与归档索引](../reports/quantbench/r4/trajectory.md)。

|部分|处理方式与理由|
|---|---|
|Definition / Solution / Workload 基础模型、shape 表达式|从固定 SOL-ExecBench 复制六个数据模块，保留其 Apache-2.0 头、LICENSE 和第三方 notices。两个 Definition 和四种 Solution 清单均经原始类和本地类双解析核对。|
|Workload、输入与 Builder|扩展 Workload 的 generated 输入类型、用途、来源、seed 和分布。运行时权重沿用 safetensors 路径/键表示；关联的 A 与 scale 由同一生成器产生。可执行任务的数值规则由 policy 文档显式选择。Builder 采用公开文件白名单。|
|Solution 与测量|参照 SOL 的 SourceFile、BuildSpec 和 Torch binding 装载多文件扩展；C++ 导出 `run`。QServe 的 .cu 和头文件按固定提交直接读取，原 pybind 文件仅重命名导出符号。复用本仓库环境过滤、worker 超时、GPU 资源检查和计时器。|
|Checker 与 Trace|本地实现可选择的 exact、uniform 1 ULP、SOL-style close 与聚合指标策略。通过 `--policy FILE` 切换，所有生效参数随记录保存。KernelBench-X 的三种指标按本地 FP64 统计口径复现，保留零向量约定。4u 作为单题离线对照，使用精确的舍入前实数。记录使用本项目的逐 workload JSONL schema v1。|
|添加任务|提供 definition.json（含 run）、workload.jsonl、题面正文与 policy.json；在 catalog 注册形状域，在 inputs 注册输入装载及独立真值。Loader、按声明顺序处理多个输出的 worker、Checker 和性能记录共享。Task 2 是这条路径的第二个使用者。|

固定源码与条款见 [SOL-ExecBench 数据与执行源码](https://github.com/NVIDIA/SOL-ExecBench/tree/a9fa0804c793d438e70850c33fe34426e66d53dd/src/sol_execbench)、[本地 SOL 许可证](../src/qkbench/bench/sol/LICENSE)、[OmniServe Apache-2.0](https://github.com/mit-han-lab/omniserve/blob/02b2925aa6fa3b92b06316a1524b7f38922cd9c8/LICENSE)。KernelBench-X 的公式对应固定提交 `fd4192293bf9a8c645327a9d46aa1e807f1f9cf2` 的 `utils/correction_utils.py`。SOLAR 仅引用硬件配置，不导入其运行时。完整 SOL 包的 Python ≥3.12、PyTorch 2.9 及 CUDA 13 生态依赖不进入本原型。

## Task 2 实测与 Pilot

在上述固定源码与 H100 环境下可从两个原始 CUDA 翻译单元打包 Task 2。binding 在 run 内分配中间 FP16 张量，按上游顺序调用两个原始 launcher。以下命令复用上文的输出与 Solution 目录。

```bash
python -m qkbench.bench package-baseline --task swiglu "$QSERVE_SRC" artifacts/solutions/official-swiglu.json
python -m qkbench.bench package-python benchmark/qserve_swiglu benchmark/solutions/fused_swiglu.py artifacts/solutions/fused.json --triton
python -m qkbench.bench evaluate --task benchmark/qserve_swiglu --device cuda --solution artifacts/solutions/official-swiglu.json --out "$out/official-swiglu.jsonl"
python -m qkbench.bench evaluate --task benchmark/qserve_swiglu --device cuda --solution artifacts/solutions/fused.json --baseline-records "$out/official-swiglu.jsonl" --out "$out/fused.jsonl"
```

[Task 2 实测](../reports/quantbench/r3/results.md) · [小规模 Pilot 配置与操作](../reports/quantbench/r3/pilot.md) · [Gemini 调研整合与 QKV 复核](../docs/research/workload/integration.md)
