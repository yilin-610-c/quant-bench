# Harness v1 使用说明

> 早期 C1/C2、FP8 执行协议。QServe 使用单入口 run、默认 CUDA 流及冷/热两种测量，详见[运行说明](../benchmark/README.md)。

在仓库根目录设置 `PYTHONPATH=src`，使用已有 Python 环境：

```bash
python -m qkbench.harness.evaluate --include-baselines --task c2 --solution src/qkbench/baselines/c1c2/triton_w4.py --split dev
python -m qkbench.harness.evaluate --include-baselines --task c1 --solution src/qkbench/baselines/c1c2/torch_fp64.py --split hidden --device cpu --no-timing
```

Python 入口是 `evaluate(task, solution_path, split, device, *, seed=None, timeout=120, measure=True, output_dir="results")`；task 可为 c1/c2 或实现 Task 接口的对象。CPU 不跑 GPU workload。hidden 默认现场随机 seed，也可显式传 seed 复现。
提交导出 `prepare(weights, static_spec)`、`run(ctx, inputs, out)`、`release(ctx)`；输入是目标设备上的 tensor 字典，run 写满 out。题面和模板在 `src/qkbench/tasks/`。

父进程保留答案；子进程在 prepare 后才收到激活，使用环境变量白名单、临时目录和超时进程组清理。子进程的独立运行包只含 worker/timing、公开数据类型；仅可信 baseline 评测显式加 `--include-baselines` 时复制 baseline，不含 tasks 或父进程评测器，直接及 importlib 动态导入 reference/oracle 均失败。这是常见误用缓解，不是文件系统隔离。
失败类别：build_error、runtime_error、timeout、wrong_shape_dtype、nonfinite、numerical_mismatch、input_mutation、stream_escape、suspicious_timing、cpu_fallback。父进程 oracle 分歧直接报错。

每次运行生成 `results/<时间>/result.json` 和 `feedback.txt`：

| 字段 | 含义 |
|---|---|
| task / split / seed / environment | 任务、分区、复现 seed、commit/dirty、GPU/驱动和软件版本 |
| summary / elapsed_seconds | 通过状态、用例数、失败类别计数、评测耗时 |
| cases | dev **和 hidden** 的名称、tags、shape、逐调用检查、报错、prepare/first_run |
| workloads | 检查结果、原始 GPU 样本、median/IQR、calibration_empty_call_us、SOL、score_eligible |
| workloads[].verification | 缓存命中、源码版本、精确检查的调用下标和两档检查口径 |
| custom_kernel / workloads[].diagnostic | 额外一次计时外 profiler 的自写 kernel 标记、符号/时长依据；未测为 null，口径见 [agent 说明](agent.md) |

**result.json、API 返回值和 CLI JSON 是研究者的完整记录；只有 feedback.txt / feedback(result, level) 给 agent。** hidden 原始记录保留 seed、逐用例细节及错误，反馈只给汇总。`results/`（包括 `.cache/`）不能放在 agent 能读取的位置；部署 agent 时应通过 `--output` 指向研究者私有目录，不能把 CLI JSON 直接交给 agent。

正确性阶段保持全部 reference/oracle 精确核验和 2-ULP（FP32 相邻可表示数之间的步数）检查。性能默认 M∈{1,64}、N=K=4096：预先在 worker 准备所有输入、NaN 输出和 hash；first run 单列，之后写 L2 缓冲区预热设备至少 200 ms（device_warmup_ms），再执行 5 次 warmup、60 次稳态。循环内每轮清 2×L2，用当前 stream 的 start/run/stop 事件计时；stop 后立即排队拷回主机，循环后同步并与最终输出比较，NaN 或不一致记 stream_escape。正确等待当前 stream 的旁路工作可通过；IO/hash/输出检查都在循环外。记录一次空调用作为测量下限；稳态逐调用墙钟时间为 null，避免把排队时间误当执行时间。IQR 为第 75 与第 25 百分位之差。
性能每次输出做有限值及 FP64 向量化结果的 4-ULP 筛查；随机 3 次加最后一次另做精确 2-ULP 检查，其答案仍用独立 oracle 抽样交叉验证。答案按 task/seed/shape/reference 源码 hash 缓存至输出根目录 `.cache/`，还纳入调用数和生成器版本；命中后复用完整输入与答案，随机精确下标随该缓存保留；父进程后台生成与正确性阶段重叠，计时前全部等待完成，避免 CPU 争用。dev seed 固定，重复评测可复用；正确性阶段不使用此放宽筛查。
SOL 为 max(外部字节数/带宽, 2MNK/稠密 INT8 峰值)，参数来源见 `devices.json`；低于 0.8×下界不计分。未知设备/CPU 的 GPU 指标为 null。

T03 扩展：API 可传 `workloads=[Workload(...)]`，CLI 可用 `--workload-m 1 16 64 256`，默认 workload 不变。
`--perf-reference-only` / `perf_reference_only=True` 是研究者显式选择的性能参照模式：跳过合同用例及数值距离判定，仍检查性能输出形状、FP32 dtype、有限值、输入修改和 stream 完成；`passed`/`passed_cases` 为 null，`execution_passed` 仅表示执行检查通过，`score_eligible=false`、`sol_ratio=null`。默认模式不变，不得把该模式计入正确率。FP16 参照在统一 run 边界内计入激活转换、F.linear 和输出写回，不宣称覆盖合同的极端 scale 域。

`memory.prepared_extra_bytes` 是 canonical 权重及 harness 缓冲区已分配之后，prepare 返回时 PyTorch CUDA allocated bytes 的增量；`memory.run_extra_peak_bytes` 是输入、输出已分配后，相对 run 前基线的峰值增量（含懒分配的持久空间）。峰值通过计时结束后重放最后一次输入测量，输出检查仍使用原计时调用的输出。两者分开报告，非 PyTorch 分配不可见，CPU 写 null。`configuration` 是可选的候选配置说明，只作诊断，不用于判定或计分。

使用指定 Python 环境并设置 `PYTHONPATH=src`，运行 `python -m qkbench.baselines.c1c2.benchmark check`、`profile`、`measure`。默认保存至 `artifacts/c1c2-baselines/`：check 覆盖五个符合合同 baseline 的 C1/C2 dev/hidden；measure 对六个 baseline 的四种 M 独立运行三轮、轮换 baseline 顺序，每轮新建 worker 并重新 prepare，保留 5 次 warmup 和 60 个稳态样本。性能以 baseline/task/M/repeat 为单位，每次评测后立刻写结果和原子更新索引，默认共 144 次；`--baselines`、`--tasks`、`--ms` 可筛选，进度包含完成/跳过及预计剩余时间。原始结果使用相对路径，可同步回本机；同 commit、GPU 型号、驱动和软件版本下自动续跑（成功项跳过、失败/缺失项重跑），旧格式索引或环境变化须换 `--output` 目录。代码须已提交。API 的可选 `cache_dir` 供 sweep 在组合间共享答案缓存，默认行为不变。报告 run median 的三轮中位数和 min–max，不混合三轮的采样。

每个性能 workload 的 `gpu_state.before/after` 在整个计时批次前后采集，包含 GPU 利用率、pstate、当前/最高 SM 和显存频率（MHz）、`clocks_throttle_reasons`、其他计算进程数；排除评测父进程与 worker，不保存 GPU UUID。新驱动的 clocks_event_reasons 归一到同一字段。CPU 或不可测字段为 null 并记录原因，采集不进入计时循环。benchmark 的 measure/profile 先在持续短负载下采三次状态，要求负载前 GPU 无活动、无其他计算进程、P0 且 SM ≥ 最高频率的 80%；未知状态也拒绝。前后快照只作诊断，不能保证共享卡在整个 sweep 期间始终独占。H100 操作见 [hpc.md](hpc.md)。

standard 反馈展示 dev 名称、shape、最大 ULP、误差行列、截断报错和计时；minimal 只给状态和失败类别。hidden 两档都过滤名称、shape、seed、输出和报错细节。

异步 CUDA 设备错误（越界访问、地址未对齐、非法指令、device-side assert、launch failure）按候选 runtime_error 处理，报错注明异步归因；立即结束这份候选的评测并销毁 worker，agent 可继续下一轮。CUDA OOM 仍按 unknown 处理，在故障记录的 `gpu_state.on_failure` 中保存当时的 GPU 状态及其他计算进程数（排除 worker 和评测父进程）；不可测时写 null 并说明原因，供人工判断。

## FP8 独立性能初测（T08 C）

`experiments/fp8_gpu/measure.py` 固定已验收的 Triton baseline，与按 `[M,G,128]` 批量归约及广播的 PyTorch eager 比较；正式 GPU 评测入口仍关闭。先用正式逐位 checker 检查 9 个边界见证及每个形状，再对相同的 66 组 BF16 输入使用现有 `Timer.batch(measure=True)`：首调用单列，5 次预热，60 个正式样本；每次清理 2×L2。编译、输入/答案与调用者输出缓冲准备、清缓存、正确性检查、stop 事件后的主机捕获均在计时区间外；run 内 eager 临时张量、类型转换与输出写回计入延迟。批次结束后逐位检查全部 66 次输出，同时检查输入原始位及逐字段 stream escape。保留原始样本，不删异常值、不扣空调用时间，不使用 CUDA Graph。

吞吐为 `MK / median_seconds`；PyTorch 加速比为 `eager_median / triton_median`；`bw_sol_ratio = (3MK + 4MG) / (3.35e12 × median_seconds)`，`G=ceil(K/128)`。该比例是必要读写量的本地带宽模型，**不是 SOL-ExecBench 的 SOL-Score**，也不等于实际 HBM 带宽利用率。模型不含启动开销，现有 Timer 的 run 延迟含启动及流中可见的主机发射等待；M=1 尤其受影响。原始 JSON 的 `passed` 仅表示数值、输入、捕获与 GPU 独占检查通过，不代表样本稳定性验收。初测结果及复现命令见 [报告](../reports/fp8_quant_baselines.md)。
