# T08 FP8 GPU 阶段（v2，按审阅修订）

> 早期原型任务书。本文保留立项时的验收条件；当前任务选择见[研究计划](../PLAN.md)，新增任务见[接入指南](../../benchmark/adding-a-task.md)。

**预计**：2 天　**分支**：`feat/fp8-gpu`（从最新 main 开出）　**依赖**：合同 v0.1、T07（已合并 #26）　**状态**：阶段 A（含补强）与阶段 B 已验收（2026-12-06），阶段 C 初测和 C2 大形状表征已执行

**预算**：≤3 小时 H100（含失败尝试；阶段 A ≤0.5 h，B ≤1 h，C ≤1.5 h）；单候选/单脚本超时 600 s；不调用付费 API，不接 agent 实验。

## 接入方式（先定范围）

**本任务不改 `harness/evaluate.py` 的 FP8 GPU 护栏**，也不改 agent。全部验证用独立脚本完成：

- 阶段 A：直接使用 `Session`/`Worker`（device='cuda'）；
- 阶段 B：用 `Session` + `harness.evaluate.run_case`（正确性，不经过 `evaluate()` 的 FP8 护栏）；
- 阶段 C：直接使用 `harness.timing.Timer` 做测量。

脚本放在 `experiments/fp8_gpu/`。把 FP8 正式接入 `evaluate`/agent 是后续独立任务（T10 草案另行提交），不在本任务里顺带改评测入口。

## 阶段 A：GPU ABI 验证（≤0.5 h）

脚本 `experiments/fp8_gpu/abi_check.py`，逐项检查并保存 JSON/日志：

1. **BF16 输入位保真**：构造含 subnormal、±0、最大/最小有限 BF16 的 X；用 GPU solution 按合同计算 codes，与父端 reference 逐位比较；位模式若在 staging 丢失，codes 会对不上。
2. **两个输出**：codes/scales 单次与 batch 往返，key、dtype、shape 正确。
3. **未写检测**：只写 scales 的 solution → codes 全 255，经 `FP8QuantTask.check` 应为 `nonfinite`；只写 codes 同理 scales 为 NaN。
4. **异步捕获（构造可观察的晚写）**：
   - 反例：在**第二条 stream** 上 `torch.cuda._sleep(cycles)` 后写 codes（或 scales），主 stream 不等待即返回；
   - 对照：同一写法加 `wait_stream`；
   - 分别覆盖 codes 与 scales 两个字段；
   - 只有在"无等待版本确实产生 early≠final 或哨兵残留"时，才把检测结果计为有效；若晚写恰好已提前完成，该次不计入。
5. **显存重放**：`run_peak` 与 `profile_run` 使用同一组输出重放，`run_extra_peak_bytes` 可读。
6. **C1/C2 回归**：C2 dev GPU smoke 25/25，结果结构与判定不变。

验收：脚本全部通过（含 async 的可观察前提）；C1/C2 smoke 通过；本阶段不测性能。

### 阶段 A 结果（2026-12-06，commit 85ca502）

环境：H100 80GB HBM3（GPU 2），torch 2.8.0+cu128，numpy 1.26.4，Python 3.10；本地复跑为 RTX 4060，torch 2.13.0+cu130。原始 JSON/日志在 `artifacts/fp8_abi/`（未入库）。

| 检查 | 结果 |
|---|---|
| 单次两输出（4×257 见证：400/448/450、RNE tie、±0、2^-20、极值） | 通过；key `codes/scales`，dtype `uint8/float32`，与独立 NumPy oracle 逐位一致 |
| 不同 shape（3×300，独立 `static_spec`） | 通过；输出 shape 由 spec 决定 |
| batch 往返（同 shape 两例） | 通过；逐例逐位一致，无 mutation，`run_extra_peak_bytes` 可读，diagnostic 有值 |
| 未写检测 | 仅写 scales → codes 全 255、判 `nonfinite`；仅写 codes → scales 全 NaN、判 `nonfinite` |
| 异步晚写（200M cycles，双字段、双例） | 无等待时两例两字段均 `stream_escape=True`；加 `wait_stream` 对照均为 `False`，可观察前提成立 |
| C2 GPU smoke | 25/25，判定与结构不变 |

用时：首次运行含失败诊断约 3 分钟；干净复跑 61 秒；累计 <5 分钟（预算 ≤0.5 h）。首次启动时 GPU 2 显示 42.7 GiB 已分配（0% 利用率，疑为他人瞬时任务），待其释放后复跑，两轮均通过；阶段 A 只判正确性。

**发现（非阻塞，超出本任务允许修改范围）**：`harness/timing.py` 的 `Timer.batch` 在 CUDA + `measure=False` + `len(inputs) > warmup+1` 时，calibration 分支对 `self.flush`（None）调用 `.zero_()`，抛 `AttributeError`。正式评测只在 `measure=True` 下调用 batch，故不影响现有路径；该组合是独立脚本使用 `Session` 时才会触发的边界。本次脚本以 `warmup=1` 规避；修复另列独立小项（见文末），不在阶段 B 里顺手改。

### 阶段 A 补强要求（2026-12-06 审阅，必须在进入阶段 B 验收前完成）

首轮结果只比较最终 FP8 输出，证据不足，需补三项：

1. **BF16 输入位直测（新探针，替代"由 codes 反推输入无损"）**：
   - 在 worker 内断言 `inputs['X'].dtype == torch.bfloat16`，并把输入的 **uint16 原始位**按字节原样带回父端，与父端期望位模式逐位比较。
   - 自带缓冲不够大（输入 2·M·K 字节，codes 只有 M·K 字节）：probe solution 在 `prepare` 重置计数器，分两次 `run` 各写 codes 缓冲的一半；父端拼接两半后比较。
   - 输入至少覆盖：±0、最小/最大非正规、最小/最大正规、正常随机值（BF16 位模式）。
   - **必须包含盲区见证**：把现有见证第 3 行的两个非正规数改成 ±0，最终 codes/scales 完全不变（已核实）；脚本同时记录 `code_level_blind=True` 与 `bit_probe_differs=True`，证明探针能看见最终输出看不见的输入损坏。这不表示已发现传输损坏。
2. **漏写检测链接正式 checker**：不再只用脚本内 `verdict()`。哨兵用例必须调用 `FP8QuantTask.check`（或 `run_case`），断言 `failure_category == 'nonfinite'` 且 `passed is False`；`verdict()` 只保留为独立对照。`task.py` 导入 reference/fixtures，需要 `ml_dtypes`：H100 上用内网镜像装到用户目录（`pip install --target ~/pydeps ml_dtypes==0.5.4`，不改共享 conda 环境），运行时 `PYTHONPATH=src:~/pydeps`，并记录版本。
3. **异步断言收紧为逐例、逐字段**：`wait=False` 时每个 case 的 `stream_escape_outputs[field]` 与 `stream_escape` 都必须为 `True`；`wait=True` 时必须都为 `False`。禁止 `all(flags) != wait` 这类"至少一例"的宽松写法。若某次无等待未产生可观察差异，记录该次无效并重试，不能算通过。

补强后重跑 `abi_check.py`（H100，空闲卡），提交 JSON/日志与代码 commit。

## 阶段 B：Triton baseline（≤1 h）

- 实现 `src/qkbench/baselines/fp8_quant/triton_baseline.py`；`prepare` 为空，`run` 全部在 GPU 上，禁止 CPU 数值计算、禁止调用 reference/oracle、禁止缓存答案。
- 规则：每行每 128 元素 amax（BF16→FP32）→ `max(amax, fl32(1e-4))` → 阈值 scale `2^k` → `x*(1/s)` → RNE 到 E4M3FN；写出 codes/scales。
- 先用 `experiments/fp8_gpu/check_baseline.py` 跑见证（400/448/450、RNE tie、±0、零组、2^-20、尾组 100/200、极值），再跑完整 **dev 30 例**与 **hidden 32 例**（现有 fixtures，不修改），要求与 reference 逐位一致。
- 现有 checker 不改；六类 mutation 仍由现有测试拒绝。

验收：baseline 在见证、dev 30、hidden 32 上全部逐位通过；无 CPU 兜底；`audit_flags` 无异常。

交付证据（缺一不可）：代码 commit；见证清单及逐位结果；dev 30/32、hidden 32/32 的计数与失败明细（如有）；运行环境（torch/Triton/numpy/ml_dtypes 版本、GPU 型号）；每次 H100 使用的起止时间与空闲判据；`ml_dtypes` 的安装方式（用户目录 `--target`，不改共享环境）。

### 阶段 A 补强与阶段 B 验收（2026-12-06）

实现位于 `feat/fp8-gpu-b`（`673c538` 补强，`11b12f6` baseline），只改 3 个允许文件，分支基于 `origin/feat/fp8-gpu`。Claude 独立复跑：H100（GPU 3），torch 2.8.0，Triton 3.4.0，numpy 1.26.4，ml_dtypes 0.5.4，commit `11b12f6`，`tracked_dirty=false`。

- **阶段 A 补强（14 项全过）**：bit probe 在见证、随机边界、冲零对照上 0 位差，worker 内 dtype 断言为 `torch.bfloat16`，两次调用输入地址稳定；盲区见证 `code_level_blind=true`、`bit_probe_differs=true`，差异仅 `[[3,1],[3,2]]`；哨兵经 `FP8QuantTask.check` 判 `nonfinite`，错误位置与 255/NaN 未写证据一致；异步逐例逐字段——无等待时目标字段全 `True`、另一字段全 `False`，有等待时全 `False`，未观察到差异会加大 cycles 重试。
- **阶段 B**：见证 9/9、dev 30/30（含 X0→X1→X0 三调用）、hidden 32/32，0 失败，`audit_flags` 空；225 s。Codex 首轮（numpy 2.2.6）同样全过，差异仅 numpy 版本。
- **代码审阅**：Triton baseline 每 (row, group) 一个 program；整数 RNE（normal 20 位截断加 tie 位，subnormal 按 2^-9 网格与 2^-10 中点）；scale 由指数位精确构造；符号取自 BF16 原始位（保 -0/下溢符号）；无 float8 隐式转换/饱和、无 CPU 数值运算、无缓存、`prepare` 为空。

**环境注意**：`pip install --target` 默认会把 numpy 2.2.6 一并装进目标目录并遮蔽环境自带 1.26.4；本次复跑用 `--no-deps` 装到独立目录后为 numpy 1.26.4。后续远程安装一律 `--no-deps` 并记录实际版本。

**结论**：阶段 A/B 验收通过，可进入阶段 C。阶段 C 仍须独占空闲卡、≤1.5 h，报告同时给出原始延迟与 `bw_sol_ratio`，并注明它不是 SOL-ExecBench 的 SOL-Score。`Timer.batch` 守卫仍为独立小项，待批准后实施，不阻塞阶段 C。

## 阶段 C：形状与测量（≤1.5 h，独占卡）

- **形状**：M ∈ {1, 64}，K ∈ {4096, 8192}（与 C1/C2 对齐）；可选 M=32。
- **口径**：5 warmup、60 样本、每次清 2×L2，median/IQR；记录 commit、GPU、驱动、torch/Triton 版本。
- **指标**：
  - 原始延迟（μs）与吞吐（元素/秒）；
  - 与 PyTorch eager（GPU 上、逐位一致）的加速比，仅作 baseline sanity；
  - **`bw_sol_ratio = (2MK + MK + 4MG) / (BW · t)`**，`G=⌈K/128⌉`，BW 取 3.35 TB/s。
- **口径警告（必须写进报告）**：
  - 此比例是"必要读写量 ÷ 理论带宽 ÷ 实测时间"，是**本地带宽模型**，**不是** SOL-ExecBench 的 SOL-Score；
  - 理论模型**不含启动开销**，而实测延迟**包含**启动开销；两者不能混写，报告同时给出原始延迟与模型比例，并注明该差异对 M=1 小 shape 尤其明显。

验收：四个形状各一组稳定样本；报告写明口径、局限与启动开销的影响。

### 阶段 C 结果（2026-12-06 初测，用户批准按"初始延迟与 eager 对照"记录）

两轮、四形状、两种实现全部逐位通过（1056 次调用），保留 960 个正式样本，H100 窗口 77 秒。结论口径：

- 四个官方形状的必要读写量对应 0.0037 / 0.0074 / 0.237 / 0.474 μs，实测中位数 6.5–11.9 μs；空调用 3.0–3.2 μs。**全部处于启动开销主导区**，`bw_sol_ratio` 仅 0.03%–6.2%，**不得解释为硬件利用率**。
- `1×4096` 中位数高于 `1×8192` 是抖动而非实现差异：两者 60 样本最小值同为 5.6–5.7 μs；该形状两轮中位数相差 24.5%。
- Triton/eager 加速比 7.7–15.6× 主要是"1 次 launch 对约 10 次 launch"，仅作 baseline sanity。
- 保留原始数据与两轮结果，不设 IQR 稳定性通过；小形状只报告中位数、IQR、最小值并标注 launch-bound。
- **C1/C2 现有协议、评分与历史结果不变**；本结论不改正式 workload。

## 阶段 C2：大形状基线表征（已执行，2026-12-08；≤20 min H100，仅表征，不进正式评分）

目的：在同一实现与同一 Timer 下，找到内核真正受带宽约束的区间，判断现有小形状能否区分内核质量。**不改已验收 kernel、checker、Timer，不改题卡形状与评分。**

### 预先固定（写死，跑完不改）

- **形状**（K 固定 8192，M 递增）：`(64, 8192)`、`(256, 8192)`、`(1024, 8192)`、`(4096, 8192)`。按既定公式复算，必要读写量为 1.59 / 6.36 / 25.43 / 101.71 MB，本地带宽模型时间为 0.47 / 1.90 / 7.59 / 30.36 µs。
- **重复**：先跑一遍**不计入**的完整预览（同形状、同顺序，用于拉升时钟与编译），再跑**恰好两轮**记录；两轮全部保留并分别报告，不因结果好坏增删轮次。任一轮失败则修因后整轮重跑，不单补某个形状。
- **顺序**：两个方向交替——第 1 轮 M 递增，第 2 轮 M 递减；两轮顺序写入 JSON。每个形状内仍按 `measure.py` 现有规则交替两实现。
- **估计量**：中位数为主，同时保留 IQR、最小值（`min_us`）与全部原始样本；不删离群、不扣空调用、不做 Graph/自动调优。
- **种子**：沿用 `20261206 + 形状下标` 的规则；输入生成方式不变。
- **正确性**：每个形状、每种实现的每次调用都要过正式 checker 与输入位检查；失败即停。

### 允许改动

仅 `experiments/fp8_gpu/measure.py`：增加 `--suite c2`（或等价的形状预设）与 `min_us` 指标输出；默认行为与阶段 C 结果保持不变。新增 `reports/fp8_quant_baselines.md` 一节。禁止改 `triton_baseline.py`、`check_baseline.py`、`abi_check.py` 的既有判定、`harness/timing.py`、任务卡、评分。

### 资源与停止条件

- 单形状 66 组输入，最大 64 MB/组；显存峰值约 6.5 GB。预期每轮 <10 s 计算 + 生成时间，**总 GPU 窗口 ≤20 min**（含失败尝试）。
- 若 `4096×8192` 内存或生成时间明显超预期，去掉该形状并记录，不用更小替代。
- 若大形状仍显示 launch 主导（最小延迟与 64×8192 接近）→ 如实记录，不继续加形状。

### 交付

JSON/日志（每轮、每形状、每实现的中位数/IQR/最小值/全部原始样本/时钟与 GPU 状态）、一页结果与结论、H100 起止时间。

### 执行结果

四个形状均完成预览和两轮记录。最大形状 4096×8192 的必要读写量为 **101.71 MB**，模型时间为 **30.36 µs**。两轮 Triton 中位数为 163.296 / 163.456 µs，必要读写量的本地模型比值均约 **18.6%**。第 1 轮中位数 163.3 µs 与模型 30.4 µs 的差距不能只归因于单次启动。每个 program 处理 128 个元素，一次启动包含 262,144 个 block；派发与 SM 占用是否受限尚未验证。目前尚不足以确认 HBM 带宽瓶颈、声称接近带宽上限或给优化内核排序。逐轮结果见[基线报告](../../reports/fp8_quant_baselines.md)。

## 独立小项：`Timer.batch` calibration 守卫（待单独批准，不并入阶段 B）

**问题**：CUDA + `measure=False` + `len(inputs) > warmup+1` 时，`harness/timing.py` 的 calibration 分支在 `self.flush is None` 上调用 `.zero_()`。

**允许修改**：仅 `src/qkbench/harness/timing.py` 的 calibration 分支——加 `self.flush is not None` 保护（或在 CUDA 下始终分配 flush）；新增一个回归测试：CUDA 可见时，`measure=False`、`warmup=1`、3 个输入的单输出 batch 不抛异常，`calibration_empty_call_us` 为 `None` 或数值；CPU 路径断言不变。

**禁止**：`measure=True` 的事件顺序、flush 次数、时序口径；C1/C2 合同/结果/缓存；FP8 语义。

**验收**：完整 pytest 通过；C1/C2 dev smoke 25/25；`abi_check.py` 去掉 `warmup=1` 规避后仍通过。

## 修改范围

- 允许：`experiments/fp8_gpu/{abi_check,check_baseline,measure}.py`；`src/qkbench/baselines/fp8_quant/triton_baseline.py`；`docs/harness.md` 一小节（口径说明）；LOG/PLAN。
- 禁止：`harness/evaluate.py` 的 FP8 护栏、agent 任何文件、合同语义、checker/fixtures/reference/oracle 判定、C1/C2 文件、hidden 使用规则。

## 停止条件

- ABI 缺陷需要改公共层或合同语义 → 停下报告。
- 累计 H100 使用将超过 3 小时（含失败尝试）→ 停下报告。
- baseline 无法逐位通过 → 先定位规则实现问题，不放宽判定。
- async 反例无法构造出可观察差异 → 记录该局限，不声称"检测已验证"。

## 交付

1. 三个阶段各自的脚本、原始结果与日志（含每次 H100 使用时长）。
2. LOG 一条；PLAN 第 7 节状态更新。
3. 一页报告：延迟/吞吐/加速比/`bw_sol_ratio` 表 + 口径与局限。
