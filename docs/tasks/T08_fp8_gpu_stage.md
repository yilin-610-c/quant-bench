# T08 FP8 GPU 阶段（v2，按审阅修订）

**预计**：2 天　**分支**：`feat/fp8-gpu`（从最新 main 开出）　**依赖**：合同 v0.1、T07（已合并 #26）　**状态**：阶段 A 已通过（2026-12-06），阶段 B/C 待执行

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

**发现（非阻塞，超出本任务允许修改范围）**：`harness/timing.py` 的 `Timer.batch` 在 CUDA + `measure=False` + `len(inputs) > warmup+1` 时，calibration 分支对 `self.flush`（None）调用 `.zero_()`，抛 `AttributeError`。正式评测只在 `measure=True` 下调用 batch，故不影响现有路径；该组合是独立脚本使用 `Session` 时才会触发的边界。本次脚本以 `warmup=1` 规避，建议另开小修（calibration 分支加 `flush is not None` 保护）。

## 阶段 B：Triton baseline（≤1 h）

- 实现 `src/qkbench/baselines/fp8_quant/triton_baseline.py`；`prepare` 为空，`run` 全部在 GPU 上，禁止 CPU 数值计算、禁止调用 reference/oracle、禁止缓存答案。
- 规则：每行每 128 元素 amax（BF16→FP32）→ `max(amax, fl32(1e-4))` → 阈值 scale `2^k` → `x*(1/s)` → RNE 到 E4M3FN；写出 codes/scales。
- 先用 `experiments/fp8_gpu/check_baseline.py` 跑见证（400/448/450、RNE tie、±0、零组、2^-20、尾组 100/200、极值），再跑完整 **dev 30 例**与 **hidden 32 例**（现有 fixtures，不修改），要求与 reference 逐位一致。
- 现有 checker 不改；六类 mutation 仍由现有测试拒绝。

验收：baseline 在见证、dev 30、hidden 32 上全部逐位通过；无 CPU 兜底；`audit_flags` 无异常。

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
