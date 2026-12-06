# T08 FP8 GPU 阶段

**预计**：2 天　**分支**：`feat/fp8-gpu`（从最新 main 开出）　**依赖**：合同 v0.1、T07 CPU 阶段（已合并 #26）　**状态**：待用户批准后启动（H100 已授权）

**预算**：≤3 小时 H100（阶段 A ≤0.5 h，B ≤1 h，C ≤1.5 h）；全程不调用付费 API，不接 agent 实验。

## 阶段 A：GPU ABI 验证（≤0.5 h，先做）

目的是确认 T07 的多输出 ABI 在 CUDA 上成立，且 C1/C2 行为不变。写一个脚本，逐项检查并保存日志：

1. **BF16 输入位保真**：构造含 subnormal、±0、最大/最小有限 BF16 的 X；核对 worker 收到的 BF16 缓冲位模式与 fixture 一致。
2. **两个输出**：`codes`(uint8)+`scales`(fp32) 单次与 batch 均完整往返；key 为 `i/name`。
3. **哨兵与未写检测**：候选完全不写时，codes 保留 255、scales 保留 NaN，检查判 `nonfinite` 而不是通过。
4. **异步捕获**：pinned capture 与最终输出一致；在另一 stream 无 wait 写输出 → `stream_escape=true`；加 `wait_stream` → false（正反例都要有）。
5. **显存重放**：`run_peak` 与 `profile_run` 用同一组输出重放，结果可读。
6. **C1/C2 回归**：C1/C2 GPU dev smoke 通过，结果结构与判定不变。

验收：脚本全部通过；C1/C2 GPU smoke 通过；本阶段不测性能。若发现 ABI 缺陷，停下报告，不在本任务里改合同。

## 阶段 B：Triton baseline（≤1 h）

实现符合合同 §5–§6 的 Triton kernel，作为 FP8 题的 baseline：

- `prepare` 为空；`run` 内全部在 GPU 上完成，禁止 CPU 数值计算、禁止调用 reference/oracle、禁止缓存答案。
- 规则：每行每 128 元素求 amax（BF16→FP32）→ `max(amax, fl32(1e-4))` → 阈值 scale `2^k` → `x*(1/s)` → RNE 到 E4M3FN；写出 codes 与 scales。
- 先跑见证（400/448/450、RNE tie、±0、零组、2^-20、尾部 100/200、极值），再跑完整 dev 32 与 hidden 32，要求与 reference **逐位一致**。
- 现有 checker 不改；六类 mutation 仍应被拒绝（用 T07 的测试即可）。

验收：baseline 在全部 dev/hidden/见证上逐位通过；`audit_flags` 无异常；无 CPU 兜底。

## 阶段 C：形状与测量（≤1.5 h，独占卡）

- **形状**：M ∈ {1, 64}，K ∈ {4096, 8192}（与 C1/C2 对齐）；可选 M=32 作补充。
- **口径**：5 warmup、60 样本、每次清 2×L2，取中位数与 IQR；记录 commit、GPU、驱动、Triton/torch 版本。
- **指标**：
  - 延迟（μs）与吞吐（元素/秒）；
  - 与 PyTorch eager 实现（GPU 上，逐位一致）的加速比，作为 baseline 的 sanity 对比；
  - **`bw_sol_ratio`**：必要读写量 /（H100 带宽 × 实测时间），
    `bytes = 2·M·K`（BF16 读）+ `M·K`（codes 写）+ `4·M·G`（scales 写），`G=⌈K/128⌉`；带宽取设备 profile 的 3.35 TB/s。
- **命名区分**：本项目的 `bw_sol_ratio`（以及 C1/C2 的 "SOL 比例"）是"理论下界 ÷ 实际耗时"的本地比例；**不是** SOL-ExecBench 的官方 SOL-Score（后者按其评分方法与默认配置定义）。报告中分别命名，不混用。

验收：四个形状各一组稳定样本；报告写明口径与局限（带宽为理论峰值、未计 launch 开销）。

## 修改范围

- 允许：新增 `src/qkbench/baselines/fp8_quant/triton_baseline.py`（或同等路径）、`src/qkbench/tasks/fp8_quant/performance.py`（形状与 SOL 定义）、必要的测试、`docs/harness.md` 一小节、LOG/PLAN。
- 禁止：合同语义、checker/fixtures/reference/oracle 的判定、C1/C2 任何文件、agent 协议与题面、hidden 使用规则。

## 停止条件

- ABI 缺陷需要改公共层或合同语义 → 停下报告。
- GPU 预算将超过 3 小时 → 停下报告。
- 发现 baseline 无法逐位通过 → 先定位是规则实现问题还是合同问题，不靠放宽判定解决。

## 交付

1. 阶段 A 脚本与日志；阶段 B baseline 与逐位结果；阶段 C 测量表与原始样本。
2. LOG 一条（含每次 H100 使用时长）；PLAN 第 7 节状态更新。
3. 报告一页：延迟/吞吐/加速比/`bw_sol_ratio` 表 + 口径与局限。
