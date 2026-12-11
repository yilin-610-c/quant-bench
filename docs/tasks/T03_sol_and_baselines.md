# T03 C1/C2 的 SOL 下界与强 baseline

> 早期原型任务书。本文保留立项时的验收条件；当前任务选择见[研究计划](../PLAN.md)，新增任务见[接入指南](../../benchmark/adding-a-task.md)。

**预计**：2 天（强 baseline 部分最多 1 天，到时间还没达到目标就停下来报告） **分支**：`feat/c1c2-baselines` **依赖**：T02

## 背景

M5 测得的三个实现，在 H100 上只达到理论下界的约 1%（C2，M=1：下界约 2.6 μs，实测 245–800 μs）。Claude 在本机 4060 上的小实验（2026-10-22）发现：

- C2 的激活量化由 6–9 个 PyTorch 小算子组成，单这一步就要 100 μs 以上，几乎全是 launch 开销；
- `triton_w4` 只改 tile 配置（`BN=16, num_warps=2, num_stages=4`）就快了约 1.4 倍，但仍比 4060 的带宽下界（约 34 μs）慢约 4 倍。

baseline 太弱，agent 的"加速比"就没有意义。这个任务要建立可信的性能参照系。

## 要求

1. **SOL 计算**：在 `tasks/c1c2` 中实现 `sol(workload, device)`。
   - 字节数 = canonical 权重（`qW + b + z + sW`）+ 激活输入（C1 为 `A + sA`，C2 为 `X`）+ 输出 `Y`；
   - 运算数 = `2MNK`；
   - 下界 = max(字节/带宽, 运算/INT8 峰值)。
   - 用 `docs/primer_zh.md` 第 2 节的数字做单元测试（H100、N=K=4096、M=1 时约 2.6 μs）。
2. **Profile 现状**：用 `nsys`（或 `torch.profiler`）分析 C2 的 `triton_w4` 和 `int8_expanded` 路径，列出每个 kernel 的耗时和中间的空隙。
3. **新增 baseline**（都放在 `baselines/c1c2/`）：
   - `fp16_dense_reference`：prepare 时把权重解码成 FP16，run 时调用 `F.linear`（cuBLAS）。它**不满足**数值合同，只作为"同 shape 稠密 FP16 GEMM 要多久"的性能参照。结果里标记 `perf_reference_only`，不参与正确性统计。
   - `triton_w4_tuned`：满足合同的强 baseline，三个方向：
     - (a) 激活量化融合成一个 Triton kernel；
     - (b) 按 M 选择配置，小 M 时用 split-K 提高并行度（注意 INT32 累加和归约后仍要满足 2-ULP）；
     - (c) 用 `triton.autotune` 在 prepare 阶段选配置（只用权重和静态 shape）。
4. **结果表**：在 4060 上对 M ∈ {1, 16, 64, 256}、N=K=4096 运行全部 baseline，报告 run median、SOL 比例、prepare 时间和额外显存。H100 的结果等用户安排好机器后再补。

## 目标

`triton_w4_tuned` 在 4060 上，C2 M=1 达到 SOL 的 30% 以上。达不到也没关系，报告卡在哪里，Claude 会接手。

## 不要做

- 不改合同和容差。
- 不为了速度放松正确性检查。
- 不把 `fp16_dense_reference` 当成"正确的 baseline"。

## 验收标准

- 所有满足合同的 baseline，在 T02 harness 的 dev 和 hidden 用例上全部正确。
- `reports/c1c2_baselines.md` 不超过一页半：profile 发现（3–5 条）、结果表、结论。
- `docs/DECISIONS.md` 记录"`perf_reference_only` baseline 的定义"。
- PR 描述 10 行以内；`docs/LOG.md` 追加一条。
