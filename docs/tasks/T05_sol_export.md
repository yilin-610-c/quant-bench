# T05 导出 SOL-ExecBench 格式 + ATReX 试跑准备

> 早期原型任务书。本文保留立项时的验收条件；当前任务选择见[研究计划](../PLAN.md)，新增任务见[接入指南](../../benchmark/adding-a-task.md)。

**预计**：1–2 天 **分支**：`feat/sol-export` **依赖**：T02

## 背景

ATReX Kernel Agent（`github.com/alibaba/atrex-kernel-agent`，组里学长参与开发）以及其他一些 agent，原生支持 SOL-ExecBench 的题目格式：

- `definition.json`：函数签名、shape、dtype、reference 代码；
- `reference.py`；
- `workload.jsonl`：每行一个输入配置和容差。

把我们的题导出成这个格式，现成的 agent 就能直接跑；拿回来的最终 kernel 再用我们的 harness 重新打分。详见 `docs/PLAN.md` 第 5 节。

## 要求

1. **读格式文档**：阅读 `NVIDIA/SOL-ExecBench` 的 `docs/definition.md`、`docs/workload.md`、`docs/solution.md`，固定所读的 commit。
2. **导出器**：`python -m qkbench.export.sol --task c2 --out exports/sol/c2/`（`exports/` 加入 gitignore，或者只提交小文件）。
   - 权重和激活都作为函数输入；
   - SOL 格式是单次无状态调用，**prepare 成本会算进每次调用**，这一点写进 `docs/DECISIONS.md`；
   - workload 包括 dev 用到的 shape，以及 M ∈ {1, 64} 的性能 shape；
   - 容差取"能让 reference 等价实现通过的最严值"，并记录下来。
3. **反向导入**：`qkbench.export.sol_import`，把一个 SOL 格式的 solution 包装成我们的 solution 接口（整体当作 `run`，`prepare` 为空），这样 ATReX 的产出可以用我们的 harness 重新打分。
4. **验证**：
   - 在**独立 venv** 中安装 `sol-execbench`，用它跑我们导出的 reference，应当通过；
   - 把 `triton_w4` 包装成 SOL solution，在 SOL harness 中通过；
   - 再通过反向导入，在我们的 harness 中通过。
5. **`docs/atrex_integration.md`**，一页以内：
   - 对导出目录运行 `aka optimize` 的命令模板（参考 ATReX README 和 `docs/quickstart.md`）；
   - 怎么固定预算；
   - 产出放在哪里、怎么重新打分；
   - 需要问学长的问题，从 `docs/PLAN.md` 第 5 节复制并补充。

## 不要做

- 不在本任务中实际运行 ATReX 或任何 LLM agent，那需要和学长约时间、由用户确认。
- 不改我们自己的合同和容差。

## 验收标准

- 上面"验证"里的三项都通过，命令和结果记录在 `docs/LOG.md`。
- PR 描述 10 行以内。
