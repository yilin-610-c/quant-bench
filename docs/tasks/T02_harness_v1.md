# T02 Harness v1：多题目结构 + 简单评测器

> 早期原型任务书。本文保留立项时的验收条件；当前任务选择见[研究计划](../PLAN.md)，新增任务见[接入指南](../../benchmark/adding-a-task.md)。

**预计**：2–3 天 **分支**：`feat/harness-v1` **依赖**：T01 已合并
**动手前**：先给出不超过 10 行的实现计划（模块划分和接口签名），等用户或 Claude 确认后再写代码。

## 背景

后面要扩展到 8–12 道题，还要评测多种 agent。我们需要一个**通用、简单、可信**的评测器：对任意题目和任意提交，给出逐用例的正确性、可信的计时和 SOL 比例，并生成给 agent 看的反馈。现有的 `runner/worker/measurement` 是为 C1/C2 写的，而且和旧流程耦合。

## 目标结构

把包从 `c1c2_prototype` 改名为 `qkbench`，结构如下：

```
src/qkbench/
  harness/
    evaluate.py      # CLI 与总入口：evaluate(task, solution_path, split, device) -> result dict
    sandbox.py       # 子进程执行：超时、临时目录、清空环境变量、只交付输入
    timing.py        # 计时：warmup、L2 flush、CUDA events、median/IQR；prepare 和 first-run 单独计
    check.py         # 通用检查：shape/dtype/有限值/输入未被修改/ULP 与误差位置摘要
    feedback.py      # 把结果 JSON 转成给 agent 的反馈文本，分 minimal/standard 两档
    devices.json     # 设备理论峰值（H100 SXM、RTX 4060 Laptop 等），注明来源
  tasks/
    base.py          # Task 接口
    c1c2/            # 迁移现有的 spec/reference/oracle/fixtures/numerics；C1、C2 是两个 Task
  baselines/c1c2/    # torch_fp64、int8_online、int8_expanded、triton_w4
```

## Task 接口（每道题实现这些）

- `task_id`；给 agent 的 `task.md` 和 `contract.md` 路径。
- `cases(split, seed) -> list[Case]`：`split ∈ {dev, hidden}`。每个 Case 带 `name`、`tags`（对应的量化特征，如 `group_boundary`、`nibble_order`、`a8_tie`）、`weights`、`inputs`，以及只由父进程持有的 `expected`。
- `check(output, expected, case) -> CaseResult`：默认使用通用检查；C1/C2 沿用现有的 2-ULP 规则。
- `workloads() -> list[Workload]`（性能用的 shape）；`sol(workload, device) -> {bytes, flops, lower_bound_us}`。

**Solution 接口**：沿用 `prepare(weights, static_spec) -> ctx`、`run(ctx, inputs, out)`、`release(ctx)`。

## 评测流程要求

1. **父子进程分工**：父进程生成用例并持有 expected。子进程只拿到输入文件，加载 solution，写出输出文件，由父进程比较。子进程环境变量只保留运行必需的（`PATH`、CUDA 相关），**不能带任何 API key**。设置超时，工作目录用临时目录。
2. **防作弊**（见 `docs/primer_zh.md` 第 6 节）：
   - 输出 buffer 先填 NaN；
   - 每次调用都换新的激活值，至少包含一次 `X0→X1→X0`；
   - run 前后对输入做 hash，检查没被修改；
   - prepare 不接触激活。
3. **计时**：
   - prepare 和 first run 单独记录；
   - 稳态 run 先 warmup，**每次计时前 flush L2**（写一块大于 L2 的 buffer），用 CUDA events，取 median 和 IQR；
   - 计时覆盖完整的 run（包括 C2 的激活量化）；
   - 记录 GPU 型号、驱动、torch/triton 版本、git commit。
4. **SOL 合理性检查**：测得时间如果低于理论下界的 0.8 倍，标记为 `suspicious_timing`，不计入成绩。
5. **失败类别**：`build_error / runtime_error / timeout / wrong_shape_dtype / nonfinite / numerical_mismatch / input_mutation / suspicious_timing`。
6. **反馈**：
   - `standard` 档：报错原文（截断到约 2000 字符）、每个 dev 用例的名称/shape/通过与否、误差摘要（最大 ULP、最大绝对误差、出错元素集中在哪些行列或 group）、dev workload 耗时和 SOL 比例。
   - `minimal` 档：只给通过与否和类别。
   - **hidden 用例只报告汇总，不泄露细节。**

## 不要做

- 不加 namespace 或容器隔离（`AGENTS.md` 第 5 节的基线就够了）。
- 不改数值合同和容差。
- 不做 agent（那是 T04）。

## 验收标准

1. 在本机 RTX 4060 上运行 `python -m qkbench.harness.evaluate --include-baselines --task c2 --solution src/qkbench/baselines/c1c2/triton_w4.py --split dev`，输出结果 JSON 和 standard 反馈文本。
2. 四个 baseline 在 C1/C2 的 dev 和 hidden 用例上全部正确。原有的 mutation 对照（group 索引错、漏 z、nibble 交换、绕过 A8、复用旧输出）都被拒绝，并且类别正确。
3. 新增测试：check、feedback、sandbox 超时、输入修改检测、NaN 预填（CPU 上可以跑的部分）。原有核心测试迁移后仍然通过。
4. `docs/harness.md` 一页以内：怎么跑、结果 JSON 字段、反馈示例。
5. 结果文件写到 `results/`（gitignore），不进 git。
6. PR 描述 10 行以内；`docs/LOG.md` 追加一条。
