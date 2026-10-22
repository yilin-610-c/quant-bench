# 项目计划 v1（2026-10-22）

> 维护者：用户（决策）、Claude（规划与审阅）、Codex（实施）。计划每个阶段结束时更新一次，改动记在文末的变更记录里。
> 日期按"2027 年 4 月底完成 capstone"估算；拿到实际 deadline 后整体平移。

---

## 0. 一句话定位

**一个诊断型 benchmark：给定一个量化算法的数值规格，kernel agent 能不能写出正确且高效的 GPU kernel？如果不能，它在哪些量化特征上失败、为什么失败？**

出发点：研究者设计出新的量化算法之后，还要专门为它写高效 kernel，这一步门槛很高。我们想知道现在的 kernel agent 能否承担这件事，以及它的短板在哪里。

**我们做的是 benchmark，不是 agent。** 我们需要实现一个最小 agent，但它只是测量工具（见第 3 节），不追求把它调到最好。

---

## 1. 和已有工作的关系：差异在哪里

### 1.1 最接近的工作（2026-10-22 检索 arXiv 摘要所得，正式引用前要读原文）

| 工作 | 做了什么 | 和我们的关系 |
|---|---|---|
| **KernelBenchX** (arXiv 2605.04956) | 15 个类别、176 题；发现量化类 **0/30 成功**，原因是"系统性误解数值计算合同"，而不是语法错误 | **最强的动机证据**：量化被确认是难点，但在通用 benchmark 里只有 30 题，也没有说清楚错在哪个特征 |
| **SOL-ExecBench** (2603.19173) | 从真实模型抽取子图，含 Quant 子集（FP8/NVFP4），用 roofline（SOL）打分 | 覆盖了"模型里出现的量化子图"，但正确性靠容差判定，不按量化特征组织 |
| **Atrex-Bench** (2607.14541) | 来自生产 trace 的 30 个算子，每题有 roofline 上限；最好的 vanilla agent 只到约 10% roofline；很多"通过"其实是 PyTorch fallback | 方法上值得借鉴（roofline 上限、fallback 检测）；同时提供 ATReX agent（第 5 节） |
| **D2K-Bench** (2610.03226) | 诊断型 benchmark：给不给专家设计指导（L1 算法、L2 数据流、L3 底层技巧），对比 agent 表现 | **方法论上最像我们**。我们可以对应地做"给不给论文/算法背景"的对照 |
| **Measuring the Checker** (2609.22220) | 用 mutation analysis 衡量 checker 的检出率；KernelBench 官方 checker 漏掉 1/6 的故障，其中 **precision 类故障 78.6% 漏检** | 量化的 bug 大多正好是 precision 类，**说明通用 checker 恰好在量化上最"瞎"**。我们应采用它的检出率指标，并按量化故障细分 |
| AgentKernelArena (2605.16819) | 未见过的配置上的泛化测试，发现 agent 常对 shape 硬编码 | 我们的 hidden workload 要覆盖这一点 |
| FastKernels (2605.23215) | 用生产 baseline，kernel 级加速比和端到端加速比差距很大 | 提醒我们 baseline 必须强 |

在 arXiv 上用关键词检索，**没有找到专门针对"量化算法 → kernel"的 agent benchmark**。不过关键词检索不算穷尽，每个阶段结束时要复查一次。

### 1.2 我们的差异化假设（需要用实验支撑，不能先下结论）

- **H1 场景不同**：题目以"量化算法的数值规格"给出，而不是现成的 PyTorch 代码或模型子图。这对应研究者手里有一个新算法的情形。
  - 配套设计 **变体题（variant tasks）**：同一族算法，改动其中一个约定，比如 group size、nibble 顺序、zero-point 的位置、scale 的数据类型。这样可以区分"agent 真的读懂了规格"和"agent 只是照搬 AWQ/GPTQ/Marlin 的常见写法"。
- **H2 特征级诊断**：按量化特征（分组 metadata、packing、动态激活量化、微缩放、旋转、outlier、KV 状态……）组织题目和 targeted fixture，能回答"agent 在哪个特征上失败"。
- **H3 checker 充分性**：用 mutation 检出率证明，通用 checker（随机输入 + allclose）会漏掉大量量化故障，我们的 checker 能抓住。把 agent 的真实提交用两套 checker 分别判定，统计"通用 checker 判对、我们判错"的比例。
- **H4 生命周期与资源**：量化 kernel 的取舍（预展开还是在线解码、额外显存、setup 成本）只看稳态延迟是看不出来的。我们报告 SOL 比例、setup 和显存。

**诚实原则**：如果实验显示某条假设不成立（例如变体题和原题表现一样），照实报告并调整定位。这本身也是结论。

---

## 2. 最终交付物是什么

1. **题目集**：来自 3–4 篇论文、约 8–12 道题（包括变体题）。每道题包含：
   - `contract.md`（数值规格）、`task.md`（给 agent 的题面）；
   - `reference.py` 和独立的 `oracle`；
   - targeted fixture 和代表性 workload（decode 小 M、prefill 大 M）；
   - SOL 下界公式，以及 naive 和强 baseline 两档实现。
2. **Harness**：`evaluate(solution) → 结果 JSON`，内容包括逐用例的正确性、计时（flush L2）、SOL 比例和失败分类。在本机 4060 上做开发，在 H100 上做正式测量。
3. **Agent 协议**：agent 拿到什么、能调用什么评测工具、反馈包含什么、预算多少。
4. **格式导出**：导出为 SOL-ExecBench 格式，这样 ATReX 等现成 agent 可以直接跑我们的题。所有 agent 的最终提交统一用我们的 harness 重新打分。
5. **实验与分析**：多个 agent × 题目 × 多次运行，得到失败分类、特征级诊断、checker 充分性和 SOL 分布。
6. **论文式报告**（capstone 报告，如果结果好可以投 workshop）。

---

## 3. Agent 在本项目中的角色

我们**不做** agent 优化。但 benchmark 必须规定 agent 能拿到什么，因为这会影响结果，是 benchmark 设计的一部分。

**被测对象（三类）：**

| 类别 | 例子 | 作用 |
|---|---|---|
| A. 参考 agent（自己写，约 300 行，写好后冻结） | 固定 prompt + 评测工具 + 最多 N 轮 | 可控、可复现的基线；用于做受控对照实验 |
| B. 通用 coding agent | Claude Code、Codex CLI 的 headless 模式 | 代表研究者实际会用的工具 |
| C. 专用 kernel agent | **ATReX AKA**（组里学长参与开发），可选 Meta KernelAgent | 代表当前最强的专用系统 |

**标准反馈（所有 agent 一致）**：编译/运行报错的原文（截断）；每个 dev 用例的 shape 和通过与否；数值误差的摘要（最大误差，以及误差集中出现的位置）；dev workload 上的耗时。这大致相当于 agent 自己跑测试能拿到的信息。现在的"只给对/错 + 类别 + 最大误差"信息太少，会人为压低 agent 的表现。

**诊断用的信息档位（对照实验，类似 D2K-Bench）：**

- I0：只给数值规格；
- I1：规格 + 论文中对算法和动机的描述；
- I2：再加上实现提示（例如"建议在 prepare 阶段重排权重"）。

这个对照回答的是"agent 失败是因为没读懂算法，还是因为不会写高效实现"，是诊断，不是优化。

---

## 4. 长期路线

| 阶段 | 时间（估） | 目标 | 退出标准 |
|---|---|---|---|
| **P0 收敛** | 10/22–10/31 | 仓库瘦身；新的简单 harness 替换重型基础设施；在本机 GPU 上建立开发循环 | main 上只剩核心代码；C1/C2 用新 harness 能算出正确性、计时和 SOL 比例 |
| **P1 第一条端到端** | 11/1–11/21 | 参考 agent v1；1–2 个模型 × C2 × 3 次运行；C2 导出 SOL 格式；ATReX 试跑一次；强 baseline | 拿到第一批真实结果（哪怕很粗糙）；**向导师做一次中期汇报** |
| **P2 扩题** | 11/22–12/31 | 共 6 道题、3 个特征族，包括变体题；checker 充分性实验（mutation 检出率） | 题目集 v0.5 冻结；H3 有初步证据 |
| **P3 主实验** | 2027/1–2 | A/B/C 三类 agent × 全部题目 × 3 次运行 × 信息档位；在 H100 上测量 | 主结果表完成 |
| **P4 分析与写作** | 2027/3–4 | 失败分类、特征级诊断；可选做能耗和 held-out 新算法题 | capstone 报告 |

### 决策关口

- **G1（P1 末）**：如果 agent 在 C2 上 3 次全都轻松达到 SOL 的 80% 以上，说明题太简单，要换更难的特征；如果 0 次正确，先检查协议和题面，排除我们自己的问题。
- **G2（P2 末）**：如果 mutation 实验没有发现通用 checker 明显漏检量化故障，就把重心转到 H1/H4。
- **G3（P1 末）**：如果 ATReX 无法通过 SOL 格式接入，就改用 B 类 agent 作为最强对照，ATReX 放到后面。

---

## 5. ATReX：什么时候接、怎么接

**为什么值得接**：它是当前很强的专用 kernel agent（README 写着帮助 Qwen 拿到 SOL-ExecBench FlashInfer 榜第一）；学长可以提供帮助；而且它**原生支持 SOL-ExecBench 格式**（`definition.json` + `reference.py` + `workload.jsonl`），接入成本低。

**什么时候接：**

1. **P1 试跑（11 月中）**：C2 能导出 SOL 格式之后，请学长帮忙用较小的迭代预算跑一次。目的不是拿成绩，而是尽早暴露接入问题：格式、容差、prepare 的语义、每次 campaign 的耗时和费用。
2. **P3 正式基线（2027/1）**：题目集冻结后，在固定预算下跑全部（或抽样的）题目。

**怎么接：**

```text
我们的题目 ──导出──▶ SOL 格式目录 ──▶ aka optimize --op-dir ... --framework Triton
                                         │（固定 max-iters、记录 token 和耗时）
                                         ▼
                              AKA 的最终 kernel ──▶ 我们的 harness 重新打分
                                                  （targeted fixture + 计时 + SOL）
```

注意：SOL 格式的正确性判定是 atol/rtol 容差，比我们的合同宽松。所以 AKA 在它的 harness 里"通过"、在我们的 harness 里"失败"的情况，本身就是 H3 的证据。

**先问学长的问题（P1 前）：**

1. 支持哪些 `--platform`？H100 能用吗？（README 例子里是 H20 / L20N）
2. 后端用哪个 LLM，一次 campaign 大概多少 token 和时间？费用谁出？
3. 怎么固定预算（`max-iters`、时间上限）才能和其他 agent 公平比较？
4. 它内置的 GPU Wiki 里有没有量化 kernel 的参考实现（如 Marlin、QServe）？这会影响"新算法"场景的解读，要记录下来。
5. 能否在你们的集群上跑，还是需要我们提供 GPU 机器？

---

## 6. 分工与工作流程

| 角色 | 职责 |
|---|---|
| 用户 | 决定优先级；对接导师和学长；读关键论文；最终合并 PR |
| Claude | 写计划和任务书；审阅 Codex 的 PR；做可行性实验；处理困难部分（例如 SOL 推导、checker 设计、强 baseline） |
| Codex | 按 `docs/tasks/` 里的任务书实施；一个任务对应一个分支和一个 PR |

**一个任务的流程：**

1. 用户把任务书交给 Codex："请执行 `docs/tasks/T0x_*.md`"。
2. Codex 完成后开 PR（遵守 `AGENTS.md`）。
3. 用户让 Claude 审阅："review PR #N"。
4. Codex 按审阅意见修改，用户合并。合并后在 `docs/LOG.md` 里有一条记录。

---

## 7. 近期任务（P0–P1）

| 编号 | 任务 | 依赖 | 估计 |
|---|---|---|---|
| T01 | [仓库瘦身](tasks/T01_repo_slimming.md) | — | 0.5–1 天 |
| T02 | [Harness v1：多题目结构 + 简单评测器](tasks/T02_harness_v1.md) | T01 | 2–3 天 |
| T03 | [C1/C2 的 SOL 下界与强 baseline](tasks/T03_sol_and_baselines.md) | T02 | 2 天 |
| T04 | [参考 agent v1](tasks/T04_reference_agent.md) | T02 | 2–3 天 |
| T05 | [导出 SOL-ExecBench 格式 + ATReX 试跑准备](tasks/T05_sol_export.md) | T02 | 1–2 天 |
| U01 | 用户：读 KernelBenchX、D2K-Bench、Measuring the Checker、Atrex 四篇的摘要、结论和主要结果表 | — | 本周 |
| U02 | 用户：确认 capstone deadline；把第 5 节的问题发给学长 | — | 本周 |

T03、T04、T05 可以并行。P2 的扩题会先由用户和 Claude 写选题设计文档，再拆成 Codex 任务。

---

## 变更记录

- 2026-10-22 v1：初版。定位修正为"诊断型 benchmark"；加入近期相关工作和 ATReX 接入方案。
