# 项目计划 v1.1（2026-11-24 修订，初版 2026-10-22）

> 历史路线快照，以下状态与日期按当时计划保留。[当前研究计划](PLAN.md)。

> 维护者：用户（决策）、Claude（规划与审阅）、Codex（实施）。每个阶段结束时更新一次，改动写入文末的变更记录。
> 为什么这样定位、有哪些证据、还有什么没定，见[研究决策说明](research/decision_notes.md)；本文只写目标、假设、路线和任务表。
> 日期按"2027 年 4 月底完成 capstone"估算；中期报告日期为 2026-12-15。

---

## 0. 一句话定位

**一个从量化算法规格出发设计任务的 benchmark：给定一个量化算法的数值规格，kernel agent 能不能写出正确且高效的 GPU kernel？** 每道题都报告正确性、性能和资源三方面的结果。测试按量化特征设计并打标签，可以观察 agent 在不同计算条件下的表现；但不承诺自动找出错误的根本原因。

出发点：研究者设计出新的量化算法之后，还要专门为它写高效 kernel，这一步门槛很高。我们想知道现在的 kernel agent 能否承担这件事，以及它的短板在哪里。

**我们做的是 benchmark，不是 agent。** 我们需要实现一个最小 agent，但它只是测量工具（见第 3 节），不追求把它调到最好。

---

## 1. 和已有工作的关系：差异在哪里

### 1.1 最接近的工作（2026-10-22 据 arXiv 摘要检索整理；KernelBenchX、SOL-ExecBench、Measuring the Checker 三行已于 2026-11-22 对照原文和源码更正，详见 [survey A](research/survey_2026-11/A_benchmarks.md)）

| 工作 | 做了什么 | 和我们的关系 |
|---|---|---|
| **KernelBenchX** (arXiv 2605.04956) | 15 个类别、176 题。量化类只有 **6 题**，5 种方法共尝试 30 次，**全部失败**；作者认为原因是"系统性地误解了数值计算合同" | 是动机证据。但它的参考答案是**未量化的浮点算子**，用 cosine/L1/RMSE 阈值判定，粒度和舍入方式都可以随意选，所以量化语义其实没有被检查 |
| **SOL-ExecBench** (2603.19173) | 从真实模型中抽取子图，目标硬件为 **B200**。Quant 子集 33 题，其中 FP8 blockwise 18 题、NVFP4 15 题；用 roofline（SOL）打分 | 正确性按每个 workload 设定的 atol/rtol 判定，并允许一定比例的元素超差（默认 1e-2/1e-2/0.99）；量化细节写在 reference 代码里，没有单独说明 |
| **Atrex-Bench** (2607.14541) | 来自生产 trace 的 30 个算子，每题有 roofline 上限；最好的 vanilla agent 只到约 10% roofline；很多"通过"其实是 PyTorch fallback | 方法上值得借鉴（roofline 上限、fallback 检测）；同时提供 ATReX agent（第 5 节） |
| **D2K-Bench** (2610.03226) | 诊断型 benchmark：给不给专家设计指导（L1 算法、L2 数据流、L3 底层技巧），对比 agent 表现 | **方法论上最像我们**。我们可以对应地做"给不给论文/算法背景"的对照 |
| **Measuring the Checker** (2609.22220) | 用 mutation analysis 衡量 checker 的检出率：KernelBench 官方 checker 漏掉 16.9% 的故障。其中 "precision" 类（fp16 累加器、fast-math 等**精度降级**）漏检 78.6%，Indexing、Semantic、Boundary 三类漏检 14–23%；每题挑 2 个定向输入，检出率就能到 98% | 原文**没有涉及量化**，所以原来"通用 checker 在量化上最瞎"的推论没有出处。可以借鉴的是方法（mutation adequacy、保留集验证），以及"定向输入比收紧容差更有效"这一机制 |
| AgentKernelArena (2605.16819) | 未见过的配置上的泛化测试，发现 agent 常对 shape 硬编码 | 我们的 hidden workload 要覆盖这一点 |
| FastKernels (2605.23215) | 用生产 baseline，kernel 级加速比和端到端加速比差距很大 | 提醒我们 baseline 必须强 |

在 arXiv 上用关键词检索，**没有找到专门针对"量化算法 → kernel"的 agent benchmark**。不过关键词检索不算穷尽，每个阶段结束时要复查一次。

### 1.2 研究定位与假设（2026-11-24 由用户批准调整；理由见[决策说明 §1](research/decision_notes.md)）

- **H1 核心方向：任务来自算法规格。** 题目以量化算法的数值规格给出，而不是现成的 PyTorch 代码或模型子图，对应"研究者手里有一个新算法"的情形。题目同时覆盖量化表示的**生成**和**消费**，合同把固定约定和实现自由明确分开。这是本项目最主要的研究定位。
  - **暂缓**：变体题（改动一个约定，用来区分"读懂规格"和"照搬常见写法"）以及 Agent 行为对比研究。新题的 reference 会把约定做成参数，以后要加变体时成本很低。
- **H2 按特征打标签的测试（降低目标）。** 测试按量化特征设计（分组 metadata、packing、动态激活量化、微缩放……）并打上标签，报告各标签的通过情况。失败分三层记录：测试本来要测什么、在什么输入条件下失败、人工确认的根因。**不承诺自动判断错误的根本原因。**
- **H3 正确性方法研究（辅助）。** 用独立来源的 mutant、合理的生产写法和真实 Agent 候选，比较精确判定、容差判定和通用 allclose 分别会接受、拒绝什么，按类别报告，并用保留集避免循环论证。规模有上限，中期前最多在 C2 上做一次小规模的影子重判。
- **H4 生命周期与资源（保留）。** 只看稳态延迟，看不出量化 kernel 的取舍，比如预先展开还是在线解码、额外显存、setup 成本。我们报告 SOL 比例、setup 和显存。

**诚实原则**：如果实验显示某条假设不成立（例如通用 checker 和我们的规则检出能力相同），就照实报告并调整定位，这本身也是结论。

---

## 2. 最终交付物是什么

1. **题目集**：来自 3–4 篇论文，题目数量以质量和进度为准（变体题暂缓）。每道题有一张获批的[题卡](design/task_card_template.md)，并包含：
   - `contract.md`（数值规格）、`task.md`（给 agent 的题面）；
   - `reference.py` 和独立的 `oracle`；
   - targeted fixture 和代表性 workload（decode 小 M、prefill 大 M）；
   - SOL 下界公式，以及 naive 和强 baseline 两档实现。
2. **Harness**：`evaluate(solution) → 结果 JSON`，内容包括逐用例的正确性、计时（flush L2）、SOL 比例和失败分类。在本机 4060 上做开发，在 H100 上做正式测量。
3. **Agent 协议**：agent 拿到什么、能调用什么评测工具、反馈包含什么、预算多少。
4. **格式导出**：导出为 SOL-ExecBench 格式，这样 ATReX 等现成 agent 可以直接跑我们的题。所有 agent 的最终提交统一用我们的 harness 重新打分。
5. **实验与分析**：多个 agent × 题目 × 多次运行，得到失败分类、按测试标签统计的通过情况、有上限的 checker 对照（H3）和 SOL 分布；只对少量样本做人工根因分析。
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

> 2026-11-24：I1/I2 档位对照属于 Agent 行为研究，与变体题一起**暂缓**；正式实验目前只用 I0。T04 预留的接口保持不变。

---

## 4. 长期路线

| 阶段 | 时间（估） | 目标 | 退出标准 |
|---|---|---|---|
| **P0 收敛** | 10/22–10/31 | 仓库瘦身；新的简单 harness 替换重型基础设施；在本机 GPU 上建立开发循环 | main 上只剩核心代码；C1/C2 用新 harness 能算出正确性、计时和 SOL 比例 |
| **P1 第一条端到端** | 11/1–11/21 | 参考 agent v1；1–2 个模型 × C2 × 3 次运行；C2 导出 SOL 格式；ATReX 试跑一次；强 baseline | 拿到第一批真实结果（哪怕很粗糙）；**向导师做一次中期汇报** |
| **P2 扩题** | 11/22–12/31 | 按[题卡](design/task_card_template.md)逐题扩充。中期（约 12/10）前：FP8 新题完成调研和题卡，获批后进入 CPU 阶段；第二个 agent 完成适配。中期后再继续扩题，并做有上限的 H3 对照 | 每道新题都有获批的题卡、可复现的 reference/oracle 和 baseline；题目数量服从质量 |
| **P3 主实验** | 2027/1–2 | ≥2 个 agent × 全部题目 × 3 次运行（I0）；在 H100 上测量 | 主结果表完成 |
| **P4 分析与写作** | 2027/3–4 | 按测试标签统计结果；对少量样本做人工根因分析；可选做能耗测量和 held-out 新算法题 | capstone 报告 |

### 决策关口

- **G1（P1 末）**：如果 agent 在 C2 上 3 次全都轻松达到 SOL 的 80% 以上，说明题太简单，要换更难的特征；如果 0 次正确，先检查协议和题面，排除我们自己的问题。
- **G2（H3 对照完成后）**：如果对照显示，通用 checker 和我们的规则在语义错误上的检出差别不大，H3 就只作为质量保证写进报告，不再作为贡献。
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

## 7. 近期任务

| 编号 | 任务 | 依赖 | 状态 |
|---|---|---|---|
| T01–T04c | 仓库瘦身、harness v1、SOL 与 baseline、参考 agent 与 Pilot 准备 | — | 已完成；Pilot v2 见 [报告](../reports/c2_pilot_v2.md) |
| T05 | [导出 SOL-ExecBench 格式 + ATReX 试跑准备](tasks/T05_sol_export.md) | T02 | 未开始，排在 T06/T07 之后 |
| T06 | [第二个 agent 适配](tasks/T06_second_agent_adapter.md) | T04 | 已完成并合并（#22）；GPT-6 Luna pilot 见 [报告](../reports/c2_pilot_gpt6_luna.md) |
| T07 | [FP8 新题 CPU 阶段](tasks/T07_fp8_cpu_stage.md) | 题卡 v3 + 合同 v0.1 | 已完成并合并（#26）；GPU 阶段见 T08 |
| T08 | [FP8 GPU 阶段](tasks/T08_fp8_gpu_stage.md)：ABI 验证 → Triton baseline → 形状与带宽 SOL | T07、H100 授权 | 已完成并合并（#27、#29）；C 为 launch-bound 基线，C2 最大形状必要流量 101.71 MB、本地模型比值约 18.6% |
| T09 | [C2 checker 对比（影子重判）](tasks/T09_c2_checker_comparison.md) | Pilot v2、Luna pilot、已有校准 | 已完成并合并（#28）；冻结主表 P0 0/55、P1/P2 各 2/55 |
| — | FP8 只读来源核查与候选题卡（Claude） | — | 已完成；题卡 v3、合同 v0.1 已合并（#24） |
| — | 中期材料（12/15 前） | T07–T09 | 进行中 |

FP8 题卡 v3、合同 v0.1 与 T07 已合并（#26）；T08（#27、#29）与 T09（#28）已完成并合并。中期报告日期 2026-12-15，材料撰写中。

---

## 变更记录

- 2026-10-22 v1：初版。定位修正为"诊断型 benchmark"；加入近期相关工作和 ATReX 接入方案。
- 2026-11-24 v1.1：按用户批准调整研究定位：H1"任务来自算法规格"仍是核心，变体题和 I1/I2 暂缓；H2 降为按特征打标签的测试，不再承诺自动根因诊断；H3 改为辅助；H4 保留。同时对照一手来源，更正 §1.1 中 KernelBenchX、SOL-ExecBench、Measuring the Checker 三处事实错误，并更新路线和近期任务。理由与证据见 [决策说明](research/decision_notes.md)。
- 2026-12-06：更新 T08 A/B 验收与 C 初测状态；未将小形状稳定性标为通过，T09 保持待批准。
